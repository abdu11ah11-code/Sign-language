"""The laptop side of the web app: models, recognizer sessions, speech and signing.

Nothing here knows about HTTP. :mod:`sign_bridge.web.server` calls in.

Wire format for one camera frame (sent by the browser as binary):

    float32[0]      time in seconds (the browser's own monotonic clock)
    float32[1]      flags: bit 0 left hand seen, bit 1 right hand seen
    float32[2:284]  the 282 raw landmark values in the layout of
                    :mod:`sign_bridge.capture.holistic` (zeros where unseen)

The browser runs MediaPipe Holistic with ``selfieMode`` on, which flips the
picture before tracking, exactly as the desktop app flips webcam frames before
tracking (``capture.mirror``), so the models see the same thing either way.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sign_bridge.capture.holistic import RAW_DIM, HolisticResult
from sign_bridge.config import AppConfig
from sign_bridge.instructor.library import InstructorLibrary, model_ready
from sign_bridge.logging_conf import get_logger

log = get_logger(__name__)

HEADER_FLOATS = 2
FRAME_FLOATS = HEADER_FLOATS + RAW_DIM
FRAME_BYTES = FRAME_FLOATS * 4
LANGUAGES = ("asl", "psl")


class BadFrame(ValueError):
    """A binary message that is not one camera frame."""


def decode_frame(data: bytes) -> tuple[float, HolisticResult]:
    """Turn one binary message into ``(time, HolisticResult)``.

    Raises:
        BadFrame: Wrong length, or a value that is not a finite number.
    """
    if len(data) != FRAME_BYTES:
        raise BadFrame(f"expected {FRAME_BYTES} bytes, got {len(data)}")
    arr = np.frombuffer(data, dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise BadFrame("frame holds a value that is not a number")
    t, flags = float(arr[0]), int(arr[1])
    feats = arr[HEADER_FLOATS:].astype(np.float32, copy=True)
    left, right = bool(flags & 1), bool(flags & 2)
    return t, HolisticResult(features=feats, hands_visible=left or right,
                             left_hand_visible=left, right_hand_visible=right, raw=None)


def encode_frame(t: float, features: np.ndarray, left: bool, right: bool) -> bytes:
    """The inverse of :func:`decode_frame` (used by tests and replay tools)."""
    head = np.array([t, (1 if left else 0) | (2 if right else 0)], dtype="<f4")
    return head.tobytes() + np.asarray(features, dtype="<f4").reshape(RAW_DIM).tobytes()


def wav_to_mono(data: bytes, rate: int = 16_000) -> np.ndarray:
    """Decode a WAV recording into what Whisper takes: mono float32 at ``rate`` Hz."""
    import io

    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != rate and len(mono):
        from math import gcd

        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        g = gcd(int(sr), rate)
        mono = resample_poly(mono, rate // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


class _LockedModel:
    """Lets several phone/PC sessions share one loaded model safely."""

    def __init__(self, model: Any, lock: threading.Lock) -> None:
        self._model = model
        self._lock = lock
        self.input_shape = getattr(model, "input_shape", None)

    def __len__(self) -> int:
        return len(self._model) if hasattr(self._model, "__len__") else 1

    def predict_on_batch(self, x: Any) -> Any:
        with self._lock:
            return self._model.predict_on_batch(x)


@dataclass
class LoadedModel:
    """A language's trained recognizer, loaded once and shared."""

    model: Any
    labels: list[str]
    scaler: Any
    meta: dict[str, Any]

    @property
    def count(self) -> int:
        """Number of ensemble members (1 for a single model)."""
        return len(self.model) if hasattr(self.model, "__len__") else 1


def display(gloss: str) -> str:
    """What to show for a sign label (``THANK_YOU`` → ``THANK YOU``, Urdu letters kept)."""
    from sign_bridge.language.psl_lexicon import display_name

    name = display_name(gloss)
    return name.upper() if name.isascii() else name


class Engine:
    """Everything the web app needs from the laptop, loaded lazily and shared.

    Args:
        config: Application config.
    """

    def __init__(self, config: AppConfig) -> None:
        self.cfg = config
        self._models: dict[str, LoadedModel | str] = {}
        self._libraries: dict[str, Any] = {}
        self._writers: dict[str, Any] = {}
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    # ── recognizers ──────────────────────────────────────────────────────
    def model(self, language: str) -> LoadedModel:
        """The loaded model for ``language`` (loads on first use).

        Raises:
            FileNotFoundError: No trained model for the language.
            RuntimeError: It failed to load before (the message says why).
        """
        if language not in LANGUAGES:
            raise ValueError(f"unknown language {language!r}")
        with self._load_lock:
            got = self._models.get(language)
            if isinstance(got, LoadedModel):
                return got
            if isinstance(got, str):
                raise RuntimeError(got)
            from sign_bridge.models.evaluator import load_latest_model, load_model_meta, warm_up

            try:
                model, labels, scaler = load_latest_model(language)
                warm_up(model)
                meta = load_model_meta(language)
            except FileNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001 — keep the reason for the UI
                self._models[language] = f"Could not load the {language.upper()} model: {exc}"
                raise RuntimeError(self._models[language]) from exc
            loaded = LoadedModel(_LockedModel(model, self._predict_lock), labels, scaler, meta)
            self._models[language] = loaded
            log.info("web_model_loaded", language=language, models=loaded.count,
                     signs=len(labels))
            return loaded

    def warm_up(self, speech: bool = True) -> None:
        """Load the models in the background so the first visitor does not wait.

        ``speech=False`` leaves Whisper out, for a host that transcribes some other way.
        """
        def run() -> None:
            for lang in LANGUAGES:
                try:
                    self.model(lang)
                except Exception as exc:  # noqa: BLE001
                    log.info("web_model_unavailable", language=lang, reason=str(exc))
            if not speech:
                return
            try:  # the first recording otherwise waits ~15 s for Whisper to load
                from sign_bridge.inference.stt import SpeechToText

                silence = np.zeros(self.cfg.audio.sample_rate, dtype=np.float32)
                SpeechToText(self.cfg.stt.whisper_model, self.cfg.stt.language).transcribe(silence)
            except Exception as exc:  # noqa: BLE001
                log.info("web_speech_unavailable", reason=str(exc))
        threading.Thread(target=run, name="sign-warmup", daemon=True).start()

    def model_status(self, language: str) -> dict[str, Any]:
        """``{"ready": bool, "signs": int, "models": int, "error": str|None}`` without loading."""
        got = self._models.get(language)
        if isinstance(got, LoadedModel):
            return {"ready": True, "signs": len(got.labels), "models": got.count, "error": None}
        if isinstance(got, str):
            return {"ready": False, "signs": 0, "models": 0, "error": got}
        pointer = self.cfg.resolve(self.cfg.paths.models_dir) / f"{language}_latest.json"
        error = None if pointer.is_file() else f"No trained {language.upper()} model yet."
        return {"ready": False, "signs": 0, "models": 0, "error": error}

    def new_session(self, language: str) -> RecognizerSession:
        """A fresh recognizer for one connected camera."""
        from sign_bridge.inference.sign_to_text import SignToTextPipeline

        m = self.model(language)
        pipeline = SignToTextPipeline(
            m.model, m.labels, m.scaler, self.cfg,
            feature_mode=str(m.meta.get("feature_mode", "holistic")),
            window_seconds=m.meta.get("window_seconds"),
            whole_sign_model=m.meta.get("clip_mode") == "whole_sign",
        )
        return RecognizerSession(pipeline, language)

    # ── sentences ────────────────────────────────────────────────────────
    def secrets_path(self) -> Path:
        """Where the AI provider's API key is stored."""
        return self.cfg.resolve(Path(self.cfg.ai.secrets_file))

    def writer(self, language: str) -> Any:
        """The AI sentence writer (falls back to plain words when there is no key)."""
        from sign_bridge.language.sentence_ai import SentenceAI, find_api_key

        ai = self.cfg.ai
        key = find_api_key(ai.provider, self.secrets_path())
        sig = (ai.provider, key, language)
        cached = self._writers.get(language)
        if cached is not None and cached[0] == sig:
            return cached[1]
        writer = SentenceAI(provider=ai.provider, api_key=key, model=ai.model,
                            max_options=ai.max_options, timeout=ai.timeout_seconds,
                            language=language.upper())
        self._writers[language] = (sig, writer)
        return writer

    def compose(self, signs: list[str], language: str, use_ai: bool = True) -> dict[str, Any]:
        """English for a list of signs: ``{"sentences": [...], "source": ..., "error": ...}``.

        ``use_ai=False`` joins the words without asking the AI service.
        """
        if not use_ai:
            from sign_bridge.language.sentence_ai import plain_sentence

            return {"signs": signs, "sentences": [plain_sentence(signs)], "source": "plain",
                    "error": "many people are using the AI right now"}
        result = self.writer(language).compose(signs)
        return {"signs": list(result.signs), "sentences": list(result.sentences),
                "source": result.source, "error": result.error}

    def save_key(self, key: str) -> None:
        """Store the AI provider key in the git-ignored secrets file."""
        from sign_bridge.language.sentence_ai import save_api_key

        save_api_key(self.cfg.ai.provider, key.strip(), self.secrets_path())
        self._writers.clear()

    def ai_ready(self) -> bool:
        """True when the AI sentence writer has a usable API key."""
        return bool(self.writer("asl").available)

    # ── speech → text ────────────────────────────────────────────────────
    def transcribe(self, wav: bytes) -> str:
        """Text spoken in a WAV recording (Whisper, on this laptop).

        Raises:
            ValueError: The recording is too short.
            RuntimeError: Whisper is not installed or failed.
        """
        audio = wav_to_mono(wav, self.cfg.audio.sample_rate)
        if len(audio) < self.cfg.audio.sample_rate * 0.3:
            raise ValueError("That recording was too short.")
        try:
            from sign_bridge.inference.stt import SpeechToText

            stt = SpeechToText(self.cfg.stt.whisper_model, self.cfg.stt.language)
            return stt.transcribe(audio)
        except ImportError as exc:
            raise RuntimeError("Speech input needs Whisper: pip install openai-whisper") from exc

    # ── text → signs ─────────────────────────────────────────────────────
    def library(self, language: str) -> Any:
        """The 3D signer's motion library for a language (may be empty)."""
        if language not in self._libraries:
            from sign_bridge.ui.animation import DEFAULT_LIBRARY, SignLibrary

            path = self.cfg.resolve(Path(DEFAULT_LIBRARY.format(language=language)))
            self._libraries[language] = SignLibrary.load(path)
        return self._libraries[language]

    def instructor(self, language: str, away: bool = False) -> InstructorLibrary:
        """The 3D instructor's signs (empty when its files are not installed).

        ``away`` is a visitor on another device. Their browser would receive the movement
        files, which are made from ASL Citizen and may not be passed on, so they get none and
        see the older 3D signer (made from Google's CC BY 4.0 ASL Signs data) instead.
        """
        lib = InstructorLibrary.load(language)
        return lib if model_ready() and not away else InstructorLibrary(language, {}, lib.folder)

    def known_signs(self, language: str, away: bool = False) -> list[str]:
        """The signs the 3D signer can show."""
        return self.instructor(language, away).signs() or sorted(self.library(language).glosses())

    def signer_ready(self, language: str, away: bool = False) -> bool:
        """True when the 3D signer can play signs."""
        from sign_bridge.ui.figure3d import person_model

        if len(self.instructor(language, away)):
            return True
        lib = self.library(language)
        return bool(len(lib) and lib.has_depth and person_model())

    def plan(self, text: str, language: str, away: bool = False) -> dict[str, Any]:
        """How a sentence will be signed: each word with its sign, or none."""
        from sign_bridge.inference.text_to_motion import plan_motion

        known = self.known_signs(language, away)
        plan = plan_motion(text, known)
        return {
            "words": [{"word": w.word, "sign": display(w.gloss) if w.gloss else None}
                      for w in plan.words],
            "playable": len(plan.glosses),
            "missing": list(dict.fromkeys(plan.missing)),
            "known": len(known),
        }

    def sign_page(self, text: str, language: str, slow: bool = False,
                  mirror: bool = False, height: int = 520, away: bool = False) -> str | None:
        """A self-contained page where the 3D person signs ``text`` (None if no sign fits)."""
        from sign_bridge.inference.text_to_motion import plan_motion
        from sign_bridge.ui.figure3d import join_clips, sign_3d_html

        signs = self.instructor(language, away)
        if len(signs):
            from sign_bridge.instructor.viewer import instructor_html

            shown = [signs.clip(g) for g in plan_motion(text, signs.signs()).glosses]
            row = [c for c in shown if c is not None]
            return instructor_html(row, speed=0.5 if slow else 1.0, mirror=mirror) if row else None
        lib = self.library(language)
        plan = plan_motion(text, lib.glosses())
        clips = [c for c in (lib.get(g) for g in plan.glosses) if c is not None]
        if not clips:
            return None
        joined, segments = join_clips(clips, [display(c.gloss) for c in clips])
        return sign_3d_html(joined, speed=0.6 if slow else 1.0, mirror=mirror, height=height,
                            title=" ".join(s.word for s in segments), segments=segments)

    def sample_signs(self, language: str, n: int = 24, away: bool = False) -> list[str]:
        """A few sign names the 3D person knows, for hints."""
        return [display(g) for g in self.known_signs(language, away)[:n]]


class RecognizerSession:
    """One camera's live recognizer: frames in, small JSON updates out."""

    def __init__(self, pipeline: Any, language: str) -> None:
        self.pipeline = pipeline
        self.language = language
        self._last: dict[str, Any] | None = None

    def push(self, t: float, result: HolisticResult) -> dict[str, Any] | None:
        """Process one frame; returns an update when anything visible changed."""
        out = self.pipeline.process_frame(result, now=t)
        msg = self._message(out)
        if msg == self._last and not msg.get("event"):
            return None
        self._last = {k: v for k, v in msg.items() if k != "event"}
        return msg

    def finish(self) -> dict[str, Any]:
        """End the sentence now (the Finish button)."""
        b = self.pipeline.builder
        sentence = self.pipeline.force_end_sentence()
        return {"type": "state", "event": "sentence", "sentence": sentence or "",
                # Nothing was buffered: the builder's tokens are the previous
                # sentence's, so do not send them again with an empty one.
                "tokens": list(getattr(b, "last_tokens", []) or []) if sentence else [],
                "word": b.current_word, "pending": b.pending_sentence}

    def reset(self) -> None:
        """Forget the current sign, word and sentence."""
        self.pipeline.reset()
        self._last = None

    def _message(self, out: Any) -> dict[str, Any]:
        b = self.pipeline.builder
        msg: dict[str, Any] = {
            "type": "state",
            "hands": bool(out.hands_visible),
            "phase": out.phase or ("signing" if out.hands_visible else "idle"),
            "sign": display(out.current_sign) if out.current_sign else None,
            "confidence": round(float(out.confidence), 3),
            "unsure": bool(out.unsure),
            "live": display(out.live_sign) if out.live_sign else None,
            "top": [[display(g), round(float(p), 3)] for g, p in out.top_predictions],
            "word": out.current_word,
            "pending": out.pending_sentence,
        }
        if out.locked_sign:
            msg["event"] = "sign"
            msg["locked"] = display(out.locked_sign)
        if out.finalized_sentence:
            msg["event"] = "sentence"
            msg["sentence"] = out.finalized_sentence
            msg["tokens"] = list(getattr(b, "last_tokens", []) or [])
        return msg
