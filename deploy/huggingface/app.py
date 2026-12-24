"""SignBridge as a Hugging Face Space (Gradio SDK, ZeroGPU).

Gradio's Server mode serves SignBridge's own web page. The browser finds the hand,
body and lip points, the recognizer runs on the Space's CPU, and only Whisper
(speech to text) borrows the GPU.

The trained models and sign animations are not public, so the Space holds them as one
encrypted file; the key is the Space secret ``SIGNBRIDGE_BUNDLE_KEY``.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tarfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import spaces  # must come before anything that touches CUDA

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["SIGN_BRIDGE_CONFIG"] = str(ROOT / "config.yaml")


def unpack_models() -> None:
    """Decrypt ``models.enc`` into ``models/`` and ``assets/sign_animations/``."""
    from cryptography.fernet import Fernet

    key = os.environ.get("SIGNBRIDGE_BUNDLE_KEY", "")
    if not key:
        raise RuntimeError("Set the Space secret SIGNBRIDGE_BUNDLE_KEY to unlock the models.")
    data = Fernet(key.encode()).decrypt((ROOT / "models.enc").read_bytes())
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(ROOT, filter="data")


unpack_models()

import secrets  # noqa: E402

import whisper  # noqa: E402
from gradio import Server  # noqa: E402

from sign_bridge.config import load_config  # noqa: E402
from sign_bridge.logging_conf import configure_logging  # noqa: E402
from sign_bridge.web.engine import Engine, wav_to_mono  # noqa: E402
from sign_bridge.web.server import MAX_UPLOAD, Share, create_app  # noqa: E402

configure_logging()
cfg = load_config()
engine = Engine(cfg)

ON_ZERO = bool(os.environ.get("SPACES_ZERO_GPU"))
speech = whisper.load_model(cfg.stt.whisper_model, device="cpu")
if ON_ZERO:
    speech = speech.to("cuda")

server = Server(title="SignBridge", docs_url=None, redoc_url=None, openapi_url=None)


@spaces.GPU(duration=20)
def _write_down(audio):  # noqa: ANN001, ANN202
    result = speech.transcribe(audio, language=cfg.stt.language, fp16=ON_ZERO)
    return str(result.get("text", "")).strip()


@server.api(name="transcribe")
def transcribe(wav_base64: str) -> str:
    """Text spoken in a WAV recording (base64)."""
    if len(wav_base64) > MAX_UPLOAD * 4 // 3:
        raise ValueError("That recording is too long.")
    audio = wav_to_mono(base64.b64decode(wav_base64), cfg.audio.sample_rate)
    if len(audio) < cfg.audio.sample_rate * 0.3:
        raise ValueError("That recording was too short.")
    return _write_down(audio[: cfg.audio.sample_rate * 60])


site = create_app(engine, Share(secrets.token_urlsafe(18), 7860), public=True)
server.router.routes[:0] = site.routes      # our page first, then Gradio's API routes

if __name__ == "__main__":
    engine.warm_up(speech=False)
    server.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")),
                  ssr_mode=False, show_error=True)
