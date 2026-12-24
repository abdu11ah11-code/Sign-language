"""SignBridge web server: phone and PC open the app in a browser; this laptop runs the AI.

Start it with ``sign-bridge-web`` (add ``--phone`` for an HTTPS link and a QR
code). Routes:

    GET  /                      the app
    GET  /static/...            the app's own files
    GET  /vendor/holistic/...   MediaPipe Holistic for the browser (downloaded
                                once from jsDelivr, then served from this laptop)
    GET  /app/static/person.glb the 3D signer
    WS   /ws?lang=asl           camera landmarks in, recognized signs out
    GET  /api/status            what is ready (models, 3D signer, AI, speech)
    POST /api/compose           signs → English sentence (AI or plain words)
    POST /api/transcribe        WAV recording → text (Whisper on this laptop)
    GET  /api/plan              how a sentence will be signed
    GET  /api/signer            a page where the 3D person signs a sentence
    GET  /api/share             phone link + access code (this laptop only)
    POST /api/key               save the AI key (this laptop only)

Access: pages opened on this laptop itself need nothing. Anyone else (a phone on
Wi-Fi or through the HTTPS link) needs the access code, which the QR code
carries; it is then kept in a cookie. A hosted copy (``create_app(..., public=True)``,
see ``deploy/huggingface``) is open to everyone, and nobody counts as "this laptop".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import secrets
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from pathlib import Path
from typing import Any

from sign_bridge.config import AppConfig, load_config
from sign_bridge.instructor.library import MODEL_FILES
from sign_bridge.language.sentence_ai import key_problem
from sign_bridge.logging_conf import configure_logging, get_logger
from sign_bridge.web.engine import LANGUAGES, BadFrame, Engine, decode_frame
from sign_bridge.web.tunnel import Tunnel, lan_address

log = get_logger(__name__)

STATIC = Path(__file__).with_name("static")
UI_STATIC = Path(__file__).parent.parent / "ui" / "static"
PERSON = UI_STATIC / "person.glb"
#: Of the static folder only the 3D people are served (models, hair, skin textures).
INSTRUCTOR_TEXTURE = re.compile(r"instructor/[a-z_]+\.webp")
HOLISTIC_VERSION = "0.5.1675471629"
HOLISTIC_CDN = f"https://cdn.jsdelivr.net/npm/@mediapipe/holistic@{HOLISTIC_VERSION}/"
#: Only these files are fetched for the browser (complexity 0/1 pose models).
HOLISTIC_FILES = frozenset({
    "holistic.js", "holistic.binarypb", "holistic_solution_packed_assets.data",
    "holistic_solution_packed_assets_loader.js", "holistic_solution_simd_wasm_bin.data",
    "holistic_solution_simd_wasm_bin.js", "holistic_solution_simd_wasm_bin.wasm",
    "holistic_solution_wasm_bin.js", "holistic_solution_wasm_bin.wasm",
    "pose_landmark_full.tflite", "pose_landmark_lite.tflite",
})
COOKIE = "sb_access"
MAX_QUEUE = 90          # frames waiting for the model before the oldest are dropped
MAX_UPLOAD = 20_000_000
#: AI sentences per minute for all visitors on other devices together, so that a shared
#: link cannot use up the owner's free AI quota. This laptop is not counted.
AWAY_AI_PER_MINUTE = 10


class Share:
    """How a phone reaches this laptop (filled in by :func:`main`)."""

    def __init__(self, token: str, port: int) -> None:
        self.token = token
        self.port = port
        self.tunnel_url: str | None = None
        self.tunnel_error: str | None = None
        self.lan_ip = lan_address()

    def links(self) -> dict[str, Any]:
        """Links for the share panel; the phone link prefers the HTTPS tunnel over Wi-Fi."""
        lan = f"http://{self.lan_ip}:{self.port}" if self.lan_ip else None
        best = self.tunnel_url or lan
        return {
            "token": self.token,
            "tunnel": self.tunnel_url, "tunnelError": self.tunnel_error,
            "lan": lan,
            "phone": f"{best}/?k={self.token}" if best else None,
            "secure": bool(self.tunnel_url),
        }


def _token_file(cfg: AppConfig) -> Path:
    return cfg.resolve(Path(cfg.ai.secrets_file)).with_name("web_access_code")


def access_token(cfg: AppConfig) -> str:
    """The access code phones need; kept between runs so a saved link keeps working."""
    path = _token_file(cfg)
    try:
        code = path.read_text(encoding="utf-8").strip()
        if len(code) >= 16:
            return code
    except OSError:
        pass
    code = secrets.token_urlsafe(18)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
    except OSError:
        log.warning("access_code_not_saved", path=str(path))
    return code


def create_app(engine: Engine, share: Share, public: bool = False) -> Any:
    """The Starlette application.

    Args:
        engine: Models, speech and signing.
        share: Phone link and access code (unused when ``public``).
        public: Hosted website: no access code, and the laptop-only routes
            (AI key, phone link) are closed to everyone.
    """
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import (
        FileResponse,
        HTMLResponse,
        JSONResponse,
        PlainTextResponse,
        RedirectResponse,
        Response,
    )
    from starlette.routing import Mount, Route, WebSocketRoute
    from starlette.staticfiles import StaticFiles
    from starlette.websockets import WebSocket, WebSocketDisconnect

    vendor_dir = engine.cfg.resolve(Path("assets/vendor/holistic"))
    vendor_lock = threading.Lock()

    def is_local(conn: Any) -> bool:
        """Opened on this laptop directly (not through the tunnel or the network)."""
        if public:      # behind the host's proxy a visitor can look local
            return False
        host = conn.client.host if conn.client else ""
        forwarded = any(h in conn.headers for h in ("cf-ray", "cf-connecting-ip",
                                                   "x-forwarded-for"))
        return host in ("127.0.0.1", "::1", "localhost") and not forwarded

    def allowed(conn: Any) -> bool:
        if public or is_local(conn):
            return True
        code = conn.cookies.get(COOKIE) or conn.query_params.get("k") or ""
        return secrets.compare_digest(code, share.token)

    away_ai: deque[float] = deque()

    def may_use_ai(conn: Any) -> bool:
        if is_local(conn):
            return True
        now = time.monotonic()
        while away_ai and now - away_ai[0] > 60:
            away_ai.popleft()
        if len(away_ai) >= AWAY_AI_PER_MINUTE:
            return False
        away_ai.append(now)
        return True

    def denied() -> Response:
        return PlainTextResponse(
            "This SignBridge needs its access code. Scan the QR code shown on the laptop.",
            status_code=403)

    def no_store(resp: Response) -> Response:
        resp.headers["Cache-Control"] = "no-store"
        return resp

    async def index(request: Request) -> Response:
        code = request.query_params.get("k")
        if code and secrets.compare_digest(code, share.token):
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie(COOKIE, share.token, max_age=60 * 60 * 24 * 90,
                            httponly=True, samesite="lax", secure=bool(share.tunnel_url))
            return resp
        if not allowed(request):
            return denied()
        return no_store(FileResponse(STATIC / "index.html"))

    async def vendor(request: Request) -> Response:
        name = request.path_params["name"]
        if name not in HOLISTIC_FILES:
            return PlainTextResponse("not found", status_code=404)
        path = vendor_dir / name
        if not path.is_file():
            def fetch() -> None:
                with vendor_lock:
                    if path.is_file():
                        return
                    vendor_dir.mkdir(parents=True, exist_ok=True)
                    log.info("vendor_download", file=name)
                    with urllib.request.urlopen(HOLISTIC_CDN + name, timeout=60) as r:
                        data = r.read()
                    tmp = path.with_suffix(path.suffix + ".part")
                    tmp.write_bytes(data)
                    tmp.replace(path)
            try:
                await asyncio.to_thread(fetch)
            except OSError as exc:
                return PlainTextResponse(
                    f"Could not download {name} (needs internet once): {exc}", status_code=502)
        media = {".js": "text/javascript", ".wasm": "application/wasm"}.get(path.suffix,
                                                                           "application/octet-stream")
        resp = FileResponse(path, media_type=media)
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp

    async def person(request: Request) -> Response:
        if not PERSON.is_file():
            return PlainTextResponse("not installed", status_code=404)
        return FileResponse(PERSON, media_type="model/gltf-binary")

    async def instructor(request: Request) -> Response:
        name = request.path_params["name"]
        path = UI_STATIC / name
        if not (name in MODEL_FILES or INSTRUCTOR_TEXTURE.fullmatch(name)) or not path.is_file():
            return PlainTextResponse("not installed", status_code=404)
        return FileResponse(path, headers={"Cache-Control": "public, max-age=3600"})

    def lang_of(request: Any) -> str:
        lang = str(request.query_params.get("lang", "asl")).lower()
        return lang if lang in LANGUAGES else "asl"

    async def status(request: Request) -> Response:
        if not allowed(request):
            return denied()
        lang = lang_of(request)
        away = not is_local(request)

        def build() -> dict[str, Any]:
            return {
                "models": {lg: engine.model_status(lg) for lg in LANGUAGES},
                "signer": engine.signer_ready(lang, away),
                "signerSigns": len(engine.known_signs(lang, away)),
                "examples": engine.sample_signs(lang, 40, away),
                "ai": engine.ai_ready(),
                "local": is_local(request),
                "hosted": public,
                "aiProvider": engine.cfg.ai.provider,
            }
        return no_store(JSONResponse(await asyncio.to_thread(build)))

    async def compose(request: Request) -> Response:
        if not allowed(request):
            return denied()
        body = await request.json()
        signs = [str(s)[:40] for s in body.get("signs", [])][:40]
        lang = str(body.get("lang", "asl")).lower()
        result = await asyncio.to_thread(engine.compose, signs,
                                         lang if lang in LANGUAGES else "asl",
                                         may_use_ai(request))
        return JSONResponse(result)

    async def transcribe(request: Request) -> Response:
        if not allowed(request):
            return denied()
        data = await request.body()
        if not data or len(data) > MAX_UPLOAD:
            return JSONResponse({"error": "No recording received."}, status_code=400)
        try:
            text = await asyncio.to_thread(engine.transcribe, data)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001 — Whisper missing or failed
            log.warning("transcribe_failed", error=str(exc))
            return JSONResponse({"error": str(exc)}, status_code=503)
        return JSONResponse({"text": text})

    async def plan(request: Request) -> Response:
        if not allowed(request):
            return denied()
        text = str(request.query_params.get("text", ""))[:300]
        result = await asyncio.to_thread(engine.plan, text, lang_of(request),
                                         not is_local(request))
        return JSONResponse(result)

    async def signer(request: Request) -> Response:
        if not allowed(request):
            return denied()
        q = request.query_params
        text = str(q.get("text", ""))[:300]
        height = max(240, min(int(q.get("h", "520") or 520), 1200))
        page = await asyncio.to_thread(engine.sign_page, text, lang_of(request),
                                       q.get("slow") == "1", q.get("mirror") == "1", height,
                                       not is_local(request))
        if page is None:
            return HTMLResponse("<!doctype html><title>No signs</title>", status_code=404)
        return HTMLResponse(page)

    async def share_info(request: Request) -> Response:
        if not is_local(request):
            return JSONResponse({"error": "Only on the laptop."}, status_code=403)
        return no_store(JSONResponse(share.links()))

    async def save_key(request: Request) -> Response:
        if not is_local(request):
            return JSONResponse({"error": "Save the key on the laptop itself."}, status_code=403)
        body = await request.json()
        key = str(body.get("key", "")).strip()
        if problem := key_problem(engine.cfg.ai.provider, key):
            return JSONResponse({"error": problem}, status_code=400)
        await asyncio.to_thread(engine.save_key, key)
        return JSONResponse({"ok": True, "ai": engine.ai_ready()})

    async def ws(socket: WebSocket) -> None:
        if not allowed(socket):
            await socket.close(code=4403)
            return
        await socket.accept()
        lang = lang_of(socket)
        try:
            await socket.send_json({"type": "loading", "lang": lang})
            session = await asyncio.to_thread(engine.new_session, lang)
        except Exception as exc:  # noqa: BLE001 — missing model, load error
            await socket.send_json({"type": "error", "message": str(exc)})
            await socket.close()
            return
        m = engine.model(lang)
        await socket.send_json({"type": "ready", "lang": lang, "signs": len(m.labels),
                                "models": m.count, "mode": session.pipeline.mode})

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        sender_lock = asyncio.Lock()

        async def send(msg: dict[str, Any]) -> None:
            async with sender_lock:
                await socket.send_text(json.dumps(msg, ensure_ascii=False))

        async def worker() -> None:
            while True:
                kind, item = await queue.get()
                if kind == "stop":
                    return
                if kind == "frame":
                    t, res = item
                    msg = await asyncio.to_thread(session.push, t, res)
                elif item == "finish":
                    msg = await asyncio.to_thread(session.finish)
                else:
                    await asyncio.to_thread(session.reset)
                    msg = {"type": "state", "event": "reset", "word": "", "pending": ""}
                if msg:
                    await send(msg)

        task = asyncio.create_task(worker())
        dropped = 0
        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is not None:
                    try:
                        frame = decode_frame(data)
                    except BadFrame:
                        continue
                    if queue.qsize() >= MAX_QUEUE:      # laptop busy: drop the oldest frame
                        try:
                            queue.get_nowait()
                            dropped += 1
                        except asyncio.QueueEmpty:
                            pass
                    queue.put_nowait(("frame", frame))
                    continue
                try:
                    cmd = json.loads(message.get("text") or "{}").get("cmd")
                except json.JSONDecodeError:
                    continue
                if cmd in ("finish", "reset"):
                    queue.put_nowait(("cmd", cmd))
                elif cmd == "ping":
                    await send({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            queue.put_nowait(("stop", None))
            task.cancel()
            if dropped:
                log.info("web_frames_dropped", count=dropped)

    routes = [
        Route("/", index),
        Route("/vendor/holistic/{name}", vendor),
        Route("/app/static/person.glb", person),
        Route("/app/static/{name:path}", instructor),
        Route("/api/status", status),
        Route("/api/compose", compose, methods=["POST"]),
        Route("/api/transcribe", transcribe, methods=["POST"]),
        Route("/api/plan", plan),
        Route("/api/signer", signer),
        Route("/api/share", share_info),
        Route("/api/key", save_key, methods=["POST"]),
        WebSocketRoute("/ws", ws),
        Mount("/static", StaticFiles(directory=STATIC), name="static"),
    ]
    return Starlette(routes=routes)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``sign-bridge-web``."""
    parser = argparse.ArgumentParser(
        prog="sign-bridge-web",
        description="Run SignBridge for phone and PC browsers (the AI runs on this laptop).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--phone", action="store_true",
                        help="also open a free HTTPS link (needs cloudflared) for phones")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser here")
    parser.add_argument("--host", default="0.0.0.0",
                        help="0.0.0.0 lets phones on the same Wi-Fi connect; "
                             "127.0.0.1 = laptop only")
    args = parser.parse_args(argv)

    configure_logging()
    import uvicorn

    cfg = load_config()
    engine = Engine(cfg)
    share = Share(access_token(cfg), args.port)
    tunnel: Tunnel | None = None
    if args.phone:
        tunnel = Tunnel(args.port)

        def open_tunnel() -> None:
            assert tunnel is not None
            share.tunnel_url = tunnel.start()
            share.tunnel_error = tunnel.error
            if share.tunnel_url:
                print(f"\n  Phone link (HTTPS): {share.links()['phone']}\n", flush=True)
            else:
                print(f"\n  No HTTPS link: {tunnel.error}\n", flush=True)
        threading.Thread(target=open_tunnel, name="tunnel", daemon=True).start()

    engine.warm_up()
    local = f"http://127.0.0.1:{args.port}/"
    print(f"\n  SignBridge is running.\n  On this laptop: {local}", flush=True)
    if share.lan_ip:
        print(f"  Same Wi-Fi:     http://{share.lan_ip}:{args.port}/?k={share.token}", flush=True)
    print("  Press Ctrl+C to stop.\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(local)).start()
    try:
        uvicorn.run(create_app(engine, share), host=args.host, port=args.port,
                    log_level="warning", ws_max_size=1 << 20)
    finally:
        if tunnel:
            tunnel.stop()


if __name__ == "__main__":
    main()
