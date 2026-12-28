"""Build (and optionally upload) the SignBridge Hugging Face Space.

    python deploy/huggingface/build.py --assets <checkout with models/> --out <folder>
    python deploy/huggingface/build.py --assets ... --out ... --push <user>/signbridge

``--assets`` is the project folder that holds the trained ``models/`` and
``assets/sign_animations/`` (both git-ignored). They go into ``models.enc``, encrypted
with the key in ``<assets>/.streamlit/space_bundle_key`` (made on the first run,
git-ignored). ``--push`` needs ``huggingface_hub`` and a saved Hugging Face login.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
#: Tracked files the hosted app needs.
SHIPPED = ("src", "assets/vendor/holistic", "config.yaml", "LICENSE",
           "THIRD_PARTY_NOTICES.md")


def bundle_files(assets: Path) -> list[Path]:
    """The models the ``*_latest.json`` pointers use, plus the sign animations."""
    models = assets / "models"
    files: list[Path] = []
    for lang in ("asl", "psl"):
        pointer = models / f"{lang}_latest.json"
        meta = json.loads(pointer.read_text(encoding="utf-8"))
        files.append(pointer)
        for stem in meta.get("ensemble") or [meta["stem"]]:
            files += [models / f"{stem}{ext}" for ext in (".keras", ".labels.json",
                                                         ".scaler.joblib")]
    files += sorted((assets / "assets" / "sign_animations").glob("*.json.gz"))
    return files


def bundle_key(assets: Path) -> bytes:
    """The encryption key, kept between builds."""
    from cryptography.fernet import Fernet

    path = assets / ".streamlit" / "space_bundle_key"
    if not path.is_file():
        path.write_bytes(Fernet.generate_key())
    return path.read_bytes().strip()


def build(assets: Path, out: Path) -> None:
    """Fill ``out`` with everything the Space repository holds."""
    from cryptography.fernet import Fernet

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tracked = subprocess.run(["git", "ls-files", *SHIPPED], cwd=REPO, check=True,
                             capture_output=True, text=True).stdout.splitlines()
    for name in tracked:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, out / name)
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copy2(HERE / name, out / name)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path in bundle_files(assets):
            tar.add(path, arcname=path.relative_to(assets).as_posix())
    (out / "models.enc").write_bytes(Fernet(bundle_key(assets)).encrypt(buf.getvalue()))


def push(assets: Path, out: Path, repo_id: str) -> None:
    """Create the public Space if needed, set its secret and upload the files."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio",
                    space_hardware="zero-a10g", exist_ok=True)
    api.add_space_secret(repo_id, "SIGNBRIDGE_BUNDLE_KEY", bundle_key(assets).decode())
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=out,
                      delete_patterns="*", commit_message="Update SignBridge")
    print(f"https://huggingface.co/spaces/{repo_id}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--push", metavar="USER/SPACE")
    args = parser.parse_args()
    build(args.assets.resolve(), args.out.resolve())
    if args.push:
        push(args.assets.resolve(), args.out.resolve(), args.push)


if __name__ == "__main__":
    main()
