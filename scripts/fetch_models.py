"""Download a model bundle (zip of the models/ folder) and unpack it safely.

    python scripts/fetch_models.py            # uses the environment variables below
    REVIEWGUARD_MODEL_URL     HTTPS URL of the bundle
    REVIEWGUARD_MODEL_SHA256  expected SHA-256 of the bundle (required)
    REVIEWGUARD_MODEL_TOKEN   optional bearer token (keep it in secrets, never in code)

Create a bundle after training:  python scripts/fetch_models.py --pack model_bundle.zip
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.settings import get_paths  # noqa: E402
from utils.helpers import load_json, sha256_file  # noqa: E402


def pack(destination: Path, model_dir: Path) -> str:
    manifest = load_json(model_dir / "manifest.json")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["manifest.json", *manifest["required_files"]]:
            z.write(model_dir / name, name)
    return sha256_file(destination)


class _NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward the bearer token to a redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing to follow a non-HTTPS redirect")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.headers.pop("Authorization", None)
        return new


def extract(bundle: Path, model_dir: Path) -> None:
    with zipfile.ZipFile(bundle) as z:
        root = model_dir.resolve()
        for info in z.infolist():
            if not (root / info.filename).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe path in bundle: {info.filename}")
        z.extractall(root)


def fetch(url: str, sha256: str, model_dir: Path, token: str | None = None) -> None:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("The model URL must use HTTPS")
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "bundle.zip"
        opener = urllib.request.build_opener(_NoAuthRedirect)
        with opener.open(request, timeout=300) as response, open(target, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        actual = sha256_file(target)
        if actual.lower() != sha256.lower():
            raise ValueError(f"Checksum mismatch: expected {sha256}, got {actual}")
        model_dir.mkdir(parents=True, exist_ok=True)
        extract(target, model_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, help="Write a bundle from the local models/ folder")
    args = parser.parse_args()
    model_dir = get_paths().models
    if args.pack:
        print(f"Wrote {args.pack}\nREVIEWGUARD_MODEL_SHA256={pack(args.pack, model_dir)}")
        return
    url, digest = os.environ.get("REVIEWGUARD_MODEL_URL"), os.environ.get("REVIEWGUARD_MODEL_SHA256")
    if not url or not digest:
        raise SystemExit("Set REVIEWGUARD_MODEL_URL and REVIEWGUARD_MODEL_SHA256.")
    fetch(url, digest, model_dir, os.environ.get("REVIEWGUARD_MODEL_TOKEN"))
    print(f"Models unpacked into {model_dir}")


if __name__ == "__main__":
    main()
