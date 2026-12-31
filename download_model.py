"""Download a pinned official YOLOP model and verify its SHA-256 digest."""
import hashlib
import os
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

REVISION = "8d8f68df318c71f01d6f813c024df646c7d1978f"
URL = f"https://raw.githubusercontent.com/hustvl/YOLOP/{REVISION}/weights/yolop-640-640.onnx"
SHA256 = "cd66a3e0087a7258ae07768cc02cb742eed93865727ae4c9baf969b8fa190696"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_weights(path):
    target = Path(path)
    if target.exists() and digest(target) == SHA256:
        print(f"Model already verified: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as temp:
        partial = Path(temp.name)
    try:
        for attempt in range(3):
            try:
                print(f"Downloading pinned YOLOP weights (attempt {attempt + 1}/3)", flush=True)
                with urllib.request.urlopen(URL, timeout=60) as response, partial.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                break
            except (OSError, HTTPException) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Could not download YOLOP weights from {URL} to {target}: {exc}") from exc
                time.sleep(attempt + 1)
        if digest(partial) != SHA256:
            raise RuntimeError("Model checksum mismatch; existing weights were not replaced.")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {target}\nSHA-256 {SHA256}")


if __name__ == "__main__":
    ensure_weights(os.getenv("LANESIGHT_MODEL", Path(__file__).parent / "weights" / "yolop-640-640.onnx"))
