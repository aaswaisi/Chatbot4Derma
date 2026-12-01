"""Download the pinned multilingual-e5-small files and verify their checksums.

Usage: python -m derma.fetch_model DEST
"""
import hashlib
import os
import sys
import urllib.request

REPO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {   # file in the repository -> (local name, sha256)
    "onnx/model.onnx": ("model.onnx", "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"),
    "tokenizer.json": ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    for remote, (local, digest) in FILES.items():
        path = os.path.join(dest, local)
        if os.path.exists(path) and sha256_of(path) == digest:
            print(f"{local}: already present", flush=True)
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}"
        tmp = path + ".part"
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            for block in iter(lambda: r.read(1 << 20), b""):
                f.write(block)
        got = sha256_of(tmp)
        if got != digest:
            os.remove(tmp)
            sys.exit(f"{local}: checksum mismatch (got {got})")
        os.replace(tmp, path)
        print(f"{local}: downloaded, {os.path.getsize(path):,} bytes", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m derma.fetch_model DEST")
    fetch(sys.argv[1])
