"""Optional. Get the funneled LFW archive or reuse an existing verified copy."""

import hashlib
import tarfile
import urllib.request
import shutil
import tempfile
from pathlib import Path

# Mirrors the remote metadata for FUNNELED_ARCHIVE in sklearn.datasets._lfw.
URL = "https://ndownloader.figshare.com/files/5976015"
SHA = "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a"


def download():
    parent = Path("data/raw/lfw")
    parent.mkdir(parents=True, exist_ok=True)
    if (parent / "lfw_funneled").is_dir():
        print(
            "Existing extraction found. Skipping download. Run part_a.py to inspect it."
        )
        return
    archive = parent / "lfw-funneled.tgz"
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        path = archive if archive.exists() else Path(temp) / "download"
        if not path.exists():
            with urllib.request.urlopen(URL, timeout=90) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != SHA:
            raise ValueError(
                "Archive checksum mismatch. Check the source or upload a complete archive."
            )
        if path != archive:
            path.rename(archive)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(temp, filter="data")
        (Path(temp) / "lfw_funneled").rename(parent / "lfw_funneled")
        print("Archive verified and extracted.")


if __name__ == "__main__":
    download()
