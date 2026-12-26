"""Fetch the two freMTPL2 files from the registered CASdatasets source revision."""

from hashlib import sha1, sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


REVISION = "e51f30edc0b8dbfe096cad2d0967d42ce3707f63"
SOURCE = f"https://raw.githubusercontent.com/dutangc/CASdatasets/{REVISION}/data"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {
    "freMTPL2freq.rda": (9_323_324, "b5c266d5cfdeb9ca4d163e2bbd44caa06d319f57"),
    "freMTPL2sev.rda": (267_645, "ee2f09515749fb3917f8d120ac4efac1994ac802"),
}


def verify_file(path, size, expected_blob):
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"Unexpected size for {path.name}: {len(data):,} bytes")
    git_blob = sha1(f"blob {size}\0".encode() + data, usedforsecurity=False)
    if git_blob.hexdigest() != expected_blob:
        raise ValueError(f"Git blob ID does not match the source for {path.name}")
    return sha256(data).hexdigest()


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, (size, blob) in FILES.items():
        destination = RAW_DIR / name
        if destination.exists():
            digest = verify_file(destination, size, blob)
        else:
            download = NamedTemporaryFile(dir=RAW_DIR, suffix=".part", delete=False)
            temporary = Path(download.name)
            try:
                with download:
                    with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
                        copyfileobj(response, download)
                digest = verify_file(temporary, size, blob)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"{name}  {size:,} bytes  SHA-256 {digest}")


if __name__ == "__main__":
    main()
