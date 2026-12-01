"""Install the pinned upstream SAM source and verify its model files."""

import argparse
import bz2
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from .inference import LANDMARK_MODEL, SAM_CHECKPOINT, WEIGHTS_DIR


SAM_SOURCE = "https://github.com/yuval-alaluf/SAM.git"
SAM_REVISION = "c1895aef275e702fba7560284dc16df60d65210e"
SAM_URL = (
    "https://huggingface.co/aimi-models/sam-aging/resolve/"
    "f05249c0faa14a1d0c0347fdc2cb8131503db74a/sam_ffhq_aging.pt"
)
SAM_HASH = "6fbd6085e2e6001f51f6dee896ae5ba7bd6c3fab5c06fadba75f2a12188ba143"
LANDMARK_URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
LANDMARK_ARCHIVE_SIZE = 64_040_097
LANDMARK_HASH = "fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f"


def git(*args, **kwargs):
    return subprocess.run(["git", "-c", "core.autocrlf=false", *map(str, args)], check=True, **kwargs)


def install_source() -> None:
    source = WEIGHTS_DIR / "sam_runtime"
    patch = Path(__file__).with_name("sam-runtime.patch")
    if source.exists():
        version = git("-C", source, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
        if version != SAM_REVISION:
            raise RuntimeError(f"Unexpected SAM revision at {source}: {version}")
        git("-C", source, "apply", "--reverse", "--check", patch)
        return

    with tempfile.TemporaryDirectory(dir=WEIGHTS_DIR, prefix="sam-source-") as directory:
        checkout = Path(directory) / "checkout"
        git("init", "--quiet", checkout)
        git("-C", checkout, "fetch", "--depth=1", "--no-tags", SAM_SOURCE, SAM_REVISION)
        git("-C", checkout, "checkout", "--detach", SAM_REVISION)
        git("-C", checkout, "apply", "--whitespace=error", patch)
        checkout.rename(source)


def download(url: str, path: Path) -> None:
    curl = "curl.exe" if shutil.which("curl.exe") else "curl"
    subprocess.run(
        [curl, "--fail", "--location", "--retry", "2", "--connect-timeout", "20", "--output", str(path), url],
        check=True,
    )


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"{path.name} SHA-256 mismatch: {actual}")


def install_weights(sam_url: str) -> None:
    checkpoint = WEIGHTS_DIR / SAM_CHECKPOINT
    landmarks = WEIGHTS_DIR / LANDMARK_MODEL
    with tempfile.TemporaryDirectory(dir=WEIGHTS_DIR, prefix="sam-files-") as directory:
        stage = Path(directory)
        if checkpoint.is_file():
            verify_digest(checkpoint, SAM_HASH)
        else:
            candidate = stage / SAM_CHECKPOINT
            download(sam_url, candidate)
            verify_digest(candidate, SAM_HASH)
            candidate.replace(checkpoint)

        if not landmarks.is_file():
            archive = WEIGHTS_DIR / (LANDMARK_MODEL + ".bz2")
            if not archive.is_file() or archive.stat().st_size != LANDMARK_ARCHIVE_SIZE:
                archive = stage / archive.name
                download(LANDMARK_URL, archive)
            decompressed = stage / LANDMARK_MODEL
            with bz2.open(archive, "rb") as original, decompressed.open("wb") as target:
                shutil.copyfileobj(original, target)
            verify_digest(decompressed, LANDMARK_HASH)
            decompressed.replace(landmarks)
        else:
            verify_digest(landmarks, LANDMARK_HASH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="install only the upstream source")
    parser.add_argument("--sam-url", default=SAM_URL, help="alternate URL for the identical SAM checkpoint")
    args = parser.parse_args()
    WEIGHTS_DIR.mkdir(exist_ok=True)
    install_source()
    if not args.source_only:
        install_weights(args.sam_url)
    print(f"SAM assets: {WEIGHTS_DIR}")


if __name__ == "__main__":
    main()
