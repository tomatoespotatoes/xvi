"""Download and verify the Muse Glimmer 1.5 weights for rafer-rdna4."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
REVISION = "f20fac75066605b274f66f86defa22bc4533fe5f"
FILES = {
    "8700": ("Muse-Glimmer-1.5-30B-Uncensored-RCO-8700M-IQ2_XXS_RM.gguf", 8699840960,
             "851d622f3d1d3571a660aa7f5afbc9f49846fa2ca2319f65d66f9e3f9563ea12"),
    "draft": ("dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", 1573620736,
              "ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a"),
}


def verify(path, size, sha256):
    print(f"Checking {path.name}", flush=True)
    if path.stat().st_size != size:
        raise SystemExit(f"Wrong size for {path}. Expected {size} bytes.")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"SHA-256 mismatch for {path}. Move it aside before retrying.")
    print(f"Verified SHA-256  {sha256}", flush=True)


def fetch(key, directory):
    name, size, sha256 = FILES[key]
    path = directory / name
    if path.exists():
        verify(path, size, sha256)
        return
    # Prefer Hugging Face's chunked transfer when installed. A stock
    # Windows machine can use its bundled curl without Python packages.
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None
    if hf_hub_download is not None:
        print(f"Downloading {name} ({size / 1e9:.2f} GB)", flush=True)
        hf_hub_download(REPO, name, revision=REVISION, local_dir=directory, token=False)
        verify(path, size, sha256)
        return
    temp = directory / (name + ".part")
    start = temp.stat().st_size if temp.exists() else 0
    if start < size:
        if shutil.disk_usage(directory).free < size - start:
            raise SystemExit(f"Need {(size-start)/2**30:.2f} GiB free in {directory}.")
        curl = shutil.which("curl")
        if not curl:
            raise SystemExit("curl is required to fetch the model.")
        print(f"Downloading {name} ({size / 1e9:.2f} GB)", flush=True)
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        subprocess.run([curl, "--fail", "--location", "--proto", "=https", "--retry", "4",
                        "--progress-bar", "--continue-at", "-", "--output", str(temp), url], check=True)
    verify(temp, size, sha256)
    temp.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", choices=["8700"], default="8700")
    parser.add_argument("--draft", action="store_true", help="Also fetch the optional Q4_0 DFlash2 drafter")
    parser.add_argument("--directory", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    fetch(args.weights, args.directory)
    if args.draft:
        fetch("draft", args.directory)


if __name__ == "__main__":
    main()
