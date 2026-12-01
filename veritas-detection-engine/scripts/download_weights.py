"""Download the model weights from a GitHub Release into weights/.

    python scripts/download_weights.py \
        --base-url https://github.com/<user>/<repo>/releases/download/v0.1.0
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

# the .data file must stay beside the .onnx file
FILES = ("image_artifact.onnx", "image_artifact.onnx.data")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("WEIGHTS_BASE_URL"))
    ap.add_argument("--dest", type=Path, default=Path("weights"))
    args = ap.parse_args()
    if not args.base_url:
        sys.exit("Pass --base-url (or set WEIGHTS_BASE_URL): the release's download URL.")
    args.dest.mkdir(exist_ok=True)
    for name in FILES:
        target = args.dest / name
        if target.exists():
            print("already there:", target)
            continue
        url = f"{args.base_url.rstrip('/')}/{name}"
        print("downloading", url)
        part = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(target)  # only a complete download gets the real name
    print("done")


if __name__ == "__main__":
    main()
