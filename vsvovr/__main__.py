"""Command line: `python -m vsvovr download [lrdec|fc] [--model-dir DIR]`."""

from __future__ import annotations

import argparse

from . import DECODERS, download


def main() -> int:
    parser = argparse.ArgumentParser(prog="vsvovr")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download the model files and convert them to safetensors")
    dl.add_argument("decoder", nargs="?", default=DECODERS[0], choices=DECODERS)
    dl.add_argument("--model-dir", default=None)
    args = parser.parse_args()
    download(args.decoder, args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
