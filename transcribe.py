#!/usr/bin/env python3
"""Download a Gyrus Tamil speech-to-text model from Hugging Face (first run only) and transcribe audio with it.

    python transcribe.py audio.wav                              # gyrus-tamil-large, greedy
    python transcribe.py audio.wav --model large-turbo          # fastest model
    python transcribe.py audio.wav --mode best                  # most accurate decoding (needs kenlm)
    python transcribe.py recordings/ --timestamps --out_dir transcripts

This is a thin wrapper: every option except --model and --models_dir is passed on to the model's own infer.py.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = ("large", "large-turbo", "medium")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="audio files and/or folders")
    ap.add_argument("--model", default="large", choices=MODELS)
    ap.add_argument("--mode", default="greedy", choices=["greedy", "best"])
    ap.add_argument("--models_dir", default="models", help="where models are stored (default: ./models)")
    a, rest = ap.parse_known_args()

    name = f"gyrus-tamil-{a.model}"
    # greedy decoding does not use the language models in lm/ (about 3 GB), so they are only fetched for --mode best
    path = snapshot_download(f"GyrusAI/{name}", local_dir=Path(a.models_dir) / name,
                             ignore_patterns=None if a.mode == "best" else ["lm/*"])
    cmd = [sys.executable, str(Path(path) / "infer.py"), *a.inputs, "--mode", a.mode, *rest]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
