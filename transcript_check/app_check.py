"""Collect the evidence for reports/app_check.txt and time one real upload.

    python -m transcript_check.app_check --image data/stub/images/<page>.png

It records: the line the app prints on start, one prediction with its input and
time (OCR included), the message for a bad input, and the message the app gives
when MODEL_VERSION names a version that does not exist.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from transcript_check.predictor import InputError, Predictor

REPEATS = 3  # the first call loads OCR and the backbone, so we report each run


def missing_version_message(root):
    env = dict(os.environ, MODEL_ROOT=str(root), MODEL_VERSION="v9999")
    done = subprocess.run(
        [sys.executable, "app.py"], env=env, capture_output=True, text=True, timeout=120
    )
    return (done.stderr or done.stdout).strip().splitlines()[-1]


def bad_input_message(predictor):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("this is not an image")
    try:
        predictor.predict(f.name)
    except InputError as err:
        return f"upload {Path(f.name).name} (a text file) -> {err}"
    finally:
        os.unlink(f.name)
    return "upload a text file -> no error raised (this is a bug)"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, help="a page image to score")
    parser.add_argument("--root", default=os.environ.get("MODEL_ROOT", "registry"))
    parser.add_argument("--version", default=os.environ.get("MODEL_VERSION"))
    parser.add_argument("--out", default="reports/app_check.txt")
    parser.add_argument("--limit", type=float, default=5.0, help="seconds allowed")
    args = parser.parse_args(argv)

    predictor = Predictor.from_registry(args.root, args.version)
    lines = [
        f"Transcript Check app check, {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "1. Line printed on start:",
        f"   {predictor.describe()}",
        "",
        "2. One prediction (OCR included):",
    ]
    times = []
    for i in range(REPEATS):
        score, seconds = predictor.timed_predict(args.image)
        times.append(seconds)
        lines.append(
            f"   run {i + 1}: {args.image} -> score {score:.3f} "
            f"({predictor.label(score)}), {seconds:.2f} s"
        )
    verdict = "under" if max(times[1:] or times) < args.limit else "OVER"
    lines += [
        f"   after warm-up, slowest run is {max(times[1:] or times):.2f} s: "
        f"{verdict} the {args.limit:.0f} s limit",
        "",
        "3. Bad input:",
        f"   {bad_input_message(predictor)}",
        "",
        "4. Missing version (MODEL_VERSION=v9999 python app.py):",
        f"   {missing_version_message(args.root)}",
        "",
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
