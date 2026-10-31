"""Build the README demo figure: original | detections | heatmap for each sample.

    python tools/make_demo.py
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phone_defect.inference import ScratchDetector, draw_result, probability_heatmap  # noqa: E402
from phone_defect.data import read_image  # noqa: E402


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", default=["samples/scratched_1.jpg", "samples/scratched_3.jpg",
                                                  "samples/clean_1.jpg"])
    p.add_argument("--model", default="models/scratch_unet.keras")
    p.add_argument("--out", default="docs/demo.jpg")
    p.add_argument("--width", type=int, default=560, help="width of each panel")
    args = p.parse_args()

    detector = ScratchDetector(args.model)
    rows = []
    for path in args.images:
        img = read_image(path)
        result = detector.detect(img)
        verdict = f"{len(result.defects)} scratches found" if result.has_defects else "No scratches"
        panels = [label(img, "Input"), label(draw_result(img, result), verdict),
                  label(probability_heatmap(result), "Probability heatmap")]
        h = round(img.shape[0] * args.width / img.shape[1])
        rows.append(np.hstack([cv2.resize(pnl, (args.width, h), interpolation=cv2.INTER_AREA) for pnl in panels]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Saved {args.out}")
