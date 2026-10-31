"""Detect scratches on phone screen photos from the command line.

Examples:
    python predict.py samples/scratched_1.jpg
    python predict.py path/to/folder --out results --threshold 0.4
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2

from phone_defect.data import IMAGE_EXTS, read_image
from phone_defect.inference import ScratchDetector, draw_result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="image files and/or folders")
    p.add_argument("--model", default="models/scratch_unet.keras")
    p.add_argument("--out", default="results", help="folder for annotated images and results.json")
    p.add_argument("--threshold", type=float, default=0.5, help="pixel probability threshold (0-1)")
    p.add_argument("--min-area", type=int, default=15, help="ignore regions smaller than this (model pixels)")
    p.add_argument("--no-contrast-fallback", action="store_true",
                   help="don't retry with boosted contrast when nothing is found")
    return p.parse_args()


def collect_images(inputs):
    for item in map(Path, inputs):
        if item.is_dir():
            yield from sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        elif item.is_file():
            yield item
        else:
            print(f"Skipping missing path: {item}")


def main():
    args = parse_args()
    detector = ScratchDetector(args.model, args.threshold, args.min_area, not args.no_contrast_fallback)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for path in collect_images(args.inputs):
        img = read_image(path)
        result = detector.detect(img)
        annotated = draw_result(img, result, args.threshold)
        cv2.imwrite(str(out_dir / f"{path.stem}_detected.jpg"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

        report[str(path)] = result.to_dict()
        verdict = f"{len(result.defects)} scratch(es)" if result.has_defects else "no scratches"
        best = f", top confidence {result.defects[0].confidence:.0%}" if result.has_defects else ""
        print(f"{path.name}: {verdict}{best}")

    (out_dir / "results.json").write_text(json.dumps(report, indent=2))
    print(f"\nAnnotated images and results.json written to {out_dir}/")


if __name__ == "__main__":
    main()
