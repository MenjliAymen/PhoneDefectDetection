"""Turn hand-drawn yellow annotations into training masks.

Draw over scratches in bright yellow on a copy of the photo (any image editor),
then run this to produce the black/yellow mask the training script expects:

    python tools/make_mask.py annotated.png Images/mask/my_photo.jpg
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phone_defect.data import annotation_to_binary, read_image  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("annotated", help="photo with scratches painted in yellow")
    p.add_argument("output", help="where to save the mask")
    args = p.parse_args()

    binary = annotation_to_binary(read_image(args.annotated))
    mask = np.zeros((*binary.shape, 3), np.uint8)
    mask[binary == 1] = (0, 255, 255)  # BGR yellow
    cv2.imwrite(args.output, mask)
    print(f"Saved mask with {int(binary.sum())} scratch pixels to {args.output}")
