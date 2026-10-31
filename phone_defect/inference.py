"""Run a trained model on images and turn the probability map into defects."""
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .model import load_trained_model

OVERLAY_COLOR = (255, 40, 40)
BOX_COLOR = (0, 255, 120)


@dataclass
class Defect:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    area_px: int


@dataclass
class DetectionResult:
    defects: list = field(default_factory=list)
    probability: np.ndarray = None  # float32 map at original resolution
    used_contrast_boost: bool = False

    @property
    def has_defects(self):
        return bool(self.defects)

    def to_dict(self):
        return {
            "has_defects": self.has_defects,
            "num_defects": len(self.defects),
            "used_contrast_boost": self.used_contrast_boost,
            "defects": [asdict(d) for d in self.defects],
        }


def boost_contrast(img, alpha=1.5, beta=0):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


class ScratchDetector:
    def __init__(self, model_path, threshold=0.5, min_area=15, contrast_fallback=True):
        """
        threshold: probability above which a pixel counts as scratch.
        min_area: smallest region kept, in pixels at the model's input resolution.
        contrast_fallback: if nothing is found, retry once on a contrast-boosted image.
        """
        self.model = load_trained_model(model_path)
        self.input_hw = tuple(self.model.input_shape[1:3])
        self.threshold = threshold
        self.min_area = min_area
        self.contrast_fallback = contrast_fallback

    def predict_probability(self, img_rgb):
        """Return the scratch probability map at the model's input resolution."""
        h, w = self.input_hw
        x = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return self.model.predict(x[None], verbose=0)[0, :, :, 0]

    def _find_defects(self, prob, original_hw):
        binary = (prob > self.threshold).astype(np.uint8)
        # Join scratch fragments that are a pixel or two apart into one region.
        joined = cv2.dilate(binary, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

        sy = original_hw[0] / prob.shape[0]
        sx = original_hw[1] / prob.shape[1]
        defects = []
        for i in range(1, n):
            region = (labels == i) & (binary == 1)
            area = int(region.sum())
            if area < self.min_area:
                continue
            x, y, w, h = stats[i, :4]
            defects.append(Defect(
                x=int(x * sx), y=int(y * sy), width=int(w * sx), height=int(h * sy),
                confidence=round(float(prob[region].mean()), 3),
                area_px=int(area * sx * sy),
            ))
        defects.sort(key=lambda d: d.confidence, reverse=True)
        return defects

    def detect(self, img_rgb):
        original_hw = img_rgb.shape[:2]
        prob = self.predict_probability(img_rgb)
        defects = self._find_defects(prob, original_hw)
        boosted = False

        if not defects and self.contrast_fallback:
            boosted_prob = self.predict_probability(boost_contrast(img_rgb))
            boosted_defects = self._find_defects(boosted_prob, original_hw)
            if boosted_defects:
                prob, defects, boosted = boosted_prob, boosted_defects, True

        full_prob = cv2.resize(prob, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_LINEAR)
        return DetectionResult(defects=defects, probability=full_prob, used_contrast_boost=boosted)


def draw_result(img_rgb, result, threshold=0.5, show_boxes=True):
    """Return a copy of the image with scratches tinted and boxed."""
    out = img_rgb.copy()
    mask = result.probability > threshold
    tint = np.zeros_like(out)
    tint[:] = OVERLAY_COLOR
    out[mask] = cv2.addWeighted(out, 0.35, tint, 0.65, 0)[mask]

    if show_boxes:
        scale = max(out.shape[:2]) / 1000
        thickness = max(2, int(2 * scale))
        font_scale = 0.6 * scale
        for i, d in enumerate(result.defects, 1):
            cv2.rectangle(out, (d.x, d.y), (d.x + d.width, d.y + d.height), BOX_COLOR, thickness)
            label = f"#{i} {d.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            ty = max(d.y - 6, th + 6)
            cv2.rectangle(out, (d.x, ty - th - 6), (d.x + tw + 6, ty + 2), BOX_COLOR, -1)
            cv2.putText(out, label, (d.x + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (0, 0, 0), max(1, thickness - 1), cv2.LINE_AA)
    return out


def probability_heatmap(result):
    heat = (np.clip(result.probability, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
