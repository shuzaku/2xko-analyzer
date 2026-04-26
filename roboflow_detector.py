"""
Roboflow-based UI detector for Street Fighter 6 videos.
Use a model trained on Roboflow (e.g. object detection with classes: counter, punish_counter, reversal, cross_up).
Set ROBOFLOW_API_KEY and pass --roboflow model_id to use this instead of OCR.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional


# Map common Roboflow class names to canonical display names (optional)
CLASS_NAME_MAP = {
    "counter": "COUNTER",
    "counter_hit": "COUNTER HIT",
    "counter hit": "COUNTER HIT",
    "punish": "PUNISH",
    "punish_counter": "PUNISH COUNTER",
    "punish counter": "PUNISH COUNTER",
    "tag": "TAG",
    "tag_cancel": "TAG CANCEL",
    "tag cancel": "TAG CANCEL",
    "tag_launcher": "TAG LAUNCHER",
    "tag launcher": "TAG LAUNCHER",
    "assist": "ASSIST",
    "fusion_super": "FUSION SUPER",
    "fusion super": "FUSION SUPER",
    "super": "SUPER",
    "awakening": "AWAKENING",
    "perfect": "PERFECT",
    "ko": "K.O.",
    "k.o.": "K.O.",
    "double_ko": "DOUBLE K.O.",
    "double ko": "DOUBLE K.O.",
    "double_k.o.": "DOUBLE K.O.",
    "time_out": "TIME OUT",
    "time out": "TIME OUT",
    "break_bonus": "BREAK BONUS",
    "break bonus": "BREAK BONUS",
    "handshake_tag": "HANDSHAKE TAG",
    "handshake tag": "HANDSHAKE TAG",
    "hard_knockdown": "HARD KNOCKDOWN",
    "hard knockdown": "HARD KNOCKDOWN",
    "interrupt": "INTERRUPT",
    "limit_strike": "LIMIT STRIKE",
    "limit strike": "LIMIT STRIKE",
    "parry": "PARRY",
    "retreating_guard": "RETREATING GUARD",
    "retreating guard": "RETREATING GUARD",
    "push_assist": "PUSH ASSIST",
    "push assist": "PUSH ASSIST",
}


def normalize_class_name(name: str) -> str:
    """Convert model class name to canonical display name."""
    key = name.strip().lower().replace("  ", " ")
    return CLASS_NAME_MAP.get(key, name.strip().upper().replace("_", " "))


class RoboflowDetector:
    """
    Detects SF6 UI elements using a Roboflow-trained model.
    Same interface as UIDetector: detect_ui_elements(frame), detect_in_region(frame, region).
    """

    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
        confidence: float = 0.5,
    ):
        """
        Initialize the Roboflow detector.

        Args:
            model_id: Roboflow model id (e.g. "street-fighter-ui/1" or "project_id/version")
            api_key: Roboflow API key (or set ROBOFLOW_API_KEY env var)
            confidence: Minimum confidence for detections (0-1)
        """
        try:
            from inference import get_model
        except ImportError:
            raise ImportError(
                "Roboflow inference is required. Install with: pip install inference\n"
                "For GPU: pip install inference-gpu"
            )
        import os
        api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            raise ValueError(
                "Roboflow API key required. Set ROBOFLOW_API_KEY env var or pass api_key=..."
            )
        print(f"Loading Roboflow model: {model_id}")
        self._model = get_model(model_id=model_id, api_key=api_key)
        self.confidence = confidence

    def _run_inference(self, image: np.ndarray) -> List[Tuple[str, float]]:
        """
        Run model on image and return (element_name, x_center_px) tuples.
        x_center_px is in the coordinate space of `image`.
        """
        img_width = image.shape[1]
        try:
            results = self._model.infer(image, confidence=self.confidence)
        except Exception:
            return []
        if isinstance(results, list):
            if not results:
                return []
            results = results[0]
        predictions = getattr(results, "predictions", []) or []

        seen: dict = {}
        for p in predictions:
            cls = getattr(p, "class_name", None) or getattr(p, "class", None)
            conf = getattr(p, "confidence", None) or getattr(p, "confidence_score", 1.0)
            if not cls or (conf is not None and conf < self.confidence):
                continue
            element = normalize_class_name(str(cls))
            if element not in seen:
                # Roboflow predictions use center-based x coordinate
                x_center = getattr(p, "x", img_width / 2.0)
                seen[element] = float(x_center)

        return list(seen.items())

    def detect_ui_elements(self, frame: np.ndarray) -> List[str]:
        """Detect UI elements in a full frame. Returns names only."""
        return [elem for elem, _ in self._run_inference(frame)]

    def detect_in_region(self, frame: np.ndarray, region: Tuple[int, int, int, int]) -> List[str]:
        """Detect UI elements in a region. Returns names only."""
        return [elem for elem, _ in self.detect_in_region_positioned(frame, region)]

    def detect_in_region_positioned(
        self,
        frame: np.ndarray,
        region: Tuple[int, int, int, int],
    ) -> List[Tuple[str, float]]:
        """
        Detect UI elements in a region and return (element, abs_x_center_px)
        in full-frame coordinates — same interface as UIDetector.
        """
        rx, ry, rw, rh = region
        roi = frame[ry:ry + rh, rx:rx + rw]
        roi_detections = self._run_inference(roi)
        return [(element, rx + x_px) for element, x_px in roi_detections]
