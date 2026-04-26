"""
UI Element Detector for 2XKO videos.
Detects UI elements like "COUNTER", "ASSIST", "TAG", "SUPER", etc. and returns
their horizontal screen position so the caller can assign player ownership.
"""

# Fix Pillow 10+ compatibility with EasyOCR (ANTIALIAS was removed)
import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS

import cv2
import easyocr
import numpy as np
from typing import Dict, List, Optional, Tuple
import re


class UIDetector:
    """Detects UI elements in 2XKO video frames."""

    # 2XKO specific UI elements
    UI_ELEMENTS: List[Tuple[str, List[str]]] = [
        ("COUNTER HIT",      ["COUNTER HIT"]),
        ("COUNTER",          ["COUNTER"]),
        ("PUNISH",           ["PUNISH"]),
        ("TAG CANCEL",       ["TAG CANCEL"]),
        ("TAG LAUNCHER",     ["TAG LAUNCHER"]),
        ("TAG",              ["TAG"]),
        ("ASSIST",           ["ASSIST"]),
        ("FUSION SUPER",     ["FUSION SUPER"]),
        ("SUPER",            ["SUPER"]),
        ("AWAKENING",        ["AWAKENING"]),
        ("PERFECT",          ["PERFECT"]),
        ("K.O.",             ["K.O.", "KO"]),
        ("DOUBLE K.O.",      ["DOUBLE K.O.", "DOUBLE KO"]),
        ("TIME OUT",         ["TIME OUT"]),
        ("BREAK BONUS",      ["BREAK BONUS"]),
        ("HANDSHAKE TAG",    ["HANDSHAKE TAG"]),
        ("HARD KNOCKDOWN",   ["HARD KNOCKDOWN"]),
        ("INTERRUPT",        ["INTERRUPT"]),
        ("LIMIT STRIKE",     ["LIMIT STRIKE"]),
        ("PARRY",            ["PARRY"]),
        ("RETREATING GUARD", ["RETREATING GUARD"]),
        ("PUSH ASSIST",      ["PUSH ASSIST"]),
    ]

    def __init__(self, confidence_threshold: float = 0.5, use_gpu: bool = True):
        """
        Initialize the UI detector.

        Args:
            confidence_threshold: Minimum confidence for text detection (0-1)
            use_gpu: If True, use GPU for OCR when available (requires PyTorch with CUDA)
        """
        gpu = False
        if use_gpu:
            try:
                import torch
                gpu = torch.cuda.is_available()
                if gpu:
                    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
                else:
                    print("GPU requested but CUDA not available, using CPU.")
            except ImportError:
                print("PyTorch not found; using CPU. Install torch with CUDA for GPU support.")
        else:
            print("Using CPU (--cpu flag).")

        print("Initializing EasyOCR reader... This may take a moment on first run.")
        self.reader = easyocr.Reader(['en'], gpu=gpu)
        self.confidence_threshold = confidence_threshold

        self.patterns: List[Tuple[str, List[Tuple[str, re.Pattern]]]] = [
            (
                canonical,
                [
                    (alias, re.compile(r'\b' + re.escape(alias) + r'\b', re.IGNORECASE))
                    for alias in aliases
                ],
            )
            for canonical, aliases in self.UI_ELEMENTS
        ]

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Convert to grayscale + adaptive threshold to sharpen UI text for OCR."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    _OCR_MAX_WIDTH = 960
    _ELEMENT_HUE_RANGES: Dict[str, Tuple[int, int]] = {}
    _DARK_BG_ELEMENTS: set = set()

    def _sample_hue(self, frame: np.ndarray, bbox) -> Optional[float]:
        x1 = max(0, int(min(p[0] for p in bbox)))
        y1 = max(0, int(min(p[1] for p in bbox)))
        x2 = min(frame.shape[1], int(max(p[0] for p in bbox)))
        y2 = min(frame.shape[0], int(max(p[1] for p in bbox)))
        if x2 <= x1 or y2 <= y1:
            return None
        region = frame[y1:y2, x1:x2]
        if region.size == 0:
            return None
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 60)
        if int(mask.sum()) < 10:
            return None
        return float(np.median(hsv[:, :, 0][mask]))

    def _ocr_results(self, frame: np.ndarray) -> List[Tuple]:
        h, w = frame.shape[:2]
        if w > self._OCR_MAX_WIDTH:
            scale = self._OCR_MAX_WIDTH / w
            small = cv2.resize(frame, (self._OCR_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            small = frame

        def _to_kept(results):
            out = []
            for bbox, text, conf in results:
                if conf >= self.confidence_threshold and text.strip():
                    if scale < 1.0:
                        bbox = [[x / scale, y / scale] for x, y in bbox]
                    out.append((bbox, text.strip().upper(), conf))
            return out

        processed = self.preprocess_frame(small)
        kept = _to_kept(self.reader.readtext(processed))
        if len(kept) == 0:
            kept = _to_kept(self.reader.readtext(small))
        return kept

    def _ocr_results_raw(self, frame: np.ndarray) -> List[Tuple]:
        h, w = frame.shape[:2]
        if w > self._OCR_MAX_WIDTH:
            scale = self._OCR_MAX_WIDTH / w
            small = cv2.resize(frame, (self._OCR_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            small = frame

        results = self.reader.readtext(small)
        out = []
        for bbox, text, conf in results:
            if conf >= self.confidence_threshold and text.strip():
                if scale < 1.0:
                    bbox = [[x / scale, y / scale] for x, y in bbox]
                out.append((bbox, text.strip().upper(), conf))
        return out

    def detect_ui_elements(self, frame: np.ndarray) -> List[str]:
        return [elem for elem, _ in self.detect_ui_elements_positioned(frame)]

    @staticmethod
    def _normalize(text: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9 .]", " ", text.upper())
        return re.sub(r" {2,}", " ", cleaned).strip()

    def _detect_in_tokens(self, frame: np.ndarray, token_positions: List[Tuple[str, float, list]], frame_width: int) -> List[Tuple[str, float]]:
        if not token_positions:
            return []

        combined_text = " ".join(t for t, _, _ in token_positions)
        consumed_words: set = set()
        detected: List[Tuple[str, float]] = []

        for canonical, alias_pairs in self.patterns:
            matched_alias: Optional[str] = None
            matched_pattern: Optional[re.Pattern] = None
            for alias, alias_pat in alias_pairs:
                alias_words = alias.split()
                if all(w in consumed_words for w in alias_words):
                    continue
                if alias_pat.search(combined_text):
                    matched_alias = alias
                    matched_pattern = alias_pat
                    break

            if matched_alias is None:
                continue

            alias_words = matched_alias.split()
            full_phrase_matches = [
                (x_px, bbox)
                for token_text, x_px, bbox in token_positions
                if matched_pattern.search(token_text)
            ]

            if full_phrase_matches:
                avg_x = sum(x for x, _ in full_phrase_matches) / len(full_phrase_matches)
                rep_bbox = full_phrase_matches[0][1]
            else:
                first_word_pat = re.compile(r'\b' + re.escape(alias_words[0]) + r'\b', re.IGNORECASE)
                first_word_matches = [
                    (x_px, bbox)
                    for token_text, x_px, bbox in token_positions
                    if first_word_pat.search(token_text)
                ]
                if first_word_matches:
                    avg_x = sum(x for x, _ in first_word_matches) / len(first_word_matches)
                    rep_bbox = first_word_matches[0][1]
                else:
                    avg_x = frame_width / 2.0
                    rep_bbox = None

            if rep_bbox is not None and canonical in self._ELEMENT_HUE_RANGES:
                hue = self._sample_hue(frame, rep_bbox)
                if hue is not None:
                    lo, hi = self._ELEMENT_HUE_RANGES[canonical]
                    if not (lo <= hue <= hi):
                        continue

            consumed_words.update(alias_words)
            detected.append((canonical, avg_x))

        return detected

    def detect_ui_elements_positioned(self, frame: np.ndarray) -> List[Tuple[str, float]]:
        frame_width = frame.shape[1]
        frame_mid = frame_width / 2.0
        ocr_results = self._ocr_results(frame)

        token_positions: List[Tuple[str, float, list]] = []
        for (bbox, text, _conf) in ocr_results:
            x_center = (bbox[0][0] + bbox[2][0]) / 2.0
            clean = self._normalize(text)
            if clean:
                token_positions.append((clean, x_center, bbox))

        left_tokens = [(t, x, b) for t, x, b in token_positions if x < frame_mid]
        right_tokens = [(t, x, b) for t, x, b in token_positions if x >= frame_mid]

        detected: List[Tuple[str, float]] = (
            self._detect_in_tokens(frame, left_tokens, frame_width) +
            self._detect_in_tokens(frame, right_tokens, frame_width)
        )

        already_detected = {elem for elem, _ in detected}
        missing_dark = self._DARK_BG_ELEMENTS - already_detected
        if missing_dark:
            raw_ocr = self._ocr_results_raw(frame)
            raw_tokens: List[Tuple[str, float, list]] = []
            for (bbox, text, _conf) in raw_ocr:
                x_center = (bbox[0][0] + bbox[2][0]) / 2.0
                clean = self._normalize(text)
                if clean:
                    raw_tokens.append((clean, x_center, bbox))

            raw_left = [(t, x, b) for t, x, b in raw_tokens if x < frame_mid]
            raw_right = [(t, x, b) for t, x, b in raw_tokens if x >= frame_mid]

            for canonical, alias_pairs in self.patterns:
                if canonical not in missing_dark:
                    continue
                for side_tokens in (raw_left, raw_right):
                    if not side_tokens:
                        continue
                    side_combined = " ".join(t for t, _, _ in side_tokens)
                    for alias, alias_pat in alias_pairs:
                        if not alias_pat.search(side_combined):
                            continue
                        raw_matches = [
                            (x_px, bbox)
                            for token_text, x_px, bbox in side_tokens
                            if alias_pat.search(token_text)
                        ]
                        if not raw_matches:
                            continue
                        avg_x = sum(x for x, _ in raw_matches) / len(raw_matches)
                        detected.append((canonical, avg_x))
                        break

        return detected

    def detect_in_region(self, frame: np.ndarray, region: Tuple[int, int, int, int]) -> List[str]:
        return [elem for elem, _ in self.detect_in_region_positioned(frame, region)]

    def detect_in_region_positioned(self, frame: np.ndarray, region: Tuple[int, int, int, int]) -> List[Tuple[str, float]]:
        rx, ry, rw, rh = region
        roi = frame[ry:ry + rh, rx:rx + rw]
        roi_detections = self.detect_ui_elements_positioned(roi)
        return [(element, rx + x_px) for element, x_px in roi_detections]
