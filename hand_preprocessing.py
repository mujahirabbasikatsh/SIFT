"""
Shared palm preprocessing for batch extraction and real-time inference.

Pipeline per frame:
  native frame -> resize (min side 512, keep aspect ratio)  [step1]
  -> MediaPipe
  -> canny edge (CLAHE + blur, tuned for palm creases)
  -> palm polygon crop
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

CROP_NAMES = ("palm",)
FRAME_MIN_SIDE = 512

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


@dataclass
class PreprocessConfig:
    frame_min_side: int = FRAME_MIN_SIDE


@dataclass
class HandCrops:
    """Palm crop (BGR) after native->min512, MediaPipe, canny, then polygon crop."""

    palm: np.ndarray | None = None

    def save(self, output_dir: Path) -> bool:
        if self.palm is None:
            return False
        output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_dir / "palm.png"), self.palm)
        return True


def ensure_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand landmarker model -> {model_path}")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def resize_frame(image: np.ndarray, min_side: int) -> np.ndarray:
    """Resize so the shorter side equals min_side; aspect ratio is preserved."""
    h, w = image.shape[:2]
    if h <= w:
        new_h = min_side
        new_w = int(round(w * min_side / h))
    else:
        new_w = min_side
        new_h = int(round(h * min_side / w))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    pts = np.zeros((21, 2), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        pts[i, 0] = lm.x * width
        pts[i, 1] = lm.y * height
    return pts


def get_palm_polygon(pts: np.ndarray) -> np.ndarray:
    """Palm polygon (same as process_frame.py)."""
    thumb_mid = (pts[1] + pts[2]) / 2.0
    return np.array(
        [thumb_mid, pts[5], pts[9], pts[13], pts[17], pts[0]],
        dtype=np.float32,
    )


def crop_palm_polygon(image_bgr: np.ndarray, polygon: np.ndarray) -> np.ndarray | None:
    h, w = image_bgr.shape[:2]
    poly_int = np.round(polygon).astype(np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_int], 255)

    bgr = image_bgr.copy()
    bgr[mask == 0] = 0

    x1 = max(0, int(poly_int[:, 0].min()))
    y1 = max(0, int(poly_int[:, 1].min()))
    x2 = min(w, int(poly_int[:, 0].max()))
    y2 = min(h, int(poly_int[:, 1].max()))

    if x2 <= x1 or y2 <= y1:
        return None

    return bgr[y1:y2, x1:x2].copy()


def filter_small_edges(edges_gray: np.ndarray, min_area: int = 15) -> np.ndarray:
    """Drop short edge fragments; keep longer palm crease segments."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(edges_gray, 8)
    clean = np.zeros_like(edges_gray)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return clean


def apply_canny(
    image_bgr: np.ndarray,
    *,
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Canny edges tuned for major palm creases.

    CLAHE lifts local crease contrast; a mild blur suppresses pore-scale
    texture. Higher Canny thresholds keep only the deeper palm lines.
    Returns BGR (and optional CLAHE / blur / canny intermediates).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 150)
    canny_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    if not return_intermediates:
        return canny_bgr
    clahe_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    blur_bgr = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
    return clahe_bgr, blur_bgr, canny_bgr


def finalize_palm_edges(crop_bgr: np.ndarray) -> np.ndarray:
    """Remove tiny edge specks from the palm crop."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    filtered = filter_small_edges(gray)
    return cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)


def apply_filters(image_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Canny edge only."""
    result = apply_canny(image_bgr)
    assert isinstance(result, np.ndarray)
    return result


def draw_landmarks_and_palm(
    image_bgr: np.ndarray,
    pts: np.ndarray,
) -> np.ndarray:
    """Draw all 21 landmarks and the palm polygon on a copy of the image."""
    canvas = image_bgr.copy()
    polygon = get_palm_polygon(pts)
    poly_int = np.round(polygon).astype(np.int32)
    cv2.polylines(canvas, [poly_int], isClosed=True, color=(0, 255, 0), thickness=2)
    for i, (x, y) in enumerate(np.round(pts).astype(np.int32)):
        color = (0, 0, 255) if i in (0, 5, 9, 13, 17) else (255, 128, 0)
        cv2.circle(canvas, (int(x), int(y)), 3, color, -1, lineType=cv2.LINE_AA)
    return canvas


def extract_palm_crop_with_steps(
    resized: np.ndarray,
    all_pts: np.ndarray,
    config: PreprocessConfig,
) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    """
    Save one image per pipeline stage for --steps debugging.

    step1_resized              min-side 512
    step2_landmarks            MediaPipe hand + palm polygon
    step3_clahe                CLAHE contrast boost
    step4_blur                 Gaussian blur (5x5)
    step5_canny                Canny(60, 150) on full frame
    step6_palm_crop            palm polygon crop (before fragment filter)
    step7_palm_crop_filtered   final crop (small edge fragments removed)
    """
    steps: dict[str, np.ndarray] = {
        "step1_resized": resized.copy(),
        "step2_landmarks": draw_landmarks_and_palm(resized, all_pts),
    }

    clahe_bgr, blur_bgr, canny_bgr = apply_canny(
        resized, return_intermediates=True,
    )
    steps["step3_clahe"] = clahe_bgr
    steps["step4_blur"] = blur_bgr
    steps["step5_canny"] = canny_bgr

    polygon = get_palm_polygon(all_pts)
    crop = crop_palm_polygon(canny_bgr, polygon)
    if crop is None:
        return None, steps

    steps["step6_palm_crop"] = crop.copy()
    filtered = finalize_palm_edges(crop)
    steps["step7_palm_crop_filtered"] = filtered.copy()
    return filtered, steps


def save_pipeline_steps(steps_dir: Path, steps: dict[str, np.ndarray]) -> None:
    steps_dir.mkdir(parents=True, exist_ok=True)
    for old in steps_dir.glob("*.png"):
        old.unlink()
    for name, image in steps.items():
        cv2.imwrite(str(steps_dir / f"{name}.png"), image)


def extract_palm_crop(
    resized: np.ndarray,
    all_pts: np.ndarray,
    config: PreprocessConfig,
) -> np.ndarray | None:
    """Canny on resized frame, then palm polygon crop."""
    result = apply_canny(resized)
    assert isinstance(result, np.ndarray)
    filtered = result
    polygon = get_palm_polygon(all_pts)
    crop = crop_palm_polygon(filtered, polygon)
    if crop is None:
        return None
    return finalize_palm_edges(crop)


def preprocess_hand_crops(
    resized: np.ndarray,
    hand_landmarks,
    config: PreprocessConfig | None = None,
) -> HandCrops:
    """Landmarks on resized frame -> canny -> palm crop."""
    cfg = config or PreprocessConfig()
    height, width = resized.shape[:2]
    pts = landmarks_to_pixels(hand_landmarks, width, height)
    palm = extract_palm_crop(resized, pts, cfg)
    return HandCrops(palm=palm)


@dataclass
class HandPreprocessor:
    """Detect hand and return palm crop per frame."""

    landmarker: HandLandmarker
    config: PreprocessConfig = field(default_factory=PreprocessConfig)
    mode: Literal["image", "video", "live_stream"] = "video"
    _frame_index: int = 0
    _timestamp_ms: int = 0

    @classmethod
    def create(
        cls,
        model_path: Path | None = None,
        mode: Literal["image", "video", "live_stream"] = "video",
        config: PreprocessConfig | None = None,
    ) -> HandPreprocessor:
        path = ensure_model(model_path or DEFAULT_MODEL_PATH)
        running_mode = {
            "image": RunningMode.IMAGE,
            "video": RunningMode.VIDEO,
            "live_stream": RunningMode.LIVE_STREAM,
        }[mode]
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=running_mode,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return cls(
            landmarker=HandLandmarker.create_from_options(options),
            config=config or PreprocessConfig(),
            mode=mode,
        )

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self) -> HandPreprocessor:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _detect(self, frame_bgr: np.ndarray, fps: float = 30.0) -> list | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.mode == "image":
            result = self.landmarker.detect(mp_image)
        elif self.mode == "video":
            timestamp_ms = int(self._frame_index * 1000 / fps)
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            self._frame_index += 1
        else:
            self._timestamp_ms += int(1000 / fps)
            result = self.landmarker.detect_async(mp_image, self._timestamp_ms)
            return None

        if not result.hand_landmarks:
            return None
        return result.hand_landmarks

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        fps: float = 30.0,
        return_steps: bool = False,
    ) -> HandCrops | tuple[HandCrops | None, dict[str, np.ndarray]] | None:
        """Native -> min-side 512 (keep aspect), MediaPipe, canny, then palm crop."""
        resized = resize_frame(frame_bgr, self.config.frame_min_side)
        landmarks_list = self._detect(resized, fps=fps)
        if not landmarks_list:
            return (None, {}) if return_steps else None

        height, width = resized.shape[:2]
        pts = landmarks_to_pixels(landmarks_list[0], width, height)
        if return_steps:
            palm, steps = extract_palm_crop_with_steps(
                resized, pts, self.config,
            )
            return HandCrops(palm=palm), steps
        return preprocess_hand_crops(resized, landmarks_list[0], self.config)

    def process_landmarks(
        self,
        frame_bgr: np.ndarray,
        hand_landmarks,
    ) -> HandCrops:
        resized = resize_frame(frame_bgr, self.config.frame_min_side)
        return preprocess_hand_crops(resized, hand_landmarks, self.config)
