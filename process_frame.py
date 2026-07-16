"""
Pipeline on the first frame of a video:
  Step 1: Resize so the smaller dimension is 512 (preserve aspect ratio).
  Step 2: Detect hand landmarks with MediaPipe and crop the palm region.
  Step 3: Apply enhancements to palm crop: sharpening, canny edge, emboss.

Usage:
  python process_frame.py <video_path>

Outputs (saved next to the input video):
  step0_original.png       - raw first frame
  step1_resized.png        - resized frame (min side = 512)
  step1_landmarks.png      - resized frame with hand landmarks and palm polygon drawn
  step2_palm_crop.png      - palm region cropped (masked polygon)
  step3_sharpened.png      - sharpened palm crop
  step3_emboss.png         - emboss filter on palm crop
  step3_gamma.png          - gamma corrected palm crop
"""

import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

TARGET_MIN_SIDE = 512
MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"


def read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read first frame from video.")
    return frame


def resize_min_side(image: np.ndarray, target: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h <= w:
        new_h = target
        new_w = int(round(w * target / h))
    else:
        new_w = target
        new_h = int(round(h * target / w))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


def midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def detect_hand_landmarks(image_bgr: np.ndarray):
    """Return pixel coords of all 21 hand landmarks or None."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with HandLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    h, w = image_bgr.shape[:2]
    landmarks = result.hand_landmarks[0]
    return [(lm.x * w, lm.y * h) for lm in landmarks]


def get_palm_polygon(pts):
    """
    Build palm polygon from 21 hand landmarks.

    Vertices (in order):
      1. Midpoint of Thumb CMC (1) & Thumb MCP (2)
      2. Index MCP (5)
      3. Middle MCP (9)
      4. Ring MCP (13)
      5. Pinky MCP (17)
      6. Wrist (0)
    """
    wrist = pts[0]

    thumb_mid = midpoint(pts[1], pts[2])
    index_mcp = pts[5]
    middle_mcp = pts[9]
    ring_mcp = pts[13]
    pinky_mcp = pts[17]

    polygon = [
        thumb_mid,
        index_mcp,
        middle_mcp,
        ring_mcp,
        pinky_mcp,
        wrist,
    ]
    return np.array(polygon, dtype=np.float32)


def crop_palm(image_bgr: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Crop only the palm polygon region (masked, with alpha transparency outside)."""
    h, w = image_bgr.shape[:2]
    poly_int = np.round(polygon).astype(np.int32)

    # Create mask from polygon
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_int], 255)

    # Convert to BGRA and apply mask as alpha
    bgra = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask

    # Crop to bounding rect of polygon
    x1 = max(0, poly_int[:, 0].min())
    y1 = max(0, poly_int[:, 1].min())
    x2 = min(w, poly_int[:, 0].max())
    y2 = min(h, poly_int[:, 1].max())

    return bgra[y1:y2, x1:x2].copy()


def sharpen(image: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
    """Unsharp mask sharpening. Works on BGR or BGRA images."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return sharpened



def emboss(image: np.ndarray) -> np.ndarray:
    """Emboss filter blended with original image. Handles BGRA masked images."""
    kernel = np.array([[-2, -1, 0],
                       [-1,  1, 1],
                       [ 0,  1, 2]])

    if image.shape[2] == 4:
        alpha = image[:, :, 3]
        bgr = image[:, :, :3].copy()
        bgr[alpha == 0] = 128
    else:
        alpha = None
        bgr = image.copy()

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    embossed = cv2.filter2D(gray, -1, kernel) + 128
    embossed = np.clip(embossed, 0, 255).astype(np.uint8)

    if alpha is not None:
        result = cv2.cvtColor(embossed, cv2.COLOR_GRAY2BGRA)
        result[:, :, 3] = alpha
        return result
    return embossed


def gamma_correction(image: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Apply gamma correction. gamma < 1 brightens, gamma > 1 darkens."""
    if image.shape[2] == 4:
        alpha = image[:, :, 3]
        bgr = image[:, :, :3]
    else:
        alpha = None
        bgr = image

    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    corrected = cv2.LUT(bgr, lut)

    if alpha is not None:
        result = cv2.cvtColor(corrected, cv2.COLOR_BGR2BGRA)
        result[:, :, 3] = alpha
        return result
    return corrected


def draw_debug(image_bgr: np.ndarray, pts, polygon: np.ndarray) -> np.ndarray:
    """Draw hand landmarks, connections, and palm polygon on image."""
    debug = image_bgr.copy()

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    int_pts = [(int(round(x)), int(round(y))) for x, y in pts]
    for i, j in HAND_CONNECTIONS:
        cv2.line(debug, int_pts[i], int_pts[j], (0, 255, 0), 1, cv2.LINE_AA)
    for pt in int_pts:
        cv2.circle(debug, pt, 3, (0, 0, 255), -1, cv2.LINE_AA)

    # Draw palm polygon
    poly_draw = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(debug, [poly_draw], isClosed=True, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    # Label polygon vertices
    for i, (px, py) in enumerate(polygon):
        cv2.circle(debug, (int(round(px)), int(round(py))), 5, (255, 255, 0), -1, cv2.LINE_AA)

    return debug


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {Path(__file__).name} <video_path>")
        sys.exit(1)

    video_path = Path(sys.argv[1])
    if not video_path.is_file():
        print(f"Error: file not found: {video_path}")
        sys.exit(1)

    if not MODEL_PATH.is_file():
        print(f"Error: hand_landmarker.task model not found at {MODEL_PATH}")
        print("Download from: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        sys.exit(1)

    out_dir = video_path.parent

    # --- Read first frame ---
    print(f"Reading first frame from: {video_path}")
    original = read_first_frame(video_path)
    print(f"Original size (WxH): {original.shape[1]}x{original.shape[0]}")

    step0 = out_dir / "step0_original.png"
    cv2.imwrite(str(step0), original)
    print(f"Saved: {step0}")

    # --- Step 1: Resize (nearest neighbour, min side = 512) ---
    resized = resize_min_side(original, TARGET_MIN_SIDE)
    print(f"Resized size  (WxH): {resized.shape[1]}x{resized.shape[0]}")
    step1 = out_dir / "step1_resized.png"
    cv2.imwrite(str(step1), resized)
    print(f"Saved: {step1}")

    # --- Step 2: Detect hand & crop palm polygon ---
    landmark_pts = detect_hand_landmarks(resized)
    if landmark_pts is None:
        print("No hand detected on the resized first frame.")
        return

    palm_polygon = get_palm_polygon(landmark_pts)
    print(f"Palm polygon vertices:\n{palm_polygon}")

    debug_img = draw_debug(resized, landmark_pts, palm_polygon)
    step1_dbg = out_dir / "step1_landmarks.png"
    cv2.imwrite(str(step1_dbg), debug_img)
    print(f"Saved: {step1_dbg}")

    palm_crop = crop_palm(resized, palm_polygon)
    print(f"Palm crop size (WxH): {palm_crop.shape[1]}x{palm_crop.shape[0]}")
    step2 = out_dir / "step2_palm_crop.png"
    cv2.imwrite(str(step2), palm_crop)
    print(f"Saved: {step2}")

    # Resize palm crop to 128x128
    palm_crop = cv2.resize(palm_crop, (128, 128), interpolation=cv2.INTER_CUBIC)
    step2_128 = out_dir / "step2_palm_crop_128.png"
    cv2.imwrite(str(step2_128), palm_crop)
    print(f"Saved: {step2_128}")

    # --- Step 3: Enhancement algorithms applied to palm crop ---
    sharpened = sharpen(palm_crop)
    step3_sharp = out_dir / "step3_sharpened.png"
    cv2.imwrite(str(step3_sharp), sharpened)
    print(f"Saved: {step3_sharp}")


    embossed = emboss(palm_crop)
    step3_emboss = out_dir / "step3_emboss.png"
    cv2.imwrite(str(step3_emboss), embossed)
    print(f"Saved: {step3_emboss}")

    gamma_img = gamma_correction(palm_crop)
    step3_gamma = out_dir / "step3_gamma.png"
    cv2.imwrite(str(step3_gamma), gamma_img)
    print(f"Saved: {step3_gamma}")


if __name__ == "__main__":
    main()
