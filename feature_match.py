"""
SIFT-match palm crops against stored reference images.

Uses hand_preprocessing (native->min-side 256 keep aspect, MediaPipe, emboss, then palm crop).
Videos are read from test_videos/ by default. Displays scores in real time.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from hand_preprocessing import (
    CROP_NAMES,
    FRAME_MIN_SIDE,
    DEFAULT_MODEL_PATH,
    HandCrops,
    HandPreprocessor,
    ensure_model,
)

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}
DEFAULT_VIDEOS_DIR = Path("test_videos")
DEFAULT_SAMPLE_DIR = Path("sample")
WINDOW_NAME = "SIFT Matching"
PRIORITY_REFERENCE_FRAMES = ("frame_40", "frame_41", "frame_42")
MIN_REFERENCE_FRAME = 40
MIN_QUERY_FRAME = 40
DEFAULT_SIFT_NFEATURES = 0
DEFAULT_SIFT_CONTRAST_THRESHOLD = 0.04
DEFAULT_SIFT_EDGE_THRESHOLD = 10.0
DEFAULT_SIFT_N_OCTAVE_LAYERS = 3
DEFAULT_SIFT_SIGMA = 1.6


@dataclass
class SIFTMatcher:
    """Reusable SIFT descriptor matcher for crop pairs."""

    ratio_threshold: float = 0.75
    nfeatures: int = DEFAULT_SIFT_NFEATURES
    contrast_threshold: float = DEFAULT_SIFT_CONTRAST_THRESHOLD
    edge_threshold: float = DEFAULT_SIFT_EDGE_THRESHOLD
    n_octave_layers: int = DEFAULT_SIFT_N_OCTAVE_LAYERS
    sigma: float = DEFAULT_SIFT_SIGMA
    _sift: cv2.SIFT | None = field(default=None, init=False, repr=False)
    _bf: cv2.BFMatcher = field(default_factory=lambda: cv2.BFMatcher(cv2.NORM_L2))

    def __post_init__(self) -> None:
        self._sift = cv2.SIFT_create(
            nfeatures=self.nfeatures,
            nOctaveLayers=self.n_octave_layers,
            contrastThreshold=self.contrast_threshold,
            edgeThreshold=self.edge_threshold,
            sigma=self.sigma,
        )

    def score(self, image_a: np.ndarray, image_b: np.ndarray) -> float:
        """
        Compare two BGR crops with SIFT keypoints + Lowe ratio test.
        Returns similarity in [0, 1] (higher = more similar).
        """
        gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

        kp_a, des_a = self._sift.detectAndCompute(gray_a, None)
        kp_b, des_b = self._sift.detectAndCompute(gray_b, None)
        return self.score_descriptors(kp_a, des_a, kp_b, des_b)

    def compute_descriptors(
        self, image_bgr: np.ndarray,
    ) -> tuple[list, np.ndarray | None]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return self._sift.detectAndCompute(gray, None)

    def score_descriptors(
        self,
        kp_a,
        des_a: np.ndarray | None,
        kp_b,
        des_b: np.ndarray | None,
    ) -> float:
        if (
            des_a is None
            or des_b is None
            or len(kp_a) < 2
            or len(kp_b) < 2
        ):
            return 0.0

        pairs = self._bf.knnMatch(des_a, des_b, k=2)
        good = []
        for pair in pairs:
            if len(pair) < 2:
                continue
            match_a, match_b = pair
            if match_a.distance < self.ratio_threshold * match_b.distance:
                good.append(match_a)
        if not good:
            return 0.0

        normalizer = max(min(len(kp_a), len(kp_b)), 1)
        return min(1.0, len(good) / normalizer)


@dataclass
class ReferenceFrame:
    name: str
    crops: dict[str, np.ndarray]


@dataclass
class FrameMatchResult:
    frame_index: int
    scores: dict[str, float] = field(default_factory=dict)
    per_crop_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    best_reference: str | None = None
    best_score: float = 0.0


@dataclass
class IdentityRunSummary:
    identity: str
    avg_best_score: float
    frame_count: int
    verdict: str
    frame_indices: list[int]
    frame_scores: list[float]


def list_frame_folders(identity_dir: Path) -> list[Path]:
    def frame_number(path: Path) -> int:
        try:
            return int(path.name.split("_", 1)[1])
        except (IndexError, ValueError):
            return -1

    folders = sorted(
        p for p in identity_dir.iterdir()
        if p.is_dir()
        and p.name.startswith("frame_")
        and frame_number(p) >= MIN_REFERENCE_FRAME
    )
    if not folders:
        raise FileNotFoundError(
            f"No frame_* subfolders >= frame_{MIN_REFERENCE_FRAME} found in {identity_dir}"
        )
    return folders


def load_reference_crops(frame_dir: Path) -> dict[str, np.ndarray]:
    crops: dict[str, np.ndarray] = {}
    for name in CROP_NAMES:
        path = frame_dir / f"{name}.png"
        if not path.exists():
            continue
        image = cv2.imread(str(path))
        if image is not None:
            crops[name] = image
    if not crops:
        raise FileNotFoundError(f"No crop images found in {frame_dir}")
    return crops


def sample_reference_frames(
    identity_dir: Path,
    num_frames: int,
    seed: int | None = None,
) -> list[ReferenceFrame]:
    folders = list_frame_folders(identity_dir)
    folder_map = {folder.name: folder for folder in folders}
    priority = [folder_map[name] for name in PRIORITY_REFERENCE_FRAMES if name in folder_map]
    if len(priority) >= num_frames:
        picked = priority[:num_frames]
        return [ReferenceFrame(name=folder.name, crops=load_reference_crops(folder)) for folder in picked]

    rng = random.Random(seed)
    picked = rng.sample(folders, k=min(num_frames, len(folders)))
    return [
        ReferenceFrame(name=folder.name, crops=load_reference_crops(folder))
        for folder in picked
    ]


def match_crops(
    query: HandCrops,
    reference: dict[str, np.ndarray],
    matcher: SIFTMatcher,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    if query.palm is not None and "palm" in reference:
        scores["palm"] = matcher.score(query.palm, reference["palm"])
    return scores


def aggregate_score(per_crop_scores: dict[str, float]) -> float:
    if not per_crop_scores:
        return 0.0
    return float(np.mean(list(per_crop_scores.values())))


def match_frame_to_references(
    query: HandCrops,
    references: list[ReferenceFrame],
    matcher: SIFTMatcher,
) -> FrameMatchResult:
    result = FrameMatchResult(frame_index=-1)
    for ref in references:
        crop_scores = match_crops(query, ref.crops, matcher)
        result.per_crop_scores[ref.name] = crop_scores
        result.scores[ref.name] = aggregate_score(crop_scores)
        if result.scores[ref.name] > result.best_score:
            result.best_score = result.scores[ref.name]
            result.best_reference = ref.name
    return result


def resize_for_display(image: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    return cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def resize_to_width(image: np.ndarray, target_width: int) -> np.ndarray:
    """Resize image to an exact display width (up or down)."""
    h, w = image.shape[:2]
    if w == target_width:
        return image
    scale = target_width / w
    return cv2.resize(image, (target_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def make_crop_panel(crops: HandCrops, size: int = FRAME_MIN_SIDE) -> np.ndarray:
    """Show palm crop in the display panel."""
    if crops.palm is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    return cv2.resize(crops.palm, (size, size), interpolation=cv2.INTER_AREA)


def build_display(
    frame: np.ndarray,
    crops: HandCrops | None,
    result: FrameMatchResult | None,
    identity: str,
    references: list[ReferenceFrame],
    match_threshold: float,
    frame_idx: int,
) -> np.ndarray:
    display = resize_for_display(frame, max_width=720)
    h, w = display.shape[:2]

    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (w, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

    ref_names = ", ".join(ref.name for ref in references)
    lines = [
        f"Identity: {identity}",
        f"Frame: {frame_idx + 1}   References: {ref_names}",
    ]

    if result is None or crops is None:
        lines.append("Hand: NOT DETECTED")
        color = (0, 165, 255)
    else:
        verdict = "MATCH" if result.best_score >= match_threshold else "NO MATCH"
        verdict_color = (0, 200, 0) if verdict == "MATCH" else (0, 0, 255)
        lines.append(f"Best ref: {result.best_reference}   Score: {result.best_score:.3f}")
        lines.append(f"Verdict: {verdict}   (threshold {match_threshold:.2f})")
        for i, line in enumerate(lines):
            cv2.putText(
                display, line, (12, 28 + i * 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA,
            )
        cv2.putText(
            display, lines[-1].split("   ")[0], (12, 28 + 3 * 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, verdict_color, 2, cv2.LINE_AA,
        )

        if result.best_reference and result.best_reference in result.per_crop_scores:
            crop_scores = result.per_crop_scores[result.best_reference]
            score_text = "  ".join(f"{n}:{crop_scores[n]:.2f}" for n in CROP_NAMES if n in crop_scores)
            cv2.putText(
                display, score_text, (12, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
            )

        panel = resize_to_width(make_crop_panel(crops), w)
        display = np.vstack([display, panel])
        return display

    for i, line in enumerate(lines):
        cv2.putText(
            display, line, (12, 28 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA,
        )
    return display


def resolve_video_path(video_arg: Path, videos_dir: Path) -> Path:
    if video_arg.exists():
        return video_arg.resolve()
    candidate = videos_dir / video_arg.name
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Video not found: {video_arg}\n"
        f"Looked in {videos_dir} for {video_arg.name}"
    )


def resolve_identity_dir(reference_root: Path, identity: str) -> Path:
    identity_dir = reference_root / identity
    if not identity_dir.is_dir():
        raise FileNotFoundError(
            f"Reference folder not found: {identity_dir}\n"
            f"Expected 1:1 folder for identity '{identity}' under {reference_root}"
        )
    return identity_dir


def list_identity_dirs(reference_root: Path) -> list[Path]:
    if not reference_root.is_dir():
        raise FileNotFoundError(f"Reference root not found: {reference_root}")
    identity_dirs = []
    for path in sorted(p for p in reference_root.iterdir() if p.is_dir()):
        if any(child.is_dir() and child.name.startswith("frame_") for child in path.iterdir()):
            identity_dirs.append(path)
    if not identity_dirs:
        raise FileNotFoundError(f"No identity folders with frame_* found in {reference_root}")
    return identity_dirs


def save_query_sample(crops: HandCrops, sample_dir: Path, frame_no: int) -> None:
    """Save the query palm crop used for SIFT comparison."""
    if crops.palm is None:
        return
    frame_dir = sample_dir / f"frame_{frame_no}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(frame_dir / "palm.png"), crops.palm)


def run_realtime_matching(
    video_path: Path,
    identity_dir: Path,
    identity: str,
    model_path: Path,
    num_reference_frames: int = 3,
    seed: int | None = None,
    match_threshold: float = 0.25,
    sample_dir: Path | None = None,
    sift_nfeatures: int = DEFAULT_SIFT_NFEATURES,
    sift_contrast_threshold: float = DEFAULT_SIFT_CONTRAST_THRESHOLD,
    sift_edge_threshold: float = DEFAULT_SIFT_EDGE_THRESHOLD,
    sift_n_octave_layers: int = DEFAULT_SIFT_N_OCTAVE_LAYERS,
    sift_sigma: float = DEFAULT_SIFT_SIGMA,
) -> list[FrameMatchResult]:
    references = sample_reference_frames(identity_dir, num_reference_frames, seed=seed)
    matcher = SIFTMatcher(
        nfeatures=sift_nfeatures,
        contrast_threshold=sift_contrast_threshold,
        edge_threshold=sift_edge_threshold,
        n_octave_layers=sift_n_octave_layers,
        sigma=sift_sigma,
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay_ms = max(1, int(1000 / fps))
    results: list[FrameMatchResult] = []
    frame_idx = 0

    print(f"Playing: {video_path.name}")
    print(f"Identity: {identity}")
    print(f"Reference frames: {', '.join(r.name for r in references)}")
    print(
        f"SIFT settings: nfeatures={sift_nfeatures} "
        f"nOctaveLayers={sift_n_octave_layers} "
        f"contrastThreshold={sift_contrast_threshold} "
        f"edgeThreshold={sift_edge_threshold} "
        f"sigma={sift_sigma}"
    )
    if sample_dir is not None:
        print(f"Saving query samples -> {sample_dir}")
    print("Press 'q' or ESC to stop.\n")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    with HandPreprocessor.create(model_path, mode="video") as preprocessor:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            crops = preprocessor.process_frame(frame, fps=fps)
            result: FrameMatchResult | None = None
            current_frame_no = frame_idx + 1
            if crops is not None and current_frame_no >= MIN_QUERY_FRAME:
                if sample_dir is not None:
                    save_query_sample(crops, sample_dir, current_frame_no)
                result = match_frame_to_references(crops, references, matcher)
                result.frame_index = frame_idx
                results.append(result)
                print(
                    f"frame {current_frame_no:>3}: score={result.best_score:.3f} "
                    f"best={result.best_reference} "
                    f"{'MATCH' if result.best_score >= match_threshold else 'NO MATCH'}"
                )
            elif current_frame_no < MIN_QUERY_FRAME:
                print(f"frame {current_frame_no:>3}: skipped (before frame {MIN_QUERY_FRAME})")

            display = build_display(
                frame, crops, result, identity, references, match_threshold, frame_idx,
            )
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(delay_ms) & 0xFF
            if key in (ord("q"), 27):
                print("Stopped by user.")
                break

            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    return results


def print_summary(
    results: list[FrameMatchResult],
    match_threshold: float,
) -> tuple[float, str]:
    print("-" * 60)
    if not results:
        print("No hand detected in any processed frame.")
        return 0.0, "NO HAND"

    avg_best = float(np.mean([r.best_score for r in results]))
    verdict = "MATCH" if avg_best >= match_threshold else "NO MATCH"
    print(f"Frames matched: {len(results)}")
    print(f"Average best score: {avg_best:.3f}")
    print(f"Final verdict: {verdict}")
    return avg_best, verdict


def plot_identity_scores(
    video_name: str,
    summaries: list[IdentityRunSummary],
    threshold: float,
    output_path: Path,
) -> None:
    if not summaries:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping score graph.")
        return

    plt.figure(figsize=(11, 6))
    for summary in summaries:
        if not summary.frame_scores:
            continue
        label = f"{summary.identity} (avg {summary.avg_best_score:.3f})"
        plt.plot(summary.frame_indices, summary.frame_scores, linewidth=1.6, label=label)

    plt.axhline(y=threshold, color="#1f77b4", linestyle="--", label=f"Threshold {threshold:.2f}")
    plt.ylim(0.0, 1.0)
    plt.ylabel("Best Score Per Frame")
    plt.xlabel("Frame Index")
    plt.title(f"Per-frame SIFT Scores for {video_name}")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    print(f"Saved score plot: {output_path}")
    plt.show()


def score_processed_images(
    image_a_path: Path,
    image_b_path: Path,
    sift_nfeatures: int = DEFAULT_SIFT_NFEATURES,
    sift_contrast_threshold: float = DEFAULT_SIFT_CONTRAST_THRESHOLD,
    sift_edge_threshold: float = DEFAULT_SIFT_EDGE_THRESHOLD,
    sift_n_octave_layers: int = DEFAULT_SIFT_N_OCTAVE_LAYERS,
    sift_sigma: float = DEFAULT_SIFT_SIGMA,
) -> float:
    """Score two already-processed images with SIFT (no extra preprocessing)."""
    image_a = cv2.imread(str(image_a_path))
    image_b = cv2.imread(str(image_b_path))
    if image_a is None:
        raise FileNotFoundError(f"Could not read image A: {image_a_path}")
    if image_b is None:
        raise FileNotFoundError(f"Could not read image B: {image_b_path}")

    matcher = SIFTMatcher(
        nfeatures=sift_nfeatures,
        contrast_threshold=sift_contrast_threshold,
        edge_threshold=sift_edge_threshold,
        n_octave_layers=sift_n_octave_layers,
        sigma=sift_sigma,
    )
    score = matcher.score(image_a, image_b)
    print(f"Image A: {image_a_path}  shape={image_a.shape}")
    print(f"Image B: {image_b_path}  shape={image_b.shape}")
    print(
        f"SIFT settings: nfeatures={sift_nfeatures} "
        f"nOctaveLayers={sift_n_octave_layers} "
        f"contrastThreshold={sift_contrast_threshold} "
        f"edgeThreshold={sift_edge_threshold} "
        f"sigma={sift_sigma}"
    )
    print(f"SIFT score: {score:.6f}")
    return score


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time SIFT matching for test videos, or score two processed images.",
        epilog=(
            "Examples:\n"
            "  python feature_match.py \\\n"
            "    --video Mujahir_step1_1782111905.mov\n\n"
            "  python feature_match.py \\\n"
            "    --video Mujahir_step1_1782111905.mov \\\n"
            "    --identity Mujahir_1772227836\n\n"
            "  python feature_match.py \\\n"
            "    --image-a output/Eli_1772247537/frame_40/palm.png \\\n"
            "    --image-b sample/Eli_step1_1781296597/frame_40/palm.png"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Video file name in test_videos/ (or full path)",
    )
    parser.add_argument(
        "--image-a",
        type=Path,
        default=None,
        help="Already-processed image A (use with --image-b; skips video preprocessing)",
    )
    parser.add_argument(
        "--image-b",
        type=Path,
        default=None,
        help="Already-processed image B (use with --image-a; skips video preprocessing)",
    )
    parser.add_argument(
        "--identity",
        type=str,
        default=None,
        help="Reference folder name under --reference-root (if omitted, compare all folders)",
    )
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--reference-root", type=Path, default=Path("output"))
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("--num-reference-frames", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.25, help="SIFT match threshold")
    parser.add_argument(
        "--sift-nfeatures",
        type=int,
        default=DEFAULT_SIFT_NFEATURES,
        help="Max SIFT keypoints per image (0 = no limit)",
    )
    parser.add_argument(
        "--sift-contrast-threshold",
        type=float,
        default=DEFAULT_SIFT_CONTRAST_THRESHOLD,
        help="SIFT contrast threshold (higher = fewer keypoints)",
    )
    parser.add_argument(
        "--sift-edge-threshold",
        type=float,
        default=DEFAULT_SIFT_EDGE_THRESHOLD,
        help="SIFT edge threshold (higher = fewer edge-like keypoints)",
    )
    parser.add_argument(
        "--sift-n-octave-layers",
        type=int,
        default=DEFAULT_SIFT_N_OCTAVE_LAYERS,
        help="SIFT octave layers (more = more scale levels / keypoints)",
    )
    parser.add_argument(
        "--sift-sigma",
        type=float,
        default=DEFAULT_SIFT_SIGMA,
        help="SIFT Gaussian sigma at first octave",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    if (args.image_a is None) ^ (args.image_b is None):
        parser.error("Provide both --image-a and --image-b together.")

    if args.image_a is not None and args.image_b is not None:
        score_processed_images(
            image_a_path=args.image_a.resolve(),
            image_b_path=args.image_b.resolve(),
            sift_nfeatures=args.sift_nfeatures,
            sift_contrast_threshold=args.sift_contrast_threshold,
            sift_edge_threshold=args.sift_edge_threshold,
            sift_n_octave_layers=args.sift_n_octave_layers,
            sift_sigma=args.sift_sigma,
        )
        return

    if args.video is None:
        parser.error("Provide --video, or both --image-a and --image-b.")

    videos_dir = args.videos_dir.resolve()
    video_path = resolve_video_path(args.video, videos_dir)
    reference_root = args.reference_root.resolve()
    model_path = ensure_model(args.model.resolve())
    identity_dirs = (
        [resolve_identity_dir(reference_root, args.identity)]
        if args.identity
        else list_identity_dirs(reference_root)
    )
    sample_dir = args.sample_dir.resolve() / video_path.stem
    sample_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[IdentityRunSummary] = []
    for identity_index, identity_dir in enumerate(identity_dirs):
        identity_name = identity_dir.name
        print("\n" + "=" * 60)
        print(f"Comparing against identity: {identity_name}")
        results = run_realtime_matching(
            video_path=video_path,
            identity_dir=identity_dir,
            identity=identity_name,
            model_path=model_path,
            num_reference_frames=args.num_reference_frames,
            seed=args.seed,
            match_threshold=args.threshold,
            sample_dir=sample_dir if identity_index == 0 else None,
            sift_nfeatures=args.sift_nfeatures,
            sift_contrast_threshold=args.sift_contrast_threshold,
            sift_edge_threshold=args.sift_edge_threshold,
            sift_n_octave_layers=args.sift_n_octave_layers,
            sift_sigma=args.sift_sigma,
        )
        avg_best_score, verdict = print_summary(results, args.threshold)
        summaries.append(
            IdentityRunSummary(
                identity=identity_name,
                avg_best_score=avg_best_score,
                frame_count=len(results),
                verdict=verdict,
                frame_indices=[r.frame_index + 1 for r in results],
                frame_scores=[r.best_score for r in results],
            )
        )

    print("\n" + "#" * 60)
    print("Overall ranking by average best score")
    for i, row in enumerate(sorted(summaries, key=lambda x: x.avg_best_score, reverse=True), start=1):
        print(
            f"{i:>2}. {row.identity:<25} score={row.avg_best_score:.3f} "
            f"frames={row.frame_count:<4} verdict={row.verdict}"
        )
    plot_path = reference_root / f"{video_path.stem}_frame_scores.png"
    plot_identity_scores(video_path.name, summaries, args.threshold, plot_path)
    print(f"\nSaved query sample images -> {sample_dir}")


if __name__ == "__main__":
    main()
