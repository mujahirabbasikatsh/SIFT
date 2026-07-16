"""
Grid-search SIFT parameters for palm authentication.

Reuses matching logic from feature_match.py (headless, no GUI).
Class name = text before the first "_" in the video / identity folder name.
Success = correct class appears among the top-3 ranked identity folders.

Speed notes:
- Palm crops are extracted once.
- Reference palms are loaded once.
- Per combo, SIFT descriptors are computed once per image, then reused.
- Default --sift-nfeatures=1500 caps keypoints (nfeatures=0 is unlimited and very slow).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from feature_match import (
    DEFAULT_VIDEOS_DIR,
    MIN_QUERY_FRAME,
    ReferenceFrame,
    SIFTMatcher,
    VIDEO_EXTENSIONS,
    list_identity_dirs,
    sample_reference_frames,
)
from hand_preprocessing import DEFAULT_MODEL_PATH, HandCrops, HandPreprocessor, ensure_model

CONTRAST_VALUES = (0.04, 0.06, 0.08, 0.10, 0.12)
EDGE_VALUES = (5.0, 10.0, 15.0, 20.0, 25.0)
N_OCTAVE_LAYERS_VALUES = (3, 4, 5)
SIGMA_VALUES = (1.2, 1.4, 1.6, 1.8)
DEFAULT_NUM_COMBOS = 200  # sample from full 5x5x3x4 = 300 grid
DEFAULT_GRID_SIFT_NFEATURES = 1500  # 0 = unlimited (can take hours per combo)


@dataclass(frozen=True)
class SiftParams:
    contrast_threshold: float
    edge_threshold: float
    n_octave_layers: int
    sigma: float

    def label(self) -> str:
        return (
            f"contrast={self.contrast_threshold:.2f} "
            f"edge={self.edge_threshold:.0f} "
            f"layers={self.n_octave_layers} "
            f"sigma={self.sigma:.1f}"
        )


@dataclass
class VideoEvalResult:
    video: str
    true_class: str
    ranking: list[tuple[str, str, float]]  # (identity, class, score)
    top1_hit: bool
    top3_hit: bool
    correct_rank: int | None


DescPair = tuple[object, np.ndarray | None]


def class_from_name(name: str) -> str:
    """Class = text before the first underscore (Mujahir vs Mujahir2 stay distinct)."""
    stem = Path(name).stem if "." in name else name
    return stem.split("_", 1)[0]


def list_validation_videos(videos_dir: Path) -> list[Path]:
    videos = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"No validation videos found in {videos_dir}")
    return videos


def extract_query_crops(
    video_path: Path,
    model_path: Path,
) -> list[tuple[int, HandCrops]]:
    """Extract scored query palm crops once (frame >= MIN_QUERY_FRAME)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    crops_by_frame: list[tuple[int, HandCrops]] = []
    frame_idx = 0

    with HandPreprocessor.create(model_path, mode="video") as preprocessor:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no = frame_idx + 1
            crops = preprocessor.process_frame(frame, fps=fps)
            if crops is not None and frame_no >= MIN_QUERY_FRAME and crops.palm is not None:
                crops_by_frame.append((frame_no, crops))
            frame_idx += 1

    cap.release()
    return crops_by_frame


def preload_references(
    identity_dirs: list[Path],
    num_reference_frames: int,
    seed: int | None,
) -> dict[str, list[ReferenceFrame]]:
    refs: dict[str, list[ReferenceFrame]] = {}
    for identity_dir in identity_dirs:
        refs[identity_dir.name] = sample_reference_frames(
            identity_dir, num_reference_frames, seed=seed,
        )
    return refs


def describe_image(matcher: SIFTMatcher, image_bgr: np.ndarray) -> DescPair:
    return matcher.compute_descriptors(image_bgr)


def describe_query_cache(
    matcher: SIFTMatcher,
    query_cache: dict[str, tuple[str, list[tuple[int, HandCrops]]]],
) -> dict[str, list[DescPair]]:
    out: dict[str, list[DescPair]] = {}
    for video_name, (_, crops) in query_cache.items():
        out[video_name] = [describe_image(matcher, crop.palm) for _, crop in crops]
    return out


def describe_references(
    matcher: SIFTMatcher,
    references_by_identity: dict[str, list[ReferenceFrame]],
) -> dict[str, list[DescPair]]:
    out: dict[str, list[DescPair]] = {}
    for identity, refs in references_by_identity.items():
        descs: list[DescPair] = []
        for ref in refs:
            palm = ref.crops.get("palm")
            if palm is None:
                descs.append(([], None))
            else:
                descs.append(describe_image(matcher, palm))
        out[identity] = descs
    return out


def score_identity_from_descriptors(
    matcher: SIFTMatcher,
    query_descs: list[DescPair],
    ref_descs: list[DescPair],
) -> float:
    if not query_descs or not ref_descs:
        return 0.0
    best_scores = []
    for kp_q, des_q in query_descs:
        best = 0.0
        for kp_r, des_r in ref_descs:
            best = max(best, matcher.score_descriptors(kp_q, des_q, kp_r, des_r))
        best_scores.append(best)
    return float(np.mean(best_scores)) if best_scores else 0.0


def evaluate_video_cached(
    video_name: str,
    true_class: str,
    query_descs: list[DescPair],
    identity_dirs: list[Path],
    ref_descs_by_identity: dict[str, list[DescPair]],
    matcher: SIFTMatcher,
) -> VideoEvalResult:
    scored: list[tuple[str, str, float]] = []
    for identity_dir in identity_dirs:
        identity = identity_dir.name
        identity_class = class_from_name(identity)
        score = score_identity_from_descriptors(
            matcher,
            query_descs,
            ref_descs_by_identity.get(identity, []),
        )
        scored.append((identity, identity_class, score))

    ranking = sorted(scored, key=lambda x: x[2], reverse=True)
    top1_hit = bool(ranking) and ranking[0][1] == true_class
    top3_classes = {cls for _, cls, _ in ranking[:3]}
    top3_hit = true_class in top3_classes

    correct_rank: int | None = None
    for i, (_, cls, _) in enumerate(ranking, start=1):
        if cls == true_class:
            correct_rank = i
            break

    return VideoEvalResult(
        video=video_name,
        true_class=true_class,
        ranking=ranking,
        top1_hit=top1_hit,
        top3_hit=top3_hit,
        correct_rank=correct_rank,
    )


def param_grid(num_combos: int = DEFAULT_NUM_COMBOS, seed: int = 0) -> list[SiftParams]:
    """Build full 300-combo grid, then sample exactly num_combos (default 200)."""
    full = [
        SiftParams(contrast, edge, layers, sigma)
        for contrast, edge, layers, sigma in itertools.product(
            CONTRAST_VALUES,
            EDGE_VALUES,
            N_OCTAVE_LAYERS_VALUES,
            SIGMA_VALUES,
        )
    ]
    if num_combos >= len(full):
        return full
    rng = random.Random(seed)
    return rng.sample(full, k=num_combos)


def print_video_ranking(result: VideoEvalResult, top_k: int = 5) -> None:
    status = "TOP3-OK" if result.top3_hit else "TOP3-MISS"
    rank_txt = f"#{result.correct_rank}" if result.correct_rank is not None else "absent"
    print(
        f"  {result.video}: true={result.true_class} "
        f"correct_rank={rank_txt} top1={result.top1_hit} {status}"
    )
    for i, (identity, cls, score) in enumerate(result.ranking[:top_k], start=1):
        mark = " <--" if cls == result.true_class else ""
        print(f"    {i:>2}. {identity:<28} class={cls:<12} score={score:.3f}{mark}")


def save_results(
    output_dir: Path,
    params_list: list[SiftParams],
    all_combo_results: list[dict],
    best: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "grid_search_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "num_combinations": len(params_list),
                "best": best,
                "all_combinations": all_combo_results,
            },
            f,
            indent=2,
        )

    csv_path = output_dir / "grid_search_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "contrast_threshold",
                "edge_threshold",
                "n_octave_layers",
                "sigma",
                "top1_accuracy",
                "top3_accuracy",
                "num_videos",
                "top1_hits",
                "top3_hits",
            ],
        )
        writer.writeheader()
        for row in all_combo_results:
            writer.writerow(
                {
                    "contrast_threshold": row["params"]["contrast_threshold"],
                    "edge_threshold": row["params"]["edge_threshold"],
                    "n_octave_layers": row["params"]["n_octave_layers"],
                    "sigma": row["params"]["sigma"],
                    "top1_accuracy": row["top1_accuracy"],
                    "top3_accuracy": row["top3_accuracy"],
                    "num_videos": row["num_videos"],
                    "top1_hits": row["top1_hits"],
                    "top3_hits": row["top3_hits"],
                }
            )

    best_rankings_path = output_dir / "best_params_rankings.json"
    with best_rankings_path.open("w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    print(f"\nSaved summary -> {summary_path}")
    print(f"Saved CSV     -> {csv_path}")
    print(f"Saved best    -> {best_rankings_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid-search SIFT params for palm authentication (top-3 class accuracy).",
    )
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--reference-root", type=Path, default=Path("output"))
    parser.add_argument("--results-dir", type=Path, default=Path("grid_search_results"))
    parser.add_argument("--num-reference-frames", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0, help="Fixed seed for reference sampling and combo sampling")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--num-combos",
        type=int,
        default=DEFAULT_NUM_COMBOS,
        help=f"Number of SIFT combos to evaluate (sampled from full 300-grid). Default: {DEFAULT_NUM_COMBOS}",
    )
    parser.add_argument(
        "--max-combos",
        type=int,
        default=None,
        help="Optional further limit for smoke-testing (uses first N of sampled combos)",
    )
    parser.add_argument(
        "--sift-nfeatures",
        type=int,
        default=DEFAULT_GRID_SIFT_NFEATURES,
        help=(
            "Max SIFT keypoints per image for grid search "
            f"(default {DEFAULT_GRID_SIFT_NFEATURES}; 0 = unlimited, very slow)"
        ),
    )
    args = parser.parse_args()

    videos_dir = args.videos_dir.resolve()
    reference_root = args.reference_root.resolve()
    results_dir = args.results_dir.resolve()
    model_path = ensure_model(args.model.resolve())

    videos = list_validation_videos(videos_dir)
    identity_dirs = list_identity_dirs(reference_root)
    params_list = param_grid(num_combos=args.num_combos, seed=args.seed)
    if args.max_combos is not None:
        params_list = params_list[: max(0, args.max_combos)]

    print(f"Validation videos: {len(videos)}")
    for video in videos:
        print(f"  - {video.name} -> class {class_from_name(video.name)}")
    print(f"Identity folders: {len(identity_dirs)}")
    for identity_dir in identity_dirs:
        print(f"  - {identity_dir.name} -> class {class_from_name(identity_dir.name)}")
    print(f"Parameter combinations: {len(params_list)} (sampled from full 300-grid)")
    print(f"SIFT nfeatures cap: {args.sift_nfeatures}")
    print("Pre-extracting query palm crops (once per video)...")

    query_cache: dict[str, tuple[str, list[tuple[int, HandCrops]]]] = {}
    for video in videos:
        true_class = class_from_name(video.name)
        t0 = time.time()
        crops = extract_query_crops(video, model_path)
        query_cache[video.name] = (true_class, crops)
        print(
            f"  {video.name}: class={true_class} "
            f"query_frames={len(crops)} ({time.time() - t0:.1f}s)"
        )

    print("Preloading reference palms (once)...")
    references_by_identity = preload_references(
        identity_dirs, args.num_reference_frames, seed=args.seed,
    )

    all_combo_results: list[dict] = []
    best: dict | None = None
    grid_t0 = time.time()

    for combo_idx, params in enumerate(params_list, start=1):
        combo_t0 = time.time()
        matcher = SIFTMatcher(
            nfeatures=args.sift_nfeatures,
            contrast_threshold=params.contrast_threshold,
            edge_threshold=params.edge_threshold,
            n_octave_layers=params.n_octave_layers,
            sigma=params.sigma,
        )

        query_descs = describe_query_cache(matcher, query_cache)
        ref_descs = describe_references(matcher, references_by_identity)

        video_results: list[VideoEvalResult] = []
        for video_name, (true_class, _) in query_cache.items():
            result = evaluate_video_cached(
                video_name=video_name,
                true_class=true_class,
                query_descs=query_descs[video_name],
                identity_dirs=identity_dirs,
                ref_descs_by_identity=ref_descs,
                matcher=matcher,
            )
            video_results.append(result)

        num_videos = len(video_results)
        top1_hits = sum(1 for r in video_results if r.top1_hit)
        top3_hits = sum(1 for r in video_results if r.top3_hit)
        top1_acc = top1_hits / num_videos if num_videos else 0.0
        top3_acc = top3_hits / num_videos if num_videos else 0.0

        combo_row = {
            "params": asdict(params),
            "top1_accuracy": top1_acc,
            "top3_accuracy": top3_acc,
            "top1_hits": top1_hits,
            "top3_hits": top3_hits,
            "num_videos": num_videos,
            "elapsed_sec": time.time() - combo_t0,
            "per_video": [
                {
                    "video": r.video,
                    "true_class": r.true_class,
                    "top1_hit": r.top1_hit,
                    "top3_hit": r.top3_hit,
                    "correct_rank": r.correct_rank,
                    "ranking": [
                        {"identity": identity, "class": cls, "score": score}
                        for identity, cls, score in r.ranking
                    ],
                }
                for r in video_results
            ],
        }
        all_combo_results.append(combo_row)

        elapsed = combo_row["elapsed_sec"]
        avg = (time.time() - grid_t0) / combo_idx
        eta_min = avg * (len(params_list) - combo_idx) / 60.0
        print(
            f"[{combo_idx}/{len(params_list)}] {params.label()} | "
            f"top1={top1_acc:.3f} ({top1_hits}/{num_videos}) "
            f"top3={top3_acc:.3f} ({top3_hits}/{num_videos}) "
            f"in {elapsed:.1f}s | ETA {eta_min:.1f}m"
        )

        if best is None or (
            top3_acc,
            top1_acc,
        ) > (
            best["top3_accuracy"],
            best["top1_accuracy"],
        ):
            best = combo_row

    assert best is not None
    total_elapsed = time.time() - grid_t0

    print("\n" + "=" * 72)
    print("BEST PARAMETER COMBINATION (by top-3 accuracy, then top-1)")
    print("=" * 72)
    print(f"Params: {SiftParams(**best['params']).label()}")
    print(f"Top-1 accuracy: {best['top1_accuracy']:.3f} ({best['top1_hits']}/{best['num_videos']})")
    print(f"Top-3 accuracy: {best['top3_accuracy']:.3f} ({best['top3_hits']}/{best['num_videos']})")
    print("\nPer-video rankings for best params:")
    for video_row in best["per_video"]:
        ranking = [
            (item["identity"], item["class"], item["score"])
            for item in video_row["ranking"]
        ]
        print_video_ranking(
            VideoEvalResult(
                video=video_row["video"],
                true_class=video_row["true_class"],
                ranking=ranking,
                top1_hit=video_row["top1_hit"],
                top3_hit=video_row["top3_hit"],
                correct_rank=video_row["correct_rank"],
            )
        )

    print(f"\nGrid search finished in {total_elapsed / 60:.1f} minutes")
    save_results(results_dir, params_list, all_combo_results, best)

    print("\nEquivalent feature_match.py command for best params:")
    p = best["params"]
    print(
        "python feature_match.py --video <VIDEO> "
        f"--sift-nfeatures {args.sift_nfeatures} "
        f"--sift-contrast-threshold {p['contrast_threshold']} "
        f"--sift-edge-threshold {p['edge_threshold']} "
        f"--sift-n-octave-layers {p['n_octave_layers']} "
        f"--sift-sigma {p['sigma']}"
    )


if __name__ == "__main__":
    main()
