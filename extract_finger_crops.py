"""
Batch-extract per-frame palm crops from hand videos.

Uses hand_preprocessing (palm only: native->min-side 512 keep aspect, MediaPipe, canny, then palm crop).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from hand_preprocessing import (
    DEFAULT_MODEL_PATH,
    HandPreprocessor,
    ensure_model,
    save_pipeline_steps,
)

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}
DEFAULT_REFERENCE_FRAMES = (40, 41, 42)
STEPS_REFERENCE_FRAMES = (1,)


def process_video(
    video_path: Path,
    output_root: Path,
    model_path: Path,
    max_frames: int | None = None,
    reference_frames: tuple[int, ...] = DEFAULT_REFERENCE_FRAMES,
    save_steps: bool = False,
) -> None:
    video_stem = video_path.stem
    output_dir = output_root / video_stem
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ERROR: Could not open {video_path.name}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    detected_frames = 0
    selected_set = set(reference_frames)
    last_needed = max(selected_set) if selected_set else 1

    with HandPreprocessor.create(model_path, mode="video") as preprocessor:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            if frame_idx >= last_needed:
                break
            ok, frame = cap.read()
            if not ok:
                break

            frame_no = frame_idx + 1
            is_reference = frame_no in selected_set

            if is_reference:
                result = preprocessor.process_frame(
                    frame, fps=fps, return_steps=save_steps,
                )
                if save_steps:
                    crops, steps = result
                else:
                    crops = result
                    steps = {}

                if crops is not None and crops.palm is not None:
                    frame_folder = output_dir / f"frame_{frame_no}"
                    if crops.save(frame_folder):
                        detected_frames += 1
                    if save_steps and steps:
                        steps_dir = frame_folder / "steps"
                        save_pipeline_steps(steps_dir, steps)
                        print(f"  Saved pipeline steps -> {steps_dir}")
                elif save_steps:
                    print(f"  WARNING: no hand on frame {frame_no}; steps not saved")

            frame_idx += 1

    cap.release()
    selected_text = ", ".join(str(n) for n in reference_frames)
    print(
        f"  Done: {video_path.name} -> {output_dir} "
        f"({detected_frames}/{len(reference_frames)} selected frames with hand: {selected_text})"
    )


def find_videos(videos_dir: Path) -> list[Path]:
    return sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract palm crops from hand videos.",
        epilog=(
            "Example:\n"
            "  python extract_finger_crops.py --video Eli_1772247537.mov\n"
            "  python extract_finger_crops.py --video Eli_1772247537.mov --steps"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--videos-dir", type=Path, default=Path("videos"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--reference-frames",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Frame numbers to save (1-based). "
            "Default without --steps: 40 41 42. With --steps: 1."
        ),
    )
    parser.add_argument(
        "--steps",
        action="store_true",
        help=(
            "Save frame 1 with intermediate pipeline images under "
            "<output>/<video>/frame_1/steps/: "
            "step1_resized (min-side 512), step2_landmarks, "
            "step3_clahe, step4_blur, step5_canny (60/150), "
            "step6_palm_crop, step7_palm_crop_filtered. "
            "Without this flag, saves frames 40 41 42 (palm crops only)."
        ),
    )
    args = parser.parse_args()

    if args.steps:
        reference_frames = tuple(args.reference_frames) if args.reference_frames else STEPS_REFERENCE_FRAMES
        save_steps = True
    else:
        reference_frames = (
            tuple(args.reference_frames)
            if args.reference_frames
            else DEFAULT_REFERENCE_FRAMES
        )
        save_steps = False

    videos_dir = args.videos_dir.resolve()
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    model_path = ensure_model(args.model.resolve())

    videos = [videos_dir / args.video] if args.video else find_videos(videos_dir)
    if not videos:
        print(f"No videos found in {videos_dir}")
        return

    print(f"Found {len(videos)} video(s). Output -> {output_root}")
    for video_path in videos:
        if not video_path.exists():
            print(f"  SKIP: {video_path.name} not found")
            continue
        print(f"Processing {video_path.name}...")
        process_video(
            video_path,
            output_root,
            model_path,
            max_frames=args.max_frames,
            reference_frames=tuple(sorted(set(reference_frames))),
            save_steps=save_steps,
        )


if __name__ == "__main__":
    main()
