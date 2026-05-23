#!/usr/bin/env python3
"""
============================================================
  PREPARE CAPTURE DATA FOR SEMANTIC PIPELINE
============================================================
Chuan bi du lieu tu hawkbot_capture cho MapAnything pipeline.

Pipeline:
  1. Hawbot: hawkbot_capture.py --preview -> ~/capture_data/
  2. Copy ~/capture_data/ sang GPU machine
  3. GPU machine: python prepare_capture_for_pipeline.py --input ~/capture_data/
  4. GPU machine: python yolo_mapanything.py --input ~/capture_data/images/
     HOAC: Upload qua Gradio app (gradio_app.py)
  5. GPU machine: python export_map_for_robot.py --detections ... --odom ... --output robot_nav_map.json
  6. Copy robot_nav_map.json sang Hawbot
  7. Hawbot: /usr/bin/python3 semantic_nav_node.py --map robot_nav_map.json

Script nay chi lam buoc 3: chuan bi thu muc images/ cho pipeline.
"""

import os
import sys
import json
import argparse
import shutil
import glob


def prepare_capture_data(input_dir, max_frames=0, frame_step=1):
    """
    Chuan bi du lieu capture cho MapAnything pipeline.

    MapAnything can thu muc co cau truc:
      input_dir/images/*.png  (hoac .jpg)

    hawkbot_capture tao ra:
      input_dir/frame_000000.png
      input_dir/frame_000001.png
      ...
      input_dir/metadata.json
      input_dir/odom_tum.txt

    Script nay:
    - Tao thu muc input_dir/images/ (neu chua co)
    - Copy/link anh tu frame_*.png vao images/
    - Loc bot frame neu can (frame_step)
    """

    print("=" * 60)
    print("  PREPARE CAPTURE DATA FOR SEMANTIC PIPELINE")
    print("=" * 60)
    print(f"  Input:  {input_dir}")

    # Kiem tra input dir
    if not os.path.exists(input_dir):
        print(f"  ERROR: Directory not found: {input_dir}")
        sys.exit(1)

    # Tim frame files
    frame_pattern = os.path.join(input_dir, "frame_*.png")
    frame_files = sorted(glob.glob(frame_pattern))

    if not frame_files:
        # Thu tim trong thu muc con
        frame_pattern = os.path.join(input_dir, "images", "frame_*.png")
        frame_files = sorted(glob.glob(frame_pattern))

    if not frame_files:
        # Thu tim jpg
        frame_pattern = os.path.join(input_dir, "*.jpg")
        frame_files = sorted(glob.glob(frame_pattern))

    if not frame_files:
        # Thu tim trong thu muc con
        frame_pattern = os.path.join(input_dir, "images", "*.jpg")
        frame_files = sorted(glob.glob(frame_pattern))

    if not frame_files:
        print(f"  ERROR: No image files found in {input_dir}")
        sys.exit(1)

    print(f"  Found {len(frame_files)} images")

    # Filter by step
    if frame_step > 1:
        frame_files = frame_files[::frame_step]
        print(f"  Using every {frame_step}th frame: {len(frame_files)} images")

    # Limit
    if max_frames > 0 and len(frame_files) > max_frames:
        frame_files = frame_files[:max_frames]
        print(f"  Limited to first {max_frames} frames")

    # Check if images/ subdir already exists with content
    images_dir = os.path.join(input_dir, "images")
    existing = glob.glob(os.path.join(images_dir, "*.png")) + \
               glob.glob(os.path.join(images_dir, "*.jpg"))

    if len(existing) == len(frame_files):
        print(f"  images/ directory already has {len(existing)} files - OK!")
        print(f"  Ready for pipeline!")
        return images_dir

    # Create images/ directory
    os.makedirs(images_dir, exist_ok=True)

    # Copy images
    print(f"\n  Copying {len(frame_files)} images to {images_dir}/...")

    for i, src in enumerate(frame_files):
        # Get basename
        basename = os.path.basename(src)

        # If basename starts with "frame_", rename to sequential number
        # MapAnything likes sequential filenames
        dst = os.path.join(images_dir, basename)

        # Use symlink if possible (faster, less disk space)
        if os.path.exists(dst):
            # Already exists, skip
            continue

        try:
            os.symlink(os.path.abspath(src), dst)
        except OSError:
            # Symlink failed, copy instead
            shutil.copy2(src, dst)

        if (i + 1) % 20 == 0 or i == 0:
            print(f"    {i+1}/{len(frame_files)}: {basename}")

    print(f"\n  Done! {len(frame_files)} images ready in {images_dir}/")

    # Check for odom data
    odom_path = os.path.join(input_dir, "odom_tum.txt")
    metadata_path = os.path.join(input_dir, "metadata.json")

    if os.path.exists(odom_path):
        with open(odom_path, 'r') as f:
            odom_count = sum(1 for line in f if line.strip())
        print(f"  Odom data: {odom_path} ({odom_count} entries)")
    else:
        print(f"  WARNING: No odom_tum.txt found")

    if os.path.exists(metadata_path):
        print(f"  Metadata:  {metadata_path}")
    else:
        print(f"  WARNING: No metadata.json found")

    # Print next steps
    print(f"\n{'=' * 60}")
    print(f"  NEXT STEPS")
    print(f"{'=' * 60}")
    print(f"")
    print(f"  Option A: Run YOLO + MapAnything (command line):")
    print(f"    cd ~/mapanything_yolo")
    print(f"    conda activate mapanything")
    print(f"    python yolo_mapanything.py --input {images_dir} --output_dir ~/semantic_map_output")
    print(f"")
    print(f"  Option B: Run via Gradio app (GUI):")
    print(f"    1. python scripts/gradio_app.py")
    print(f"    2. Upload images from: {images_dir}")
    print(f"    3. Click 'Reconstruct'")
    print(f"")
    print(f"  Option C: If you already have gradio_to_semantic.py:")
    print(f"    python gradio_to_semantic.py --gradio_dir {input_dir} --output_dir ~/semantic_map_output")
    print(f"")
    print(f"  After pipeline, export map for robot:")
    print(f"    python export_map_for_robot.py \\")
    print(f"      --detections ~/semantic_map_output/detections.npz \\")
    print(f"      --predictions {input_dir}/predictions.npz \\")
    print(f"      --odom {odom_path} \\")
    print(f"      --metadata {metadata_path} \\")
    print(f"      --output robot_nav_map.json")
    print(f"{'=' * 60}")

    return images_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare capture data for semantic pipeline")
    parser.add_argument("--input", type=str, required=True,
                        help="Capture data directory (from hawkbot_capture.py)")
    parser.add_argument("--max_frames", type=int, default=0,
                        help="Max frames to use (0=all)")
    parser.add_argument("--frame_step", type=int, default=1,
                        help="Use every Nth frame (1=all, 2=every other)")
    args = parser.parse_args()

    prepare_capture_data(args.input, args.max_frames, args.frame_step)
