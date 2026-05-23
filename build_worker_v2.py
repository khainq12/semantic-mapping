#!/usr/bin/env python3
"""
Build Worker V2 - Semantic 3D Map Builder (Subprocess)
======================================================
Chay trong subprocess rieng (co CUDA context rieng), tranh Flask segfault.

Su dung truc tiep cac ham tu yolo_mapanything.py (da test thanh cong):
- depthmap_to_world_frame() cho proper 3D projection
- YOLO alpha blending + depth filtering cho semantic coloring
- trimesh PointCloud cho PLY export

Them:
- Chunked processing (tranh OOM voi nhieu frames)
- Status JSON writing (Flask theo doi tien do)
- NPZ + binary output cho Flask 3D viewer

Usage (called by semantic_web_v2.py):
    python build_worker_v2.py --input_dir ~/semantic_upload --output_dir ~/semantic_map_output
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
import json
import shutil
import sys
import time

import cv2
import numpy as np
import torch

# ====== GPU Selection: Auto-detect best GPU ======
if torch.cuda.is_available():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            best_idx = 0
            best_mem = 0
            for i in range(num_gpus):
                props = torch.cuda.get_device_properties(i)
                if props.total_memory > best_mem:
                    best_mem = props.total_memory
                    best_idx = i
            os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
            torch.cuda.set_device(best_idx)

# ====== YOLO imports ======
from ultralytics import YOLO

# ====== MapAnything imports ======
from mapanything.models import MapAnything
from mapanything.utils.geometry import depthmap_to_world_frame
from mapanything.utils.image import load_images

# predictions_to_glb needs rerun-sdk - make it optional
predictions_to_glb = None
try:
    from mapanything.utils.viz import predictions_to_glb
except ImportError as _e:
    print(f"WARNING: Could not import predictions_to_glb: {_e}")
    print("GLB export will be skipped (PLY/NPZ still work)")


# ============================================================
# CLASS COLORS & CONSTANTS
# ============================================================
NO_CLASS = -1

CLASS_COLORS = {
    "person": [255, 0, 0], "car": [0, 255, 0], "truck": [0, 200, 0],
    "bus": [0, 150, 0], "bicycle": [0, 0, 255], "motorbike": [0, 50, 200],
    "chair": [255, 255, 0], "diningtable": [200, 200, 0], "table": [200, 200, 0],
    "couch": [150, 150, 0], "tv": [255, 0, 255], "laptop": [200, 0, 200],
    "cell phone": [150, 0, 150], "phone": [150, 0, 150],
    "bottle": [0, 255, 255], "cup": [0, 200, 200],
    "dog": [255, 128, 0], "cat": [200, 100, 0],
    "refrigerator": [128, 0, 255], "keyboard": [255, 165, 0],
    "mouse": [0, 128, 128], "sink": [64, 224, 208],
    "handbag": [255, 192, 203], "traffic light": [255, 215, 0],
    "train": [165, 42, 42], "potted plant": [34, 139, 34],
    "oven": [200, 100, 50], "microwave": [180, 80, 40],
    "toaster": [160, 60, 30], "clock": [100, 100, 200],
    "vase": [200, 150, 100], "scissors": [128, 128, 200],
    "teddy bear": [200, 150, 100], "toothbrush": [100, 200, 150],
    "remote": [150, 100, 200], "book": [180, 120, 60],
    "umbrella": [80, 120, 200], "backpack": [200, 80, 80],
    "sports ball": [220, 180, 60], "dumbbell": [100, 100, 100],
}

DEFAULT_OBJECT_COLOR = [128, 128, 128]


def ensure_uint8_image(img):
    """Ensure image is uint8 in 0-255 range.
    
    MapAnything's img_no_norm can return:
    - uint8 (0-255) → already correct
    - float32 (0-1) → need to scale to 0-255
    - float32 (0-255) → just convert to uint8
    
    This auto-detects and normalizes.
    """
    if img.dtype == np.uint8:
        return img
    
    img_float = img.astype(np.float32)
    
    # Auto-detect range: if max <= 1.5, assume 0-1 range
    valid = img_float[np.isfinite(img_float)]
    if len(valid) == 0:
        return np.zeros_like(img, dtype=np.uint8)
    
    max_val = float(np.max(valid))
    
    if max_val <= 1.5:
        # 0-1 range → scale to 0-255
        img_float = img_float * 255.0
    
    return np.clip(img_float, 0, 255).astype(np.uint8)


def npz_to_glb_coords(points):
    """Convert from NPZ coordinate system to GLB (Three.js) coordinate system.
    In GLB: Y is up, in NPZ: Z is typically up.
    This flips Y and Z axes for proper Three.js rendering.
    """
    glb_points = points.copy()
    glb_points[:, 1] = -glb_points[:, 1]
    glb_points[:, 2] = -glb_points[:, 2]
    return glb_points


# ============================================================
# STATUS JSON WRITER
# ============================================================
def write_status(status_file, status, progress, message, extra=None):
    """Write status JSON for Flask to read."""
    data = {
        "status": status,        # "running", "done", "error"
        "progress": progress,    # 0.0 - 1.0
        "message": message,
        "timestamp": time.time(),
    }
    if extra:
        data.update(extra)
    try:
        with open(status_file, 'w') as f:
            json.dump(data, f)
    except Exception as e:
        print(f"Warning: Could not write status: {e}")


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def get_image_paths(frames_dir):
    """Get sorted list of image paths."""
    exts = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]
    files = sorted([f for f in os.listdir(frames_dir) if any(f.endswith(e) for e in exts)])
    return [os.path.join(frames_dir, f) for f in files]


def get_frame_sizes(frames_dir):
    """Read original frame sizes (H, W)."""
    paths = get_image_paths(frames_dir)
    sizes = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            sizes.append((img.shape[0], img.shape[1]))
        else:
            sizes.append((0, 0))
    return sizes


def run_yolo_on_frames(frames_dir, yolo_model, conf_threshold=0.3):
    """Run YOLO detection on all frames."""
    results = yolo_model.predict(
        source=frames_dir, conf=conf_threshold, save=False, verbose=False
    )
    all_detections = []
    for r in results:
        frame_dets = []
        if r.boxes is not None:
            for box_idx, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                cls_name = yolo_model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                mask = None
                # Check for segmentation masks
                if r.masks is not None and box_idx < len(r.masks):
                    try:
                        if hasattr(r.masks, 'data') and r.masks.data is not None:
                            mask_tensor = r.masks.data[box_idx]
                            mask = mask_tensor.cpu().numpy().astype(np.uint8)
                    except Exception:
                        mask = None
                frame_dets.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": conf,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "mask": mask,
                })
        all_detections.append(frame_dets)
    return all_detections


# ============================================================
# COLORIZE WITH YOLO (proper implementation with depth filtering)
# ============================================================
def colorize_images_with_yolo(flat_views, yolo_detections, yolo_model_names,
                               orig_frame_sizes, blend_alpha=0.45,
                               depth_filter=True, depth_ratio=0.35,
                               erode_pixels=2):
    """
    Colorize images with YOLO detection results using alpha blending.
    
    This is a proper implementation that:
    - Scales bboxes from original resolution to model resolution
    - Shrinks bboxes by erode_pixels to avoid border background
    - Applies depth filtering to remove background within bbox
    - Uses alpha blending (YOLO color + original color)
    - Handles overlapping detections (highest confidence wins)
    
    Args:
        flat_views: list of (global_idx, view_data) tuples
        yolo_detections: list of detection lists per frame
        yolo_model_names: dict mapping class_id to class_name
        orig_frame_sizes: list of (H_orig, W_orig) for each frame
        blend_alpha: float, YOLO color blend ratio (0.45 = 45% YOLO + 55% original)
        depth_filter: bool, whether to filter background pixels by depth
        depth_ratio: float, depth range ratio for filtering (0.35 = middle 65%)
        erode_pixels: int, pixels to shrink bbox on each side
    
    Returns:
        colored_images: list of (H, W, 3) uint8 arrays with blended colors
        label_maps: list of (H, W) int32 arrays with class labels (-1 = no class)
    """
    colored_images = []
    label_maps = []
    class_counts = {}
    
    for i, (global_idx, view_data) in enumerate(flat_views):
        img = view_data["img"].copy()  # (H, W, 3) - always uint8 0-255 from ensure_uint8_image
        H, W = img.shape[:2]
        depth = view_data["depth"]     # (H, W) or (H, W, 1)
        
        if depth.ndim == 3:
            depth = depth.squeeze(-1)
        
        # Initialize label map and confidence map
        label_map = np.full((H, W), NO_CLASS, dtype=np.int32)
        conf_map = np.full((H, W), 0.0, dtype=np.float32)
        colored = img.copy().astype(np.float32)  # img is uint8 0-255, colored is float 0-255
        
        # Get original frame size for bbox scaling
        if global_idx < len(orig_frame_sizes):
            H_orig, W_orig = orig_frame_sizes[global_idx]
        else:
            H_orig, W_orig = H, W
        
        scale_x = W / W_orig if W_orig > 0 else 1.0
        scale_y = H / H_orig if H_orig > 0 else 1.0
        
        # Get YOLO detections for this frame
        if global_idx < len(yolo_detections):
            for det in yolo_detections[global_idx]:
                x1, y1, x2, y2 = det["bbox"]
                cls_id = det["class_id"]
                cls_name = det["class_name"]
                conf = det.get("confidence", 0.5)
                
                # Scale bbox to model resolution
                sx1 = int(x1 * scale_x)
                sy1 = int(y1 * scale_y)
                sx2 = int(x2 * scale_x)
                sy2 = int(y2 * scale_y)
                
                # Clamp to image bounds
                sx1 = max(0, min(sx1, W - 1))
                sy1 = max(0, min(sy1, H - 1))
                sx2 = max(0, min(sx2, W - 1))
                sy2 = max(0, min(sy2, H - 1))
                
                if sx2 <= sx1 or sy2 <= sy1:
                    continue
                
                # Erode bbox to avoid border background
                if erode_pixels > 0:
                    sx1 = min(sx1 + erode_pixels, W - 1)
                    sy1 = min(sy1 + erode_pixels, H - 1)
                    sx2 = max(sx2 - erode_pixels, 0)
                    sy2 = max(sy2 - erode_pixels, 0)
                
                if sx2 <= sx1 or sy2 <= sy1:
                    continue
                
                # Get bbox region
                bbox_depth = depth[sy1:sy2, sx1:sx2]
                bbox_conf = conf_map[sy1:sy2, sx1:sx2]
                bbox_label = label_map[sy1:sy2, sx1:sx2]
                
                # Depth filtering: only label pixels within depth range of object
                if depth_filter and bbox_depth.size > 0:
                    valid_depth = bbox_depth[bbox_depth > 0]
                    if len(valid_depth) > 10:
                        d_min = np.percentile(valid_depth, 5)
                        d_max = np.percentile(valid_depth, 95)
                        d_range = d_max - d_min
                        # Keep pixels in the middle portion of depth range
                        d_low = d_min + d_range * depth_ratio * 0.5
                        d_high = d_max - d_range * depth_ratio * 0.5
                        depth_mask = (bbox_depth >= d_low) & (bbox_depth <= d_high)
                    else:
                        depth_mask = np.ones_like(bbox_depth, dtype=bool)
                else:
                    depth_mask = np.ones_like(bbox_depth, dtype=bool)
                
                # Only update pixels with higher confidence AND within depth range
                update_mask = (conf > bbox_conf) & depth_mask
                bbox_label[update_mask] = cls_id
                bbox_conf[update_mask] = conf
                
                label_map[sy1:sy2, sx1:sx2] = bbox_label
                conf_map[sy1:sy2, sx1:sx2] = bbox_conf
                
                # Count detections
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        # Apply alpha blending for labeled pixels
        yolo_color_map = np.zeros((H, W, 3), dtype=np.float32)
        has_label = label_map != NO_CLASS
        
        for cls_id_val in np.unique(label_map):
            if cls_id_val == NO_CLASS:
                continue
            cls_name = yolo_model_names.get(int(cls_id_val), f"class_{cls_id_val}")
            color = np.array(CLASS_COLORS.get(cls_name, DEFAULT_OBJECT_COLOR), dtype=np.float32)
            mask = label_map == cls_id_val
            yolo_color_map[mask] = color
        
        # Blend: result = alpha * yolo_color + (1-alpha) * original
        if has_label.any():
            colored[has_label] = (
                blend_alpha * yolo_color_map[has_label]
                + (1.0 - blend_alpha) * colored[has_label]
            )
        
        colored_images.append(np.clip(colored, 0, 255).astype(np.uint8))
        label_maps.append(label_map)
    
    # Print summary
    if class_counts:
        print("  YOLO colorization summary:")
        for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"    {cls_name}: {count} detections")
    
    return colored_images, label_maps


# ============================================================
# SAVE PLY WITH LABELS (using trimesh)
# ============================================================
def save_semantic_ply_with_labels(points, colors, labels, class_names, output_path):
    """Save semantic 3D point cloud as PLY using trimesh.
    
    Args:
        points: (N, 3) float32 3D points
        colors: (N, 3) uint8 RGB colors
        labels: (N,) int32 class labels
        class_names: dict mapping class_id to class_name
        output_path: str, output PLY file path
    """
    from trimesh import PointCloud
    
    colors_uint8 = np.clip(colors, 0, 255).astype(np.uint8)
    pc = PointCloud(points, colors_uint8)
    pc.export(output_path)
    print(f"  Saved PLY: {output_path} ({len(points):,} points)")


# ============================================================
# CHUNKED MAPANYTHING INFERENCE
# ============================================================
def run_mapanything_chunked(frames_dir, chunk_size=8, overlap=2, use_apache=False,
                            status_file=None):
    """
    Run MapAnything on chunks of frames, avoiding OOM.
    Returns list of (outputs_per_view, chunk_start_idx) tuples.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if 'cuda' in device:
        device_idx = int(device.split(':')[-1]) if ':' in device else 0
        gpu_name = torch.cuda.get_device_name(device_idx)
        gpu_mem = torch.cuda.get_device_properties(device_idx).total_memory / 1e9
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    # Load model
    model_name = "facebook/map-anything-apache" if use_apache else "facebook/map-anything"
    print(f"Loading MapAnything: {model_name}")
    model = MapAnything.from_pretrained(model_name).to(device)
    model.eval()
    print("Model loaded!")

    # Get all image paths
    all_paths = get_image_paths(frames_dir)
    total_frames = len(all_paths)
    print(f"Total frames: {total_frames}, Chunk size: {chunk_size}, Overlap: {overlap}")

    if total_frames == 0:
        print("No images found!")
        return []

    # Split into chunks with overlap
    chunks = []
    start = 0
    while start < total_frames:
        end = min(start + chunk_size, total_frames)
        chunk_paths = all_paths[start:end]
        chunks.append({"start": start, "end": end, "paths": chunk_paths})
        if end == total_frames:
            break
        start += chunk_size - overlap

    print(f"Split into {len(chunks)} chunks")

    # Auto-detect AMP dtype
    if 'cuda' in device:
        device_idx = int(device.split(':')[-1]) if ':' in device else 0
        amp_dtype = "bf16" if torch.cuda.is_bf16_supported(device_idx) else "fp16"
    else:
        amp_dtype = "fp32"

    # Process each chunk
    all_outputs = []  # list of (view_outputs, chunk_start_idx)

    for chunk_idx, chunk_info in enumerate(chunks):
        progress = (chunk_idx + 0.5) / len(chunks) * 0.7 + 0.15  # 15%-85%
        write_status(status_file, "running", progress,
                     f"Processing chunk {chunk_idx+1}/{len(chunks)} ({len(chunk_info['paths'])} frames)")

        print(f"\n{'='*50}")
        print(f"Chunk {chunk_idx+1}/{len(chunks)}: frames {chunk_info['start']}-{chunk_info['end']-1}")
        print(f"{'='*50}")

        # Create temp chunk dir with symlinks
        chunk_dir = os.path.join(frames_dir, f"_chunk_{chunk_idx:03d}")
        os.makedirs(chunk_dir, exist_ok=True)
        for p in chunk_info["paths"]:
            dst = os.path.join(chunk_dir, os.path.basename(p))
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(p), dst)

        try:
            views = load_images(chunk_dir)
            print(f"Loaded {len(views)} views")

            torch.cuda.empty_cache()
            gc.collect()

            with torch.no_grad():
                outputs = model.infer(
                    views,
                    memory_efficient_inference=True,
                    minibatch_size=1,
                    use_amp=True,
                    amp_dtype=amp_dtype,
                    apply_mask=True,
                    mask_edges=True,
                )

            # Convert outputs to CPU numpy immediately to free GPU memory
            chunk_outputs = []
            for pred in outputs:
                depth = pred["depth_z"][0].squeeze(-1)
                K = pred["intrinsics"][0]
                pose = pred["camera_poses"][0]
                pts3d, valid = depthmap_to_world_frame(depth, K, pose)

                mask_bool = (
                    pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
                    & valid.cpu().numpy()
                )

                img_raw = pred["img_no_norm"][0].cpu().numpy()
                img_uint8 = ensure_uint8_image(img_raw)
                
                # Debug: print image stats for first frame only
                if len(chunk_outputs) == 0 and chunk_idx == 0:
                    print(f"  Image stats: dtype={img_raw.dtype}, min={img_raw.min():.3f}, max={img_raw.max():.3f}")
                    print(f"  After ensure_uint8: dtype={img_uint8.dtype}, min={img_uint8.min()}, max={img_uint8.max()}")
                
                chunk_outputs.append({
                    "pts3d": pts3d.cpu().numpy(),
                    "mask": mask_bool,
                    "img": img_uint8,  # Always uint8 0-255
                    "depth": depth.cpu().numpy(),
                    "intrinsics": K.cpu().numpy(),
                    "pose": pose.cpu().numpy(),
                })

            # Delete GPU tensors
            del outputs
            torch.cuda.empty_cache()
            gc.collect()

            total_pts = sum(r["mask"].sum() for r in chunk_outputs)
            print(f"Chunk done: {len(chunk_outputs)} views, {total_pts:,} points")

            all_outputs.append((chunk_outputs, chunk_info["start"]))

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"OOM on chunk {chunk_idx}! Trying with fewer frames...")
                torch.cuda.empty_cache()
                gc.collect()

                # Retry with half the chunk
                half = len(chunk_info["paths"]) // 2
                if half < 2:
                    print("Chunk too small, skipping!")
                    all_outputs.append(([], chunk_info["start"]))
                    continue

                for sub_start in range(0, len(chunk_info["paths"]), max(2, half)):
                    sub_end = min(sub_start + half, len(chunk_info["paths"]))
                    sub_paths = chunk_info["paths"][sub_start:sub_end]
                    sub_dir = os.path.join(frames_dir, f"_chunk_{chunk_idx:03d}_sub_{sub_start}")
                    os.makedirs(sub_dir, exist_ok=True)
                    for p in sub_paths:
                        dst = os.path.join(sub_dir, os.path.basename(p))
                        if not os.path.exists(dst):
                            os.symlink(os.path.abspath(p), dst)

                    try:
                        sub_views = load_images(sub_dir)
                        torch.cuda.empty_cache()
                        gc.collect()
                        with torch.no_grad():
                            sub_outputs = model.infer(
                                sub_views,
                                memory_efficient_inference=True,
                                minibatch_size=1,
                                use_amp=True,
                                amp_dtype=amp_dtype,
                                apply_mask=True,
                                mask_edges=True,
                            )
                        sub_chunk = []
                        for pred in sub_outputs:
                            depth = pred["depth_z"][0].squeeze(-1)
                            K = pred["intrinsics"][0]
                            pose = pred["camera_poses"][0]
                            pts3d, valid = depthmap_to_world_frame(depth, K, pose)
                            mask_t = pred["mask"][0].squeeze(-1)
                            mask_b = mask_t.cpu().numpy().astype(bool) & valid.cpu().numpy()
                            img_raw = pred["img_no_norm"][0].cpu().numpy()
                        img_uint8 = ensure_uint8_image(img_raw)
                        
                        sub_chunk.append({
                                "pts3d": pts3d.cpu().numpy(),
                                "mask": mask_b,
                                "img": img_uint8,  # Always uint8 0-255
                                "depth": depth.cpu().numpy(),
                                "intrinsics": K.cpu().numpy(),
                                "pose": pose.cpu().numpy(),
                            })
                        del sub_outputs
                        torch.cuda.empty_cache()
                        gc.collect()
                        all_outputs.append((sub_chunk, chunk_info["start"] + sub_start))
                        print(f"Sub-chunk done: {len(sub_chunk)} views")
                    except RuntimeError as e2:
                        print(f"Sub-chunk also OOM: {e2}")
                        all_outputs.append(([], chunk_info["start"] + sub_start))
                    finally:
                        if os.path.exists(sub_dir):
                            shutil.rmtree(sub_dir)
            else:
                print(f"Error: {e}")
                all_outputs.append(([], chunk_info["start"]))

        finally:
            # Cleanup chunk dir
            if os.path.exists(chunk_dir):
                shutil.rmtree(chunk_dir)

    # Free model
    del model
    torch.cuda.empty_cache()
    gc.collect()

    return all_outputs


# ============================================================
# ICP ALIGNMENT (for merging chunks)
# ============================================================
def icp_align(source_pts, target_pts, max_iterations=50, tolerance=1e-5):
    """Simple ICP alignment."""
    from scipy.spatial import KDTree

    src = source_pts.copy()
    tgt = target_pts.copy()

    # Subsample if too many points
    max_pts = 50000
    if len(src) > max_pts:
        idx = np.random.choice(len(src), max_pts, replace=False)
        src = src[idx]
    if len(tgt) > max_pts:
        idx = np.random.choice(len(tgt), max_pts, replace=False)
        tgt = tgt[idx]

    src_center = src.mean(axis=0)
    tgt_center = tgt.mean(axis=0)
    src_centered = src - src_center
    tgt_centered = tgt - tgt_center

    tree = KDTree(tgt_centered)
    prev_error = float("inf")
    R_best = np.eye(3)
    t_best = np.zeros(3)

    for iteration in range(max_iterations):
        distances, indices = tree.query(src_centered)
        mean_error = np.mean(distances)
        if abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error

        matched_tgt = tgt_centered[indices]
        H = src_centered.T @ matched_tgt
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = tgt_centered.mean(axis=0) - R @ src_centered.mean(axis=0)
        src_centered = (R @ src_centered.T).T + t
        R_best = R
        t_best = t + tgt_center - R_best @ src_center

    T_final = np.eye(4)
    T_final[:3, :3] = R_best
    T_final[:3, 3] = t_best
    return T_final


def align_chunk_points(all_outputs, overlap=2):
    """
    Align chunk point clouds using ICP on overlapping frames.
    all_outputs: list of (chunk_outputs, chunk_start_idx)
    """
    if len(all_outputs) <= 1:
        return all_outputs

    print(f"\nMerging {len(all_outputs)} chunks with ICP alignment...")

    cumulative_transform = np.eye(4)

    for chunk_idx in range(1, len(all_outputs)):
        chunk_outputs, chunk_start = all_outputs[chunk_idx]
        prev_outputs, prev_start = all_outputs[chunk_idx - 1]

        if not chunk_outputs or not prev_outputs:
            continue

        # Get overlap points
        prev_overlap_pts = []
        n_overlap = min(overlap, len(prev_outputs))
        for view_idx in range(max(0, len(prev_outputs) - n_overlap), len(prev_outputs)):
            mask = prev_outputs[view_idx]["mask"]
            pts = prev_outputs[view_idx]["pts3d"].reshape(-1, 3)[mask.reshape(-1)]
            if len(pts) > 0:
                if len(pts) > 5000:
                    idx = np.random.choice(len(pts), 5000, replace=False)
                    pts = pts[idx]
                prev_overlap_pts.append(pts)

        curr_overlap_pts = []
        for view_idx in range(min(overlap, len(chunk_outputs))):
            mask = chunk_outputs[view_idx]["mask"]
            pts = chunk_outputs[view_idx]["pts3d"].reshape(-1, 3)[mask.reshape(-1)]
            if len(pts) > 0:
                if len(pts) > 5000:
                    idx = np.random.choice(len(pts), 5000, replace=False)
                    pts = pts[idx]
                curr_overlap_pts.append(pts)

        if prev_overlap_pts and curr_overlap_pts:
            prev_pts = np.concatenate(prev_overlap_pts, axis=0)
            curr_pts = np.concatenate(curr_overlap_pts, axis=0)
            print(f"  Chunk {chunk_idx}: ICP with {len(prev_pts):,} <-> {len(curr_pts):,} overlap points")

            try:
                T = icp_align(curr_pts, prev_pts, max_iterations=30)
                cumulative_transform = T @ cumulative_transform
                print(f"  Translation: [{T[0,3]:.3f}, {T[1,3]:.3f}, {T[2,3]:.3f}]")
            except Exception as e:
                print(f"  ICP failed: {e}, using identity")

        # Apply cumulative transform to all points in current chunk
        R = cumulative_transform[:3, :3]
        t = cumulative_transform[:3, 3]
        for view_data in chunk_outputs:
            pts3d = view_data["pts3d"]
            shape = pts3d.shape
            pts_flat = pts3d.reshape(-1, 3)
            pts_flat = (R @ pts_flat.T).T + t
            view_data["pts3d"] = pts_flat.reshape(shape)

    return all_outputs


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Worker V2 - Semantic 3D Map Builder")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with input images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for output files")
    parser.add_argument("--yolo_model", type=str, default="yolo11n.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO confidence threshold")
    parser.add_argument("--chunk_size", type=int, default=8, help="Frames per chunk")
    parser.add_argument("--overlap", type=int, default=2, help="Overlap frames between chunks")
    parser.add_argument("--max_frames", type=int, default=20, help="Max frames to process")
    parser.add_argument("--blend_alpha", type=float, default=0.45, help="YOLO color blend alpha")
    parser.add_argument("--depth_ratio", type=float, default=0.35, help="Depth filtering ratio")
    parser.add_argument("--erode", type=int, default=2, help="Bbox erosion pixels")
    parser.add_argument("--apache", action="store_true", help="Use Apache 2.0 model")
    args = parser.parse_args()

    status_file = os.path.join(args.output_dir, "build_status.json")
    os.makedirs(args.output_dir, exist_ok=True)

    t_start = time.time()

    try:
        # ====== Step 1: Prepare images ======
        write_status(status_file, "running", 0.0, "Preparing images...")

        all_paths = get_image_paths(args.input_dir)
        print(f"Found {len(all_paths)} images in {args.input_dir}")

        # Limit frames
        if len(all_paths) > args.max_frames:
            print(f"Limiting to {args.max_frames} frames (from {len(all_paths)})")
            indices = np.linspace(0, len(all_paths) - 1, args.max_frames, dtype=int)
            selected_paths = [all_paths[i] for i in indices]

            limited_dir = os.path.join(args.output_dir, "_limited_frames")
            if os.path.exists(limited_dir):
                shutil.rmtree(limited_dir)
            os.makedirs(limited_dir, exist_ok=True)

            for idx, src_path in enumerate(selected_paths):
                ext = os.path.splitext(src_path)[1]
                dst = os.path.join(limited_dir, f"{idx:06d}{ext}")
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(src_path), dst)

            frames_dir = limited_dir
        else:
            frames_dir = args.input_dir

        orig_frame_sizes = get_frame_sizes(frames_dir)
        print(f"Frame sizes (first 3): {orig_frame_sizes[:3]}")

        # ====== Step 2: YOLO detection ======
        write_status(status_file, "running", 0.05, f"Running YOLO detection ({args.yolo_model})...")

        print(f"\nRunning YOLO ({args.yolo_model})...")
        yolo = YOLO(args.yolo_model)
        yolo_model_names = yolo.model.names

        is_seg = getattr(yolo, 'task', 'detect') == 'segment'
        if is_seg:
            print("Segmentation model detected! Will use precise masks.")
        else:
            print("Detection model (bbox + depth filtering).")

        yolo_detections = run_yolo_on_frames(frames_dir, yolo, args.conf)
        total_dets = sum(len(d) for d in yolo_detections)
        total_with_mask = sum(1 for fd in yolo_detections for d in fd if d.get("mask") is not None)
        print(f"Detected {total_dets} objects across {len(yolo_detections)} frames")
        if total_with_mask > 0:
            print(f"{total_with_mask}/{total_dets} have segmentation masks")

        # Free YOLO GPU memory
        del yolo
        torch.cuda.empty_cache()
        gc.collect()

        # ====== Step 3: MapAnything chunked inference ======
        write_status(status_file, "running", 0.10, "Loading MapAnything model...")

        print(f"\nRunning MapAnything (chunked: {args.chunk_size} frames/chunk)...")
        all_outputs = run_mapanything_chunked(
            frames_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            use_apache=args.apache,
            status_file=status_file,
        )

        # ====== Step 4: Align chunks ======
        write_status(status_file, "running", 0.85, "Aligning chunks...")

        if len(all_outputs) > 1:
            all_outputs = align_chunk_points(all_outputs, args.overlap)

        # ====== Step 5: Flatten all views with correct global frame index ======
        write_status(status_file, "running", 0.87, "Colorizing with YOLO...")

        # Build flat list of views in correct order
        flat_views = []
        for chunk_outputs, chunk_start in all_outputs:
            for i, view_data in enumerate(chunk_outputs):
                global_idx = chunk_start + i
                flat_views.append((global_idx, view_data))

        # Sort by global frame index
        flat_views.sort(key=lambda x: x[0])

        # ====== Step 6: Colorize with YOLO ======
        print(f"\nColorizing {len(flat_views)} views with YOLO (alpha={args.blend_alpha}, depth_filter={args.depth_ratio})...")

        colored_images, label_maps = colorize_images_with_yolo(
            flat_views, yolo_detections, yolo_model_names, orig_frame_sizes,
            blend_alpha=args.blend_alpha,
            depth_filter=True,
            depth_ratio=args.depth_ratio,
            erode_pixels=args.erode,
        )

        # ====== Step 7: Collect all 3D points ======
        write_status(status_file, "running", 0.90, "Collecting 3D points...")

        print("\nCollecting 3D points...")
        all_pts_npz = []
        all_pts_glb = []
        all_labels = []
        all_semantic_colors = []  # YOLO-blended colors
        all_original_colors = []  # Raw image RGB colors

        sem_pts = []  # for GLB export
        sem_imgs = []
        sem_masks = []

        for i, (global_idx, view_data) in enumerate(flat_views):
            mask = view_data["mask"]
            pts_npz = view_data["pts3d"]
            pts_flat = pts_npz[mask]
            pts_glb = npz_to_glb_coords(pts_flat)

            # Original colors: raw image pixels (uint8 0-255)
            orig_img = view_data["img"]  # Already uint8 0-255 from ensure_uint8_image
            if orig_img.ndim == 3:
                orig_colors = orig_img[mask]
            else:
                orig_colors = np.zeros((mask.sum(), 3), dtype=np.uint8)

            all_pts_npz.append(pts_flat)
            all_pts_glb.append(pts_glb)
            all_labels.append(label_maps[i][mask])
            all_semantic_colors.append(colored_images[i][mask])  # YOLO blended
            all_original_colors.append(orig_colors)              # Raw image

            # For GLB export
            sem_pts.append(pts_npz)
            sem_imgs.append(colored_images[i])
            sem_masks.append(mask)

        all_pts_npz = np.concatenate(all_pts_npz, axis=0)
        all_pts_glb = np.concatenate(all_pts_glb, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_semantic_colors = np.concatenate(all_semantic_colors, axis=0)
        all_original_colors = np.concatenate(all_original_colors, axis=0)
        
        # Use semantic colors for PLY/GLB export
        all_colors = all_semantic_colors

        # Filter NaN/Inf
        finite_mask = np.isfinite(all_pts_glb).all(axis=1)
        nan_count = int((~finite_mask).sum())
        if nan_count > 0:
            print(f"Filtered {nan_count} NaN/Inf points ({100*nan_count/len(all_pts_glb):.2f}%)")
            all_pts_npz = all_pts_npz[finite_mask]
            all_pts_glb = all_pts_glb[finite_mask]
            all_labels = all_labels[finite_mask]
            all_colors = all_colors[finite_mask]
            all_semantic_colors = all_semantic_colors[finite_mask]
            all_original_colors = all_original_colors[finite_mask]

        total_points = len(all_pts_glb)
        labeled_points = int((all_labels != NO_CLASS).sum())
        print(f"Total points: {total_points:,}")
        print(f"Labeled points: {labeled_points:,} ({100*labeled_points/total_points:.1f}%)")
        
        # Debug: color range check
        print(f"Original colors: dtype={all_original_colors.dtype}, min={all_original_colors.min()}, max={all_original_colors.max()}")
        print(f"Semantic colors: dtype={all_semantic_colors.dtype}, min={all_semantic_colors.min()}, max={all_semantic_colors.max()}")

        # ====== Step 8: Save results ======
        write_status(status_file, "running", 0.93, "Saving results...")

        print(f"\nSaving results to {args.output_dir}/")

        # 8a. PLY with labels (using trimesh)
        sem_ply = os.path.join(args.output_dir, "semantic_3d_map.ply")
        try:
            save_semantic_ply_with_labels(
                all_pts_glb, all_colors, all_labels, yolo_model_names, sem_ply
            )
        except Exception as e:
            print(f"PLY save failed: {e}")
            # Try simpler PLY export
            try:
                from trimesh import PointCloud
                colors_uint8 = np.clip(all_colors, 0, 255).astype(np.uint8)
                pc = PointCloud(all_pts_glb, colors_uint8)
                pc.export(sem_ply)
                print(f"  Fallback PLY saved: {sem_ply}")
            except Exception as e2:
                print(f"Fallback PLY also failed: {e2}")

        # 8b. GLB with trimesh (no rerun-sdk needed)
        sem_glb = os.path.join(args.output_dir, "semantic_3d_map.glb")
        try:
            from trimesh import PointCloud
            colors_uint8 = np.clip(all_colors, 0, 255).astype(np.uint8)
            pc = PointCloud(all_pts_glb, colors_uint8)
            pc.export(sem_glb)
            print(f"  Saved GLB: {sem_glb}")
        except Exception as e:
            print(f"GLB export failed: {e}")

        # Also try rerun-sdk GLB if available
        if predictions_to_glb is not None:
            try:
                predictions_sem = {
                    "world_points": np.stack(sem_pts),
                    "images": np.stack(sem_imgs),
                    "final_masks": np.stack(sem_masks),
                }
                sem_glb_rerun = os.path.join(args.output_dir, "semantic_3d_map_rerun.glb")
                scene_sem = predictions_to_glb(predictions_sem, as_mesh=True)
                scene_sem.export(sem_glb_rerun)
                print(f"  Saved rerun GLB: {sem_glb_rerun}")
            except Exception as e:
                print(f"Rerun GLB export failed: {e}")

        # 8c. NPZ (for Flask viewer fallback)
        det_path = os.path.join(args.output_dir, "detections.npz")
        np.savez(
            det_path,
            points=all_pts_glb,
            points_npz=all_pts_npz,
            labels=all_labels,
            colors=all_colors,
            original_colors=all_original_colors,
            semantic_colors=all_semantic_colors,
            coord_transform="npz_to_glb: y_glb=-y_npz, z_glb=-z_npz",
        )
        print(f"  Saved NPZ: {det_path}")

        # 8d. Binary viewer data (subsampled, fast to load in browser)
        # Format v3: numPoints(4B) + points(N*3*4B) + originalColors(N*3*4B) + semanticColors(N*3*4B) + labels(N*4B)
        MAX_VIEWER = 500000
        if total_points > MAX_VIEWER:
            idx = np.random.choice(total_points, MAX_VIEWER, replace=False)
            idx.sort()
        else:
            idx = np.arange(total_points)

        v_pts = all_pts_glb[idx].astype(np.float32)
        v_orig_colors = (all_original_colors[idx].astype(np.float32) / 255.0)  # 0-1 float
        v_sem_colors = (all_semantic_colors[idx].astype(np.float32) / 255.0)  # 0-1 float
        v_labels = all_labels[idx].astype(np.int32)

        viewer_path = os.path.join(args.output_dir, "viewer_data.bin")
        with open(viewer_path, 'wb') as f:
            # Header: magic + version + num_points
            f.write(b'V3PC')                              # 4 bytes: magic "V3PC"
            f.write(np.int32(3).tobytes())                 # 4 bytes: format version 3
            n = np.int32(len(idx))
            f.write(n.tobytes())                           # 4 bytes: num_points
            f.write(v_pts.tobytes())                       # N * 3 * 4 bytes: points
            f.write(v_orig_colors.tobytes())               # N * 3 * 4 bytes: original RGB
            f.write(v_sem_colors.tobytes())                # N * 3 * 4 bytes: semantic colors
            f.write(v_labels.tobytes())                    # N * 4 bytes: labels

        viewer_mb = os.path.getsize(viewer_path) / (1024 * 1024)
        print(f"  Saved viewer binary v3: {viewer_path} ({viewer_mb:.1f} MB, {len(idx):,} points)")

        # 8e. Metadata JSON (for Flask viewer)
        unique_classes = set()
        for dets in yolo_detections:
            for d in dets:
                unique_classes.add(d["class_name"])

        # Class statistics
        class_stats = {}
        unique_labels = np.unique(all_labels)
        for lbl in unique_labels:
            if lbl == NO_CLASS:
                name = "background"
            else:
                name = yolo_model_names.get(int(lbl), f"class_{lbl}")
            count = int(np.sum(all_labels == lbl))
            pct = 100.0 * count / total_points
            class_stats[name] = {"count": count, "percentage": round(pct, 1)}
            # Include color
            if name in CLASS_COLORS:
                class_stats[name]["color"] = CLASS_COLORS[name]
            elif name == "background":
                class_stats[name]["color"] = [128, 128, 128]
            else:
                class_stats[name]["color"] = DEFAULT_OBJECT_COLOR

        metadata = {
            "total_points": int(total_points),
            "labeled_points": int(labeled_points),
            "background_points": int(total_points - labeled_points),
            "num_frames": len(flat_views),
            "num_classes": len(unique_classes),
            "objects_detected": total_dets,
            "with_seg_masks": total_with_mask,
            "classes": sorted(unique_classes),
            "class_stats": class_stats,
            "yolo_model": args.yolo_model,
            "blend_alpha": args.blend_alpha,
            "depth_ratio": args.depth_ratio,
            "erode_pixels": args.erode,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
        }
        meta_path = os.path.join(args.output_dir, "map_metadata.json")
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  Saved metadata: {meta_path}")

        # ====== Cleanup limited frames dir ======
        limited_dir = os.path.join(args.output_dir, "_limited_frames")
        if os.path.exists(limited_dir):
            shutil.rmtree(limited_dir)

        # ====== Done ======
        elapsed = time.time() - t_start
        print(f"\n{'='*50}")
        print(f"DONE in {elapsed:.1f}s")
        print(f"Total points: {total_points:,}")
        print(f"Labeled: {labeled_points:,} ({100*labeled_points/total_points:.1f}%)")
        print(f"Classes: {', '.join(sorted(unique_classes))}")
        print(f"Output: {args.output_dir}/")
        print(f"{'='*50}")

        write_status(status_file, "done", 1.0,
                     f"Done! {total_points:,} points, {len(unique_classes)} classes",
                     extra={
                         "total_points": int(total_points),
                         "labeled_points": int(labeled_points),
                         "num_classes": len(unique_classes),
                         "classes": sorted(unique_classes),
                         "elapsed_seconds": round(elapsed, 1),
                     })

    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}"
        print(f"\n{'='*50}")
        print(f"FAILED: {error_msg}")
        traceback.print_exc()
        print(f"{'='*50}")
        write_status(status_file, "error", 0.0, error_msg)
        sys.exit(1)
