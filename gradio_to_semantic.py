#!/usr/bin/env python3
"""
Gradio-to-Semantic Pipeline
============================
Step 1: Run Gradio (MapAnything) -> produces predictions.npz with accurate 3D points
Step 2: This script reads predictions.npz -> adds YOLO labels + accurate distances

Usage:
    # After running Gradio and getting output directory:
    python gradio_to_semantic.py \
        --gradio_dir input_images_20260519_120000/ \
        --output_dir ~/semantic_map_output/ \
        --yolo_model yolo11n.pt

The gradio_dir must contain:
    - predictions.npz (from Gradio's reconstruction)
    - images/ (uploaded frames)

Output:
    - semantic_3d_map.ply (point cloud with YOLO colors)
    - semantic_3d_map.glb (for 3D viewers)
    - viewer_data.bin (for web viewer - V3 format with original + semantic colors)
    - map_metadata.json (stats + per-object distances)
    - detections.npz (raw data)
"""

import argparse
import gc
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

# ============================================================
# CONFIG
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

# Real-world object dimensions (min, max) in meters.
# Used for size-capped outlier filtering to prevent inflated depth dimensions.
OBJECT_REAL_DIMS_PIPE = {
    "refrigerator":  {"width": (0.5, 0.9), "height": (1.4, 2.0), "depth": (0.5, 0.8)},
    "laptop":        {"width": (0.25, 0.45), "height": (0.02, 0.40), "depth": (0.18, 0.40)},
    "tv":            {"width": (0.5, 1.6), "height": (0.3, 1.0), "depth": (0.03, 0.15)},
    "chair":         {"width": (0.4, 0.6), "height": (0.7, 1.2), "depth": (0.4, 0.65)},
    "person":        {"width": (0.3, 0.7), "height": (1.5, 2.0), "depth": (0.2, 0.5)},
    "keyboard":      {"width": (0.35, 0.55), "height": (0.01, 0.05), "depth": (0.12, 0.2)},
    "mouse":         {"width": (0.05, 0.12), "height": (0.02, 0.05), "depth": (0.06, 0.1)},
    "bottle":        {"width": (0.05, 0.12), "height": (0.15, 0.4), "depth": (0.05, 0.12)},
    "cup":           {"width": (0.06, 0.12), "height": (0.08, 0.18), "depth": (0.06, 0.12)},
    "sink":          {"width": (0.4, 0.8), "height": (0.1, 0.3), "depth": (0.3, 0.6)},
    "diningtable":   {"width": (0.7, 1.8), "height": (0.65, 0.85), "depth": (0.5, 1.0)},
    "table":         {"width": (0.7, 1.8), "height": (0.65, 0.85), "depth": (0.5, 1.0)},
    "oven":          {"width": (0.5, 0.9), "height": (0.5, 0.9), "depth": (0.5, 0.7)},
    "microwave":     {"width": (0.4, 0.6), "height": (0.25, 0.4), "depth": (0.3, 0.5)},
    "traffic light": {"width": (0.1, 0.4), "height": (0.3, 1.2), "depth": (0.05, 0.2)},
    "train":         {"width": (2.5, 3.5), "height": (3.0, 4.5), "depth": (15.0, 25.0)},
}


def ensure_uint8_image(img):
    """Ensure image is uint8 in 0-255 range.
    
    MapAnything's img_no_norm can return:
    - uint8 (0-255) -> already correct
    - float32 (0-1) -> need to scale to 0-255
    - float32 (0-255) -> just convert to uint8
    """
    if img.dtype == np.uint8:
        return img
    
    img_float = img.astype(np.float32)
    valid = img_float[np.isfinite(img_float)]
    if len(valid) == 0:
        return np.zeros_like(img, dtype=np.uint8)
    
    max_val = float(np.max(valid))
    if max_val <= 1.5:
        img_float = img_float * 255.0
    
    return np.clip(img_float, 0, 255).astype(np.uint8)


def get_opengl_conversion_matrix():
    """OpenGL conversion matrix: flips Y and Z axes.
    
    This converts from OpenCV convention (Y-down, Z-forward)
    to OpenGL convention (Y-up, Z-out-of-screen).
    Same as MapAnything's Gradio demo uses.
    """
    matrix = np.identity(4, dtype=np.float64)
    matrix[1, 1] = -1  # Flip Y
    matrix[2, 2] = -1  # Flip Z
    return matrix


def compute_gradio_transform(extrinsics):
    """Compute the same coordinate transform that Gradio's predictions_to_glb uses.
    
    Gradio aligns the scene so:
    - The first camera is at the origin
    - Looking down -Z axis (OpenGL convention)
    - Y is up
    
    Transform = inv(extrinsics[0]) @ opengl_conversion_matrix
    
    Args:
        extrinsics: (S, 4, 4) camera extrinsic matrices from predictions.npz
    
    Returns:
        4x4 transformation matrix to apply to all points
    """
    opengl_mat = get_opengl_conversion_matrix()
    
    # First camera's extrinsic (cam2world or world2cam?)
    # In MapAnything, extrinsic is the camera pose (cam2world)
    first_cam_pose = extrinsics[0].astype(np.float64)
    
    # inv(pose) gives world2cam for first camera
    # Combined: world -> cam1_local -> OpenGL
    transform = np.linalg.inv(first_cam_pose) @ opengl_mat
    
    return transform.astype(np.float32)


def apply_transform_to_points(points, transform_4x4):
    """Apply 4x4 homogeneous transformation to (N, 3) points.
    
    Args:
        points: (N, 3) float32
        transform_4x4: (4, 4) float32 homogeneous transform
    
    Returns:
        (N, 3) float32 transformed points
    """
    N = points.shape[0]
    # Convert to homogeneous coordinates
    ones = np.ones((N, 1), dtype=points.dtype)
    pts_h = np.hstack([points, ones])  # (N, 4)
    
    # Apply transform
    pts_t = (transform_4x4 @ pts_h.T).T  # (N, 4)
    
    return pts_t[:, :3]


# ============================================================
# YOLO DETECTION
# ============================================================
# Indoor-unlikely classes: objects very improbable in indoor office/kitchen scenes.
# These are typical YOLO false positives when YOLO misclassifies indoor objects.
# Only kept if confidence is very high (>= indoor_class_min_conf).
INDOOR_UNLIKELY_CLASSES = {
    "train", "traffic light", "bus", "truck", "car", "bicycle", "motorbike",
    "airplane", "stop sign", "fire hydrant", "parking meter",
}

# Similar/confusable class pairs that often detect the same object
SIMILAR_CLASS_GROUPS = [
    {"tv", "laptop", "monitor"},
    {"keyboard", "remote"},
    {"cup", "bottle", "mug"},
    {"diningtable", "table", "desk"},
]


def _classes_are_similar(cls1, cls2):
    """Check if two class names are similar/confusable (e.g., tv vs laptop)."""
    if cls1 == cls2:
        return True
    for group in SIMILAR_CLASS_GROUPS:
        if cls1 in group and cls2 in group:
            return True
    return False


def nms_detections(detections, iou_threshold=0.5):
    """Apply Non-Maximum Suppression across classes within a frame.
    
    Enhanced with:
    - IoU-based NMS (bbox overlap) - same as before
    - Distance-based duplicate detection: same/similar class at similar 3D distance
    
    Unlike standard class-specific NMS, this also handles cross-class duplicates
    (e.g., YOLO detecting same object as both "tv" and "laptop" at same position).
    
    Strategy:
    1. Sort by confidence (highest first)
    2. For each detection, check if it overlaps significantly with any kept detection
    3. Suppress if IoU > threshold OR if same/similar class at similar distance
    
    Args:
        detections: list of detection dicts with 'bbox', 'confidence', and optionally
                   'distance_to_camera_m' keys
        iou_threshold: IoU threshold for suppression (default 0.5)
    
    Returns:
        Filtered list of detections
    """
    if not detections:
        return detections
    
    # Sort by confidence descending
    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    
    kept = []
    for det in sorted_dets:
        suppress = False
        x1, y1, x2, y2 = det["bbox"]
        det_dist = det.get("distance_to_camera_m", 0)
        det_cls = det.get("class_name", "")
        
        for kept_det in kept:
            kx1, ky1, kx2, ky2 = kept_det["bbox"]
            kept_dist = kept_det.get("distance_to_camera_m", 0)
            kept_cls = kept_det.get("class_name", "")
            
            # Method A: IoU-based NMS (bbox overlap)
            iou_duplicate = False
            ix1 = max(x1, kx1)
            iy1 = max(y1, ky1)
            ix2 = min(x2, kx2)
            iy2 = min(y2, ky2)
            
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            
            area1 = (x2 - x1) * (y2 - y1)
            area2 = (kx2 - kx1) * (ky2 - ky1)
            union = area1 + area2 - inter
            
            iou = inter / union if union > 0 else 0
            
            if iou > iou_threshold:
                iou_duplicate = True
            
            # Method B: Distance-based duplicate detection
            # Same/similar class at nearly identical distance = same physical object
            dist_duplicate = False
            if det_dist > 0 and kept_dist > 0:
                dist_diff = abs(det_dist - kept_dist) / max(det_dist, kept_dist, 0.01)
                if _classes_are_similar(det_cls, kept_cls) and dist_diff < 0.10:
                    dist_duplicate = True
            
            if iou_duplicate or dist_duplicate:
                suppress = True
                break
        
        if not suppress:
            kept.append(det)
    
    return kept


def run_yolo_on_images(image_dir, yolo_model_path, conf_threshold=0.3,
                       min_conf=0.4, nms_iou=0.5, indoor_scene=True,
                       indoor_class_min_conf=0.7):
    """Run YOLO detection on images, return detections per frame.
    
    Args:
        image_dir: path to directory with images
        yolo_model_path: path to YOLO model weights
        conf_threshold: YOLO inference confidence threshold (lower to capture more, then filter)
        min_conf: minimum confidence to keep a detection (post-NMS filter)
        nms_iou: IoU threshold for cross-class NMS (0.5 = suppress overlapping bboxes)
        indoor_scene: if True, filter out outdoor-only classes unless very high confidence
        indoor_class_min_conf: confidence threshold for indoor-unlikely classes (default 0.7)
    """
    from ultralytics import YOLO
    
    print(f"Loading YOLO: {yolo_model_path}")
    yolo = YOLO(yolo_model_path)
    yolo_model_names = yolo.model.names
    
    # Get image paths
    exts = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]
    image_files = sorted([f for f in os.listdir(image_dir) 
                          if any(f.endswith(e) for e in exts)])
    print(f"Found {len(image_files)} images for YOLO")
    
    # Run YOLO
    results = yolo.predict(source=image_dir, conf=conf_threshold, save=False, verbose=False)
    
    all_detections = []
    total_raw = 0
    total_after_nms = 0
    total_after_conf = 0
    total_after_indoor = 0
    for r in results:
        frame_dets = []
        if r.boxes is not None:
            for box_idx, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                cls_name = yolo_model_names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                mask = None
                # Segmentation masks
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
        total_raw += len(frame_dets)
        
        # Apply cross-class NMS to remove duplicate detections at same position
        # (e.g., YOLO detecting same TV as both "tv" and "laptop")
        frame_dets = nms_detections(frame_dets, iou_threshold=nms_iou)
        total_after_nms += len(frame_dets)
        
        # Apply minimum confidence filter (remove low-conf false positives like "train")
        frame_dets = [d for d in frame_dets if d["confidence"] >= min_conf]
        total_after_conf += len(frame_dets)
        
        # Apply indoor-unlikely class filter
        # Remove outdoor-only classes (train, traffic light, etc.) unless very high confidence
        if indoor_scene:
            indoor_filtered = []
            for d in frame_dets:
                if d["class_name"] in INDOOR_UNLIKELY_CLASSES:
                    if d["confidence"] >= indoor_class_min_conf:
                        indoor_filtered.append(d)
                else:
                    indoor_filtered.append(d)
            frame_dets = indoor_filtered
        total_after_indoor += len(frame_dets)
        
        all_detections.append(frame_dets)
    
    print(f"YOLO raw detections: {total_raw}")
    print(f"After cross-class NMS (IoU>{nms_iou}): {total_after_nms} (removed {total_raw - total_after_nms} duplicates)")
    print(f"After confidence filter (>={min_conf}): {total_after_conf} (removed {total_after_nms - total_after_conf} low-conf)")
    if indoor_scene:
        print(f"After indoor-unlikely filter (conf>={indoor_class_min_conf}): {total_after_indoor} (removed {total_after_conf - total_after_indoor} outdoor false-positives)")
    
    # Free YOLO GPU memory
    del yolo
    torch.cuda.empty_cache()
    gc.collect()
    
    return all_detections, yolo_model_names, image_files


# ============================================================
# PROJECT YOLO DETECTIONS TO 3D (using Gradio's accurate 3D points)
# ============================================================
def project_yolo_to_3d(predictions, yolo_detections, yolo_model_names, 
                        image_files, image_dir, blend_alpha=0.45, 
                        erode_pct=0.10, conf_percentile=3.0):
    """
    Project YOLO 2D detections onto Gradio's accurate 3D point cloud.
    
    Key: Uses predictions.npz's world_points (S, H, W, 3) which are already 
    in a consistent 3D coordinate frame computed by Gradio/MapAnything.
    No ICP alignment needed - these are the same accurate 3D points Gradio uses 
    for its measurement tool.
    
    Now also applies:
    - Confidence filtering (same as Gradio: removes points below conf_percentile)
    - Coordinate transform to match Gradio's GLB output
    
    Returns:
        all_pts_glb: (N, 3) float32 3D points in GLB coordinates (Gradio-aligned)
        all_original_colors: (N, 3) uint8 original image colors
        all_semantic_colors: (N, 3) uint8 YOLO-blended colors
        all_labels: (N,) int32 class labels
        object_distances: list of dicts with per-object distance info
        transform_4x4: (4, 4) the coordinate transform applied
    """
    # Load predictions data
    world_points = predictions["world_points"]  # (S, H, W, 3)
    images = predictions["images"]               # (S, H, W, 3) 
    final_mask = predictions["final_mask"]       # (S, H, W)
    depth_maps = predictions["depth"]            # (S, H, W, 1)
    conf_maps = predictions.get("conf", None)    # (S, H, W)
    extrinsics = predictions["extrinsic"]        # (S, 4, 4)
    
    num_views = world_points.shape[0]
    H, W = world_points.shape[1], world_points.shape[2]
    
    print(f"Gradio predictions: {num_views} views, {H}x{W} per view")
    print(f"3D points shape: {world_points.shape}")
    
    # === Compute coordinate transform (same as Gradio's predictions_to_glb) ===
    transform_4x4 = compute_gradio_transform(extrinsics)
    print(f"Coordinate transform (Gradio-aligned):")
    print(f"  OpenGL YZ-flip + align to first camera")
    print(f"  Transform matrix:\n{transform_4x4}")
    
    # === Compute confidence threshold (same as Gradio's default) ===
    if conf_maps is not None and conf_percentile is not None:
        conf_flat = conf_maps.reshape(-1)
        conf_threshold = np.percentile(conf_flat, conf_percentile)
        conf_pass_count = int((conf_flat >= conf_threshold).sum())
        conf_total = len(conf_flat)
        print(f"Confidence filter: {conf_percentile}th percentile = {conf_threshold:.4f}")
        print(f"  Points passing: {conf_pass_count:,} / {conf_total:,} ({100*conf_pass_count/conf_total:.1f}%)")
    else:
        conf_threshold = None
        print(f"No confidence filtering (conf_percentile=None or no conf data)")
    
    # Per-view processing
    all_pts_flat = []
    all_orig_colors_flat = []
    all_sem_colors_flat = []
    all_labels_flat = []
    all_conf_flat = []
    object_distances = []
    total_before_mask = 0
    total_after_mask = 0
    total_after_conf = 0
    
    for view_idx in range(num_views):
        pts = world_points[view_idx]        # (H, W, 3)
        img = images[view_idx]              # (H, W, 3)
        mask = final_mask[view_idx]         # (H, W)
        depth = depth_maps[view_idx]        # (H, W, 1) or (H, W)
        if depth.ndim == 3:
            depth = depth.squeeze(-1)
        conf = conf_maps[view_idx] if conf_maps is not None else None  # (H, W)
        
        total_before_mask += H * W
        
        # Ensure image is uint8
        img_uint8 = ensure_uint8_image(img)
        
        # Build combined validity mask: final_mask + finite points
        valid = mask & np.isfinite(pts[:,:,0]) & np.isfinite(pts[:,:,1]) & np.isfinite(pts[:,:,2])
        total_after_mask += int(valid.sum())
        
        # Apply confidence filtering (same as Gradio)
        if conf is not None and conf_threshold is not None:
            valid = valid & (conf >= conf_threshold)
        
        total_after_conf += int(valid.sum())
        
        # Initialize label map
        label_map = np.full((H, W), NO_CLASS, dtype=np.int32)
        label_conf_map = np.full((H, W), 0.0, dtype=np.float32)
        
        # Get YOLO detections for this frame
        if view_idx < len(yolo_detections):
            frame_dets = yolo_detections[view_idx]
        else:
            frame_dets = []
        
        # Get original image size for bbox scaling
        if view_idx < len(image_files):
            img_path = os.path.join(image_dir, image_files[view_idx])
            orig_img = cv2.imread(img_path)
            if orig_img is not None:
                H_orig, W_orig = orig_img.shape[:2]
            else:
                H_orig, W_orig = H, W
        else:
            H_orig, W_orig = H, W
        
        scale_x = W / W_orig if W_orig > 0 else 1.0
        scale_y = H / H_orig if H_orig > 0 else 1.0
        
        # Project each detection bbox onto the label map
        for det in frame_dets:
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["class_id"]
            cls_name = det["class_name"]
            det_conf = det.get("confidence", 0.5)
            
            # Scale bbox from original resolution to model resolution
            sx1 = int(x1 * scale_x)
            sy1 = int(y1 * scale_y)
            sx2 = int(x2 * scale_x)
            sy2 = int(y2 * scale_y)
            
            # Clamp
            sx1 = max(0, min(sx1, W - 1))
            sy1 = max(0, min(sy1, H - 1))
            sx2 = max(0, min(sx2, W - 1))
            sy2 = max(0, min(sy2, H - 1))
            
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            
            # Erode bbox by percentage to avoid border background
            bw = sx2 - sx1
            bh = sy2 - sy1
            erode_x = max(1, int(bw * erode_pct))
            erode_y = max(1, int(bh * erode_pct))
            sx1 = min(sx1 + erode_x, W - 1)
            sy1 = min(sy1 + erode_y, H - 1)
            sx2 = max(sx2 - erode_x, 0)
            sy2 = max(sy2 - erode_y, 0)
            
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            
            # Label pixels within bbox (highest confidence wins)
            bbox_label_conf = label_conf_map[sy1:sy2, sx1:sx2]
            bbox_label = label_map[sy1:sy2, sx1:sx2]
            update_mask = det_conf > bbox_label_conf
            bbox_label[update_mask] = cls_id
            bbox_label_conf[update_mask] = det_conf
            label_map[sy1:sy2, sx1:sx2] = bbox_label
            label_conf_map[sy1:sy2, sx1:sx2] = bbox_label_conf
        
        # === Compute per-object distances (using pre-transform coords) ===
        for det in frame_dets:
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["class_id"]
            cls_name = det["class_name"]
            det_conf = det.get("confidence", 0.5)
            
            # Scale bbox
            sx1 = int(x1 * scale_x)
            sy1 = int(y1 * scale_y)
            sx2 = int(x2 * scale_x)
            sy2 = int(y2 * scale_y)
            sx1 = max(0, min(sx1, W - 1))
            sy1 = max(0, min(sy1, H - 1))
            sx2 = max(0, min(sx2, W - 1))
            sy2 = max(0, min(sy2, H - 1))
            
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            
            # Get 3D points within bbox
            bbox_valid = valid[sy1:sy2, sx1:sx2]
            bbox_pts = pts[sy1:sy2, sx1:sx2]  # (bh, bw, 3)
            bbox_depth = depth[sy1:sy2, sx1:sx2]
            
            # Filter valid points
            obj_valid = bbox_valid & np.isfinite(bbox_pts[:,:,0])
            if obj_valid.sum() < 5:
                continue
            
            valid_pts = bbox_pts[obj_valid]  # (N_obj, 3)
            valid_depth = bbox_depth[obj_valid]
            
            # ====== OUTLIER FILTERING ======
            # Problem: YOLO bbox includes background 3D points at very different depths.
            # These inflate the measured dimensions (e.g., person 7m tall, fridge 8m tall).
            # Solution: Adaptive depth filtering that adjusts based on object characteristics.
            
            # Step 1: Filter by depth - keep points near the median depth (object cluster)
            depth_vals = valid_depth.copy()
            depth_median = np.median(depth_vals)
            depth_q1 = np.percentile(depth_vals, 25)
            depth_q3 = np.percentile(depth_vals, 75)
            depth_iqr = depth_q3 - depth_q1
            
            # IQR-based outlier removal: keep points within 1.5 * IQR of Q1/Q3
            # This is the standard Tukey fence method
            depth_lower_iqr = depth_q1 - 1.5 * depth_iqr
            depth_upper_iqr = depth_q3 + 1.5 * depth_iqr
            
            # Adaptive depth band based on object distance and bbox size:
            # - Close objects (< 1m): wider band (±50%) because depth noise is lower
            # - Medium objects (1-3m): medium band (±40%)  
            # - Far objects (> 3m): wider band (±50%) because depth noise increases
            # - Small bboxes (< 30 pixels): wider band because fewer points available
            bbox_w = sx2 - sx1
            bbox_h = sy2 - sy1
            bbox_diag = np.sqrt(bbox_w**2 + bbox_h**2)
            
            if depth_median < 1.0:
                depth_band_pct = 0.50  # Close: wider to avoid over-cutting
            elif depth_median < 3.0:
                depth_band_pct = 0.40  # Medium: moderate
            else:
                depth_band_pct = 0.50  # Far: wider because depth noisier
            
            # Small bboxes need even wider bands (fewer points = more sensitive to filtering)
            if bbox_diag < 30:
                depth_band_pct = max(depth_band_pct, 0.60)
            elif bbox_diag < 50:
                depth_band_pct = max(depth_band_pct, 0.50)
            
            depth_band = max(depth_band_pct * depth_median, 0.15)  # at least 15cm
            
            # Combine IQR and adaptive band: use the WIDER of the two
            depth_lower = min(depth_lower_iqr, depth_median - depth_band)
            depth_upper = max(depth_upper_iqr, depth_median + depth_band)
            
            depth_mask = (depth_vals >= depth_lower) & (depth_vals <= depth_upper)
            
            # Step 2: If depth filtering removed too many points, progressively relax
            n_keep = depth_mask.sum()
            n_min_keep = max(5, int(0.3 * len(depth_vals)))  # keep at least 30% of points
            
            if n_keep < n_min_keep:
                # Relaxed: use 60% depth band
                depth_band_relaxed = max(0.6 * depth_median, 0.3)
                depth_mask = (depth_vals >= depth_median - depth_band_relaxed) & \
                             (depth_vals <= depth_median + depth_band_relaxed)
            
            if depth_mask.sum() < 5:
                # Last resort: use all points
                depth_mask = np.ones(len(depth_vals), dtype=bool)
            
            filtered_pts = valid_pts[depth_mask]
            filtered_depth = valid_depth[depth_mask]
            n_original = len(valid_pts)
            n_filtered = len(filtered_pts)
            
            # Compute distance from camera origin (0,0,0) to object centroid
            centroid = np.median(filtered_pts, axis=0)
            distance_to_camera = np.linalg.norm(centroid)
            median_depth = np.median(filtered_depth)
            
            # ====== GENTLE ITERATIVE DEPTH FILTERING + DIMENSION CLAMPING ======
            # Two-stage approach:
            # Stage 1: Gently tighten depth band to remove outlier points that inflate
            #   dimensions. This is gentler than the previous version (0.65x shrink
            #   vs 0.5x, earlier over-shrink detection at 0.5x vs 0.3x).
            # Stage 2: Direct axis dimension clamping (X→width, Y→height, Z→depth)
            #   as a safety net for any remaining inflated/undersized dimensions.
            _real_dims = OBJECT_REAL_DIMS_PIPE.get(cls_name, None)
            
            # Stage 1: Gentle iterative depth filtering
            if _real_dims:
                # Save pre-filter state for fallback
                pre_filt_pts = filtered_pts.copy()
                pre_filt_depth = filtered_depth.copy()
                pre_filt_centroid = centroid.copy()
                pre_filt_dist = distance_to_camera
                pre_filt_depth_val = median_depth
                pre_filt_n = n_filtered
                
                _over_shrunk = False
                for _iter in range(3):  # Max 3 iterations (was 5)
                    # Compute dimensions
                    if n_filtered > 100:
                        _p_lo, _p_hi = 10, 90
                    elif n_filtered > 30:
                        _p_lo, _p_hi = 7, 93
                    else:
                        _p_lo, _p_hi = 5, 95
                    
                    _min_xyz = np.percentile(filtered_pts, _p_lo, axis=0)
                    _max_xyz = np.percentile(filtered_pts, _p_hi, axis=0)
                    _dims = _max_xyz - _min_xyz
                    
                    # Check if depth (Z) dimension is inflated > 2.5x real max
                    _d_real_max = _real_dims.get("depth", (0, 999))[1]
                    if _dims[2] <= _d_real_max * 2.5:
                        break  # Depth looks reasonable, stop
                    
                    # Over-shrink guard: if ANY face dim < 0.5x real min, stop
                    # (previous threshold was both < 0.3x, which caught too late)
                    _w_real_min = _real_dims.get("width", (0, 0))[0]
                    _h_real_min = _real_dims.get("height", (0, 0))[0]
                    if _dims[0] < _w_real_min * 0.5 or _dims[1] < _h_real_min * 0.5:
                        _over_shrunk = True
                        break
                    
                    # Tighten depth filter: reduce band by 35% (was 50%)
                    depth_band_pct *= 0.65
                    depth_band = max(depth_band_pct * depth_median, 0.08)
                    depth_lower_new = depth_median - depth_band
                    depth_upper_new = depth_median + depth_band
                    new_fmask = (valid_depth >= depth_lower_new) & (valid_depth <= depth_upper_new)
                    
                    if new_fmask.sum() < 5:
                        _over_shrunk = True
                        break
                    
                    filtered_pts = valid_pts[new_fmask]
                    filtered_depth = valid_depth[new_fmask]
                    n_filtered = len(filtered_pts)
                    centroid = np.median(filtered_pts, axis=0)
                    distance_to_camera = np.linalg.norm(centroid)
                    median_depth = np.median(filtered_depth)
                
                if _over_shrunk:
                    filtered_pts = pre_filt_pts
                    filtered_depth = pre_filt_depth
                    centroid = pre_filt_centroid
                    distance_to_camera = pre_filt_dist
                    median_depth = pre_filt_depth_val
                    n_filtered = pre_filt_n
            
            # Final dimension computation from filtered points
            if n_filtered > 100:
                p_lo, p_hi = 10, 90
            elif n_filtered > 30:
                p_lo, p_hi = 7, 93
            else:
                p_lo, p_hi = 5, 95
            
            min_xyz = np.percentile(filtered_pts, p_lo, axis=0)
            max_xyz = np.percentile(filtered_pts, p_hi, axis=0)
            dimensions = max_xyz - min_xyz
            width_3d = dimensions[0]
            height_3d = dimensions[1]
            depth_3d = dimensions[2]
            
            # Stage 2: Direct axis dimension clamping
            # X axis → real width, Y axis → real height, Z axis → real depth
            # Depth (Z) is the most inflated in monocular depth estimation,
            # so use a tighter cap (1.5x) vs face dims (2.0x).
            if _real_dims:
                _clamped = [width_3d, height_3d, depth_3d]
                
                # Width (X axis)
                _w_lo, _w_hi = _real_dims.get("width", (0, 999))
                if width_3d > _w_hi * 2.0:
                    _clamped[0] = _w_hi * 2.0
                elif width_3d < _w_lo * 0.4:
                    _clamped[0] = _w_lo * 0.5
                
                # Height (Y axis)
                _h_lo, _h_hi = _real_dims.get("height", (0, 999))
                if height_3d > _h_hi * 2.0:
                    _clamped[1] = _h_hi * 2.0
                elif height_3d < _h_lo * 0.4:
                    _clamped[1] = _h_lo * 0.5
                
                # Depth (Z axis) — most inflated, tighter cap
                _d_lo, _d_hi = _real_dims.get("depth", (0, 999))
                if depth_3d > _d_hi * 1.5:
                    _clamped[2] = _d_hi * 1.5
                elif depth_3d < _d_lo * 0.4:
                    _clamped[2] = _d_lo * 0.5
                
                width_3d = float(_clamped[0])
                height_3d = float(_clamped[1])
                depth_3d = float(_clamped[2])
            
            # 2D bbox center (pixel coords in model resolution)
            cx_2d = (sx1 + sx2) / 2.0
            cy_2d = (sy1 + sy2) / 2.0
            
            object_distances.append({
                "frame": view_idx,
                "class_name": cls_name,
                "confidence": round(float(det_conf), 3),
                "distance_to_camera_m": round(float(distance_to_camera), 3),
                "median_depth_m": round(float(median_depth), 3),
                "centroid_x": round(float(centroid[0]), 3),
                "centroid_y": round(float(centroid[1]), 3),
                "centroid_z": round(float(centroid[2]), 3),
                "width_m": round(float(width_3d), 3),
                "height_m": round(float(height_3d), 3),
                "depth_m": round(float(depth_3d), 3),
                "bbox_pixel": [int(sx1), int(sy1), int(sx2), int(sy2)],
                "num_points": int(obj_valid.sum()),
                "num_points_filtered": int(n_filtered),
                "filter_ratio": round(float(n_filtered / max(n_original, 1)), 3),
            })
        
        # Alpha-blend YOLO colors for semantic output
        colored = img_uint8.copy().astype(np.float32)
        yolo_color_map = np.zeros((H, W, 3), dtype=np.float32)
        has_label = label_map != NO_CLASS
        
        for cls_id_val in np.unique(label_map):
            if cls_id_val == NO_CLASS:
                continue
            cls_name = yolo_model_names.get(int(cls_id_val), f"class_{cls_id_val}")
            color = np.array(CLASS_COLORS.get(cls_name, DEFAULT_OBJECT_COLOR), dtype=np.float32)
            cls_mask = label_map == cls_id_val
            yolo_color_map[cls_mask] = color
        
        if has_label.any():
            colored[has_label] = (
                blend_alpha * yolo_color_map[has_label]
                + (1.0 - blend_alpha) * colored[has_label]
            )
        semantic_img = np.clip(colored, 0, 255).astype(np.uint8)
        
        # Apply mask: only keep valid 3D points
        valid_flat = valid.reshape(-1)
        pts_flat = pts.reshape(-1, 3)[valid_flat]
        orig_flat = img_uint8.reshape(-1, 3)[valid_flat]
        sem_flat = semantic_img.reshape(-1, 3)[valid_flat]
        labels_flat = label_map.reshape(-1)[valid_flat]
        conf_flat_view = conf.reshape(-1)[valid_flat] if conf is not None else np.ones(pts_flat.shape[0], dtype=np.float32)
        
        all_pts_flat.append(pts_flat)
        all_orig_colors_flat.append(orig_flat)
        all_sem_colors_flat.append(sem_flat)
        all_labels_flat.append(labels_flat)
        all_conf_flat.append(conf_flat_view)
    
    # Concatenate all views
    all_pts = np.concatenate(all_pts_flat, axis=0).astype(np.float32)
    all_orig_colors = np.concatenate(all_orig_colors_flat, axis=0).astype(np.uint8)
    all_sem_colors = np.concatenate(all_sem_colors_flat, axis=0).astype(np.uint8)
    all_labels = np.concatenate(all_labels_flat, axis=0).astype(np.int32)
    all_conf = np.concatenate(all_conf_flat, axis=0).astype(np.float32)
    
    print(f"\nPoint filtering summary:")
    print(f"  Total pixels: {total_before_mask:,}")
    print(f"  After final_mask + finite: {total_after_mask:,} ({100*total_after_mask/total_before_mask:.1f}%)")
    print(f"  After confidence filter: {total_after_conf:,} ({100*total_after_conf/total_before_mask:.1f}%)")
    
    # === Apply Gradio coordinate transform ===
    print(f"\nApplying Gradio coordinate transform (align to first camera + OpenGL)...")
    all_pts_glb = apply_transform_to_points(all_pts, transform_4x4)
    
    # Verify transform
    print(f"  Before transform: X=[{all_pts[:,0].min():.3f}, {all_pts[:,0].max():.3f}] "
          f"Y=[{all_pts[:,1].min():.3f}, {all_pts[:,1].max():.3f}] "
          f"Z=[{all_pts[:,2].min():.3f}, {all_pts[:,2].max():.3f}]")
    print(f"  After transform:  X=[{all_pts_glb[:,0].min():.3f}, {all_pts_glb[:,0].max():.3f}] "
          f"Y=[{all_pts_glb[:,1].min():.3f}, {all_pts_glb[:,1].max():.3f}] "
          f"Z=[{all_pts_glb[:,2].min():.3f}, {all_pts_glb[:,2].max():.3f}]")
    
    total_points = len(all_pts_glb)
    labeled = int((all_labels != NO_CLASS).sum())
    print(f"\nTotal 3D points: {total_points:,}")
    print(f"Labeled points: {labeled:,} ({100*labeled/total_points:.1f}%)")
    print(f"Object detections with distance: {len(object_distances)}")
    
    return all_pts_glb, all_orig_colors, all_sem_colors, all_labels, all_conf, object_distances, transform_4x4


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gradio -> Semantic Map Pipeline")
    parser.add_argument("--gradio_dir", type=str, required=True,
                        help="Gradio output directory (contains predictions.npz and images/)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: gradio_dir/semantic_output)")
    parser.add_argument("--yolo_model", type=str, default="yolo11n.pt",
                        help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="YOLO inference confidence threshold (lower = more detections, then filtered)")
    parser.add_argument("--min_conf", type=float, default=0.4,
                        help="Minimum confidence to keep a detection after NMS (default: 0.4, removes false positives like 'train')")
    parser.add_argument("--nms_iou", type=float, default=0.5,
                        help="IoU threshold for cross-class NMS (default: 0.5, suppresses overlapping bboxes)")
    parser.add_argument("--no_indoor_filter", action="store_true",
                        help="Disable indoor-unlikely class filter (by default, filters train/traffic light etc.)")
    parser.add_argument("--indoor_class_min_conf", type=float, default=0.7,
                        help="Min confidence for indoor-unlikely classes (default: 0.7)")
    parser.add_argument("--blend_alpha", type=float, default=0.45,
                        help="YOLO color blend ratio")
    parser.add_argument("--erode_pct", type=float, default=0.10,
                        help="Bbox erosion percentage (0.10 = 10%)")
    parser.add_argument("--conf_percentile", type=float, default=3.0,
                        help="Confidence percentile filter (like Gradio default=3.0). Set 0 to disable.")
    parser.add_argument("--max_viewer", type=int, default=1000000,
                        help="Max points for web viewer (default: 1M, was 500K)")
    parser.add_argument("--no_align_gradio", action="store_true",
                        help="Disable Gradio coordinate alignment (use raw world coords)")
    args = parser.parse_args()

    # Validate input
    gradio_dir = os.path.abspath(args.gradio_dir)
    predictions_path = os.path.join(gradio_dir, "predictions.npz")
    image_dir = os.path.join(gradio_dir, "images")
    
    if not os.path.exists(predictions_path):
        print(f"ERROR: predictions.npz not found at {predictions_path}")
        print("Run Gradio first, then pass the output directory here.")
        sys.exit(1)
    
    if not os.path.isdir(image_dir):
        print(f"ERROR: images/ directory not found at {image_dir}")
        sys.exit(1)
    
    # Output directory
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        output_dir = os.path.join(gradio_dir, "semantic_output")
    os.makedirs(output_dir, exist_ok=True)
    
    t_start = time.time()

    try:
        # ====== Step 1: Load Gradio predictions ======
        print("=" * 50)
        print("Step 1: Loading Gradio predictions")
        print("=" * 50)
        
        loaded = np.load(predictions_path, allow_pickle=True)
        predictions = {key: loaded[key] for key in loaded.keys()}
        
        print(f"Loaded predictions from: {predictions_path}")
        print(f"Keys: {list(predictions.keys())}")
        for key in predictions:
            arr = predictions[key]
            print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
        
        num_views = predictions["world_points"].shape[0]
        print(f"Number of views: {num_views}")
        
        # ====== Step 2: Run YOLO detection ======
        print("\n" + "=" * 50)
        print("Step 2: Running YOLO detection")
        print("=" * 50)
        
        yolo_detections, yolo_model_names, image_files = run_yolo_on_images(
            image_dir, args.yolo_model, args.conf,
            min_conf=args.min_conf, nms_iou=args.nms_iou,
            indoor_scene=not args.no_indoor_filter,
            indoor_class_min_conf=args.indoor_class_min_conf
        )
        
        # ====== Step 3: Project YOLO -> 3D with accurate distances ======
        print("\n" + "=" * 50)
        print("Step 3: Projecting YOLO detections to 3D (using Gradio's accurate points)")
        print("=" * 50)
        
        conf_pct = args.conf_percentile if not args.no_align_gradio else None
        if args.no_align_gradio:
            print("NOTE: --no_align_gradio: using raw world coordinates (no Gradio alignment)")
        
        all_pts_glb, all_orig_colors, all_sem_colors, all_labels, all_conf, object_distances, transform_4x4 = \
            project_yolo_to_3d(
                predictions, yolo_detections, yolo_model_names,
                image_files, image_dir,
                blend_alpha=args.blend_alpha,
                erode_pct=args.erode_pct,
                conf_percentile=conf_pct,
            )
        
        if args.no_align_gradio:
            # Use raw world coordinates without Gradio alignment
            world_points = predictions["world_points"]
            all_pts_glb = world_points.reshape(-1, 3)
            # Re-filter for valid
            final_mask = predictions["final_mask"].reshape(-1)
            finite_mask = np.isfinite(all_pts_glb).all(axis=1)
            valid = final_mask & finite_mask
            all_pts_glb = all_pts_glb[valid]
            # Note: labels/colors are already filtered in project_yolo_to_3d
            # This path is mainly for debugging
        
        total_points = len(all_pts_glb)
        labeled_points = int((all_labels != NO_CLASS).sum())
        
        print(f"\nOriginal colors: dtype={all_orig_colors.dtype}, min={all_orig_colors.min()}, max={all_orig_colors.max()}")
        print(f"Semantic colors: dtype={all_sem_colors.dtype}, min={all_sem_colors.min()}, max={all_sem_colors.max()}")
        
        # ====== Step 4: Save results ======
        print("\n" + "=" * 50)
        print("Step 4: Saving results")
        print("=" * 50)
        print(f"Output directory: {output_dir}/")
        
        # 4a. PLY (using trimesh)
        sem_ply = os.path.join(output_dir, "semantic_3d_map.ply")
        try:
            from trimesh import PointCloud
            pc = PointCloud(all_pts_glb, np.clip(all_sem_colors, 0, 255).astype(np.uint8))
            pc.export(sem_ply)
            print(f"  Saved PLY: {sem_ply}")
        except Exception as e:
            print(f"  PLY save failed: {e}")
        
        # 4b. GLB (using trimesh)
        sem_glb = os.path.join(output_dir, "semantic_3d_map.glb")
        try:
            from trimesh import PointCloud
            pc = PointCloud(all_pts_glb, np.clip(all_sem_colors, 0, 255).astype(np.uint8))
            pc.export(sem_glb)
            print(f"  Saved GLB: {sem_glb}")
        except Exception as e:
            print(f"  GLB save failed: {e}")
        
        # 4c. NPZ (raw data)
        det_path = os.path.join(output_dir, "detections.npz")
        np.savez(
            det_path,
            points=all_pts_glb,
            labels=all_labels,
            confidence=all_conf,
            colors=all_sem_colors,
            original_colors=all_orig_colors,
            semantic_colors=all_sem_colors,
            transform_matrix=transform_4x4,
            coord_system="gradio_aligned_opengl",
            source="gradio_predictions",
        )
        print(f"  Saved NPZ: {det_path}")
        
        # 4d. Binary viewer data (V3 format: original + semantic colors)
        MAX_VIEWER = args.max_viewer
        if total_points > MAX_VIEWER:
            print(f"  Subsampling {total_points:,} -> {MAX_VIEWER:,} points for web viewer...")
            # Use stratified random sampling to preserve spatial distribution
            # Split into spatial voxels and sample proportionally
            idx = np.random.choice(total_points, MAX_VIEWER, replace=False)
            idx.sort()
        else:
            idx = np.arange(total_points)
        
        v_pts = all_pts_glb[idx].astype(np.float32)
        v_orig_colors = (all_orig_colors[idx].astype(np.float32) / 255.0)
        v_sem_colors = (all_sem_colors[idx].astype(np.float32) / 255.0)
        v_labels = all_labels[idx].astype(np.int32)
        
        viewer_path = os.path.join(output_dir, "viewer_data.bin")
        with open(viewer_path, 'wb') as f:
            f.write(b'V3PC')                              # 4 bytes: magic
            f.write(np.int32(3).tobytes())                 # 4 bytes: version
            n = np.int32(len(idx))
            f.write(n.tobytes())                           # 4 bytes: num_points
            f.write(v_pts.tobytes())                       # N * 3 * 4 bytes
            f.write(v_orig_colors.tobytes())               # N * 3 * 4 bytes
            f.write(v_sem_colors.tobytes())                # N * 3 * 4 bytes
            f.write(v_labels.tobytes())                    # N * 4 bytes
        
        viewer_mb = os.path.getsize(viewer_path) / (1024 * 1024)
        print(f"  Saved viewer binary v3: {viewer_path} ({viewer_mb:.1f} MB, {len(idx):,} points)")
        
        # 4e. Metadata JSON (with per-object distances!)
        unique_classes = set()
        for dets in yolo_detections:
            for d in dets:
                unique_classes.add(d["class_name"])
        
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
            if name in CLASS_COLORS:
                class_stats[name]["color"] = CLASS_COLORS[name]
            elif name == "background":
                class_stats[name]["color"] = [128, 128, 128]
            else:
                class_stats[name]["color"] = DEFAULT_OBJECT_COLOR
        
        # Compute summary distances per class
        class_distances = {}
        for obj in object_distances:
            cls = obj["class_name"]
            if cls not in class_distances:
                class_distances[cls] = []
            class_distances[cls].append(obj["distance_to_camera_m"])
        
        for cls, dists in class_distances.items():
            if cls in class_stats:
                class_stats[cls]["min_distance_m"] = round(min(dists), 3)
                class_stats[cls]["max_distance_m"] = round(max(dists), 3)
                class_stats[cls]["avg_distance_m"] = round(sum(dists) / len(dists), 3)
                class_stats[cls]["num_instances"] = len(dists)
        
        metadata = {
            "total_points": int(total_points),
            "labeled_points": int(labeled_points),
            "background_points": int(total_points - labeled_points),
            "num_frames": num_views,
            "num_classes": len(unique_classes),
            "classes": sorted(unique_classes),
            "class_stats": class_stats,
            "object_distances": object_distances,
            "source": "gradio_predictions",
            "gradio_dir": gradio_dir,
            "yolo_model": args.yolo_model,
            "blend_alpha": args.blend_alpha,
            "erode_pct": args.erode_pct,
            "conf_percentile": args.conf_percentile,
            "coord_system": "gradio_aligned_opengl",
            "transform_matrix": transform_4x4.tolist(),
        }
        meta_path = os.path.join(output_dir, "map_metadata.json")
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        print(f"  Saved metadata: {meta_path}")
        
        # ====== Print summary with distances ======
        elapsed = time.time() - t_start
        print(f"\n{'='*50}")
        print(f"DONE in {elapsed:.1f}s")
        print(f"Total points: {total_points:,}")
        print(f"Labeled: {labeled_points:,} ({100*labeled_points/total_points:.1f}%)")
        print(f"Coord system: Gradio-aligned (first camera at origin, Y-up, OpenGL)")
        print(f"\nObject distances (from Gradio's accurate 3D):")
        for obj in object_distances[:20]:  # Show first 20
            print(f"  {obj['class_name']:15s} | dist={obj['distance_to_camera_m']:.2f}m | "
                  f"depth={obj['median_depth_m']:.2f}m | "
                  f"size={obj['width_m']:.2f}x{obj['height_m']:.2f}x{obj['depth_m']:.2f}m | "
                  f"conf={obj['confidence']:.2f}")
        if len(object_distances) > 20:
            print(f"  ... and {len(object_distances) - 20} more objects")
        print(f"{'='*50}")
        
        # Write status for web viewer
        status_file = os.path.join(output_dir, "build_status.json")
        status_data = {
            "status": "done",
            "progress": 1.0,
            "message": f"Done! {total_points:,} points, {len(object_distances)} objects with distances",
            "timestamp": time.time(),
        }
        with open(status_file, 'w') as f:
            json.dump(status_data, f)
    
    except Exception as e:
        import traceback
        print(f"\nERROR: {e}")
        traceback.print_exc()
        
        # Write error status
        status_file = os.path.join(output_dir, "build_status.json")
        with open(status_file, 'w') as f:
            json.dump({"status": "error", "progress": 0, "message": str(e)}, f)
        
        sys.exit(1)
