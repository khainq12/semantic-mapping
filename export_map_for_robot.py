#!/usr/bin/env python3
"""
============================================================
  EXPORT SEMANTIC MAP FOR ROBOT NAVIGATION (Distributed) V2
============================================================
Self-contained version - no external imports needed.
Includes cluster_objects, load_yolo_names, CLASS_COLORS inline.

Chay tren Machine A (co GPU).

Usage:
    # Full pipeline (co odom alignment):
    python export_map_for_robot_v2.py \\
        --detections ~/semantic_map_output/detections.npz \\
        --odom ~/map-anything/capture_data/odom_tum.txt \\
        --predictions /home/avis/map-anything/input_images_20260520_112038_002740/predictions.npz \\
        --metadata ~/map-anything/capture_data/metadata.json \\
        --output robot_nav_map.json

    # Without odom (manual heading):
    python export_map_for_robot_v2.py \\
        --detections ~/semantic_map_output/detections.npz \\
        --initial_heading 0 \\
        --output robot_nav_map.json
"""

import argparse
import json
import os
import math
import numpy as np
from collections import defaultdict


# ============================================================
# CLASS COLORS (from YOLO)
# ============================================================
CLASS_COLORS = {
    "person": [255, 0, 0], "car": [0, 255, 0], "truck": [0, 200, 0],
    "bus": [0, 150, 0], "bicycle": [0, 0, 255], "motorbike": [0, 50, 200],
    "chair": [255, 255, 0], "diningtable": [200, 200, 0], "table": [200, 200, 0],
    "couch": [150, 150, 0], "tv": [255, 0, 255], "laptop": [200, 0, 200],
    "cell phone": [150, 0, 150], "phone": [150, 0, 150], "bottle": [0, 255, 255],
    "cup": [0, 200, 200], "dog": [255, 128, 0], "cat": [200, 100, 0],
    "refrigerator": [128, 0, 255], "keyboard": [255, 165, 0], "mouse": [0, 128, 128],
    "sink": [64, 224, 208], "handbag": [255, 192, 203], "traffic light": [255, 215, 0],
    "train": [165, 42, 42], "potted plant": [34, 139, 34], "oven": [200, 100, 50],
    "microwave": [180, 80, 40], "clock": [100, 100, 200], "vase": [200, 150, 100],
    "book": [180, 120, 60], "umbrella": [80, 120, 200], "backpack": [200, 80, 80],
    "sports ball": [220, 180, 60],
}
NO_CLASS = -1


# ============================================================
# YOLO NAMES
# ============================================================
def load_yolo_names(model_path="yolo11n.pt"):
    """Load YOLO class names tu model."""
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        return model.model.names
    except Exception as e:
        print(f"  Cannot load YOLO names: {e}")
        return {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
            5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
            10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
            14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
            20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
            25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
            30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
            34: "baseball bat", 35: "baseball glove", 36: "skateboard", 37: "surfboard",
            38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup",
            42: "fork", 43: "knife", 44: "spoon", 45: "bowl", 46: "banana",
            47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot",
            52: "hot dog", 53: "pizza", 54: "donut", 55: "cake", 56: "chair",
            57: "couch", 58: "potted plant", 59: "bed", 60: "dining table",
            61: "toilet", 62: "tv", 63: "laptop", 64: "mouse", 65: "remote",
            66: "keyboard", 67: "cell phone", 68: "microwave", 69: "oven",
            70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
            74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear",
            78: "hair drier", 79: "toothbrush",
        }


# ============================================================
# OUTLIER REMOVAL
# ============================================================
def remove_outliers_iqr(points, iqr_factor=1.5):
    """Loai outlier dung IQR method tren moi axis."""
    if len(points) < 10:
        return np.ones(len(points), dtype=bool)
    mask = np.ones(len(points), dtype=bool)
    for axis in range(3):
        q1 = np.percentile(points[:, axis], 25)
        q3 = np.percentile(points[:, axis], 75)
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        mask &= (points[:, axis] >= lower) & (points[:, axis] <= upper)
    return mask


# ============================================================
# FAST CLUSTERING
# ============================================================
def _fast_cluster(points, eps=0.3, min_samples=5):
    """FAST grid-based clustering."""
    n = len(points)
    if n == 0:
        return np.array([])
    if n < 100:
        return np.zeros(n, dtype=int)

    finite_mask = np.isfinite(points).all(axis=1)
    if not finite_mask.all():
        result = np.full(n, -1, dtype=int)
        valid_points = points[finite_mask]
        valid_indices = np.where(finite_mask)[0]
        valid_clusters = _fast_cluster(valid_points, eps, min_samples)
        result[valid_indices] = valid_clusters
        return result

    grid_coords = np.floor(points / eps).astype(np.int64)

    cell_points = defaultdict(list)
    for i in range(n):
        cell_key = (int(grid_coords[i, 0]), int(grid_coords[i, 1]), int(grid_coords[i, 2]))
        cell_points[cell_key].append(i)

    valid_cells = {k: v for k, v in cell_points.items() if len(v) >= min_samples}
    if not valid_cells:
        valid_cells = {k: v for k, v in cell_points.items() if len(v) >= 2}
    if not valid_cells:
        return np.full(n, 0, dtype=int)

    cluster_labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    for cell_key, point_indices in valid_cells.items():
        neighbor_clusters = set()
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    neighbor_key = (cell_key[0]+dx, cell_key[1]+dy, cell_key[2]+dz)
                    if neighbor_key in valid_cells:
                        for pi in valid_cells[neighbor_key]:
                            if pi >= 0 and pi < n and cluster_labels[pi] != -1:
                                neighbor_clusters.add(cluster_labels[pi])

        if neighbor_clusters:
            assigned_cluster = min(neighbor_clusters)
            for nc in neighbor_clusters:
                if nc != assigned_cluster:
                    cluster_labels[cluster_labels == nc] = assigned_cluster
        else:
            assigned_cluster = cluster_id
            cluster_id += 1

        for pi in point_indices:
            cluster_labels[pi] = assigned_cluster

    return cluster_labels


# ============================================================
# CLUSTER OBJECTS
# ============================================================
def cluster_objects(points, labels, yolo_names, min_points=50, subsample_size=10000,
                   outlier_removal=True, iqr_factor=1.5):
    """Cluster 3D points theo class label -> tim vi tri tam va kich thuoc moi vat the."""
    valid_mask = np.isfinite(points).all(axis=1)
    nan_count = int((~valid_mask).sum())
    if nan_count > 0:
        print(f"   WARNING: {nan_count} NaN/Inf points removed")
        points = points[valid_mask]
        labels = labels[valid_mask]

    objects = []
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != NO_CLASS]

    for label in unique_labels:
        mask = labels == label
        cls_points = points[mask]

        if len(cls_points) < min_points:
            continue

        class_name = yolo_names.get(int(label), f"class_{label}")

        if outlier_removal and len(cls_points) > 20:
            inlier_mask = remove_outliers_iqr(cls_points, iqr_factor)
            outlier_count = int((~inlier_mask).sum())
            if outlier_count > 0:
                print(f"      {class_name}: removed {outlier_count} outliers "
                      f"({100*outlier_count/len(cls_points):.1f}%)")
            cls_points = cls_points[inlier_mask]

        if len(cls_points) < min_points:
            continue

        if len(cls_points) > subsample_size:
            sample_idx = np.random.choice(len(cls_points), subsample_size, replace=False)
            sample_points = cls_points[sample_idx]
        else:
            sample_points = cls_points
            sample_idx = np.arange(len(cls_points))

        clusters = _fast_cluster(sample_points, eps=0.3, min_samples=max(5, min_points // 10))

        for cluster_id in np.unique(clusters):
            if cluster_id == -1:
                continue

            cluster_mask_sample = clusters == cluster_id
            cluster_pts_sample = sample_points[cluster_mask_sample]

            if len(cluster_pts_sample) < 3:
                continue

            centroid = np.median(cluster_pts_sample, axis=0)
            min_xyz = cluster_pts_sample.min(axis=0)
            max_xyz = cluster_pts_sample.max(axis=0)
            size = max_xyz - min_xyz

            expand = size * 0.1 + 0.05
            in_bbox = (
                (cls_points[:, 0] >= min_xyz[0] - expand[0])
                & (cls_points[:, 0] <= max_xyz[0] + expand[0])
                & (cls_points[:, 1] >= min_xyz[1] - expand[1])
                & (cls_points[:, 1] <= max_xyz[1] + expand[1])
                & (cls_points[:, 2] >= min_xyz[2] - expand[2])
                & (cls_points[:, 2] <= max_xyz[2] + expand[2])
            )
            full_cluster_pts = cls_points[in_bbox]
            total_pts = len(full_cluster_pts)

            centroid = np.median(full_cluster_pts, axis=0)
            min_xyz = full_cluster_pts.min(axis=0)
            max_xyz = full_cluster_pts.max(axis=0)
            size = max_xyz - min_xyz

            confidence = total_pts / len(cls_points)

            objects.append({
                "class_id": int(label),
                "class_name": class_name,
                "num_points": int(total_pts),
                "position": {
                    "x": float(centroid[0]),
                    "y": float(centroid[1]),
                    "z": float(centroid[2]),
                },
                "size": {
                    "x": float(size[0]),
                    "y": float(size[1]),
                    "z": float(size[2]),
                },
                "bbox_min": {
                    "x": float(min_xyz[0]),
                    "y": float(min_xyz[1]),
                    "z": float(min_xyz[2]),
                },
                "bbox_max": {
                    "x": float(max_xyz[0]),
                    "y": float(max_xyz[1]),
                    "z": float(max_xyz[2]),
                },
                "confidence": float(confidence),
                "cluster_id": int(cluster_id),
                "color": CLASS_COLORS.get(class_name, [128, 128, 128]),
            })

    objects.sort(key=lambda o: o["num_points"], reverse=True)
    for i, obj in enumerate(objects):
        obj["object_id"] = i + 1
        count = sum(1 for o in objects[:i] if o["class_name"] == obj["class_name"])
        obj["instance_name"] = f"{obj['class_name']}_{count + 1}"

    return objects


# ============================================================
# COORDINATE TRANSFORMATION
# ============================================================
def compute_rigid_transform(src_points, dst_points):
    """Tinh rigid transform (R, t) bang SVD/Kabsch algorithm."""
    assert src_points.shape == dst_points.shape
    n = src_points.shape[0]

    if n < 3:
        print("   WARNING: Can < 3 diem de align, dung identity transform")
        return np.eye(3), np.zeros(3), 1.0, float('inf')

    src_mean = src_points.mean(axis=0)
    dst_mean = dst_points.mean(axis=0)
    src_centered = src_points - src_mean
    dst_centered = dst_points - dst_mean

    H = src_centered.T @ dst_centered
    U, S, Vt = np.linalg.svd(H)

    d = np.linalg.det(Vt.T @ U.T)
    sign_matrix = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ sign_matrix @ U.T

    t = dst_mean - R @ src_mean
    scale = np.sum(S) / np.sum(np.linalg.norm(src_centered, axis=1)**2) if n > 0 else 1.0

    transformed = (R @ src_points.T).T + t
    errors = np.linalg.norm(transformed - dst_points, axis=1)
    rmse = float(np.sqrt(np.mean(errors**2)))

    return R, t, scale, rmse


def load_odom_tum(odom_path):
    """Load odometry tu TUM format file."""
    positions = []
    timestamps = []

    with open(odom_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            t = float(parts[0])
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])

            siny_cosp = 2 * (qw * qz + qx * qy)
            cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
            yaw = math.atan2(siny_cosp, cosy_cosp)

            positions.append([x, y, z, yaw])
            timestamps.append(t)

    return np.array(timestamps), np.array(positions)


def load_map_camera_positions(predictions_path):
    """Load camera positions tu predictions.npz."""
    data = np.load(predictions_path, allow_pickle=True)

    if 'extrinsic' in data:
        extrinsics = data['extrinsic']  # (S, 4, 4)
        cam_positions = extrinsics[:, :3, 3]  # (S, 3)
        return cam_positions
    else:
        print("   WARNING: Khong tim thay 'extrinsic' trong predictions.npz")
        print(f"   Available keys: {list(data.keys())}")
        return None


def align_map_to_odom(map_cam_positions, odom_timestamps, odom_positions,
                      capture_fps=2.0, frame_timestamps=None):
    """Align camera trajectory (map frame) voi robot trajectory (odom frame)."""
    S = map_cam_positions.shape[0]
    M = len(odom_timestamps)

    if M < 3 or S < 3:
        print("   WARNING: Khong du diem de align (can >= 3)")
        return np.eye(3), np.zeros(3), np.eye(4), float('inf')

    if frame_timestamps is not None and len(frame_timestamps) >= S:
        map_times = np.array(frame_timestamps[:S])
    else:
        map_times = np.arange(S) / capture_fps

    if len(odom_timestamps) > 0:
        odom_start = odom_timestamps[0]
        map_time_offset = odom_start
    else:
        map_time_offset = 0

    map_times_abs = map_times + map_time_offset

    matched_map = []
    matched_odom = []
    max_time_diff = 0.5

    for i in range(S):
        t = map_times_abs[i]
        time_diffs = np.abs(odom_timestamps - t)
        best_idx = np.argmin(time_diffs)

        if time_diffs[best_idx] < max_time_diff:
            matched_map.append(map_cam_positions[i])
            matched_odom.append(odom_positions[best_idx, :3])

    matched_map = np.array(matched_map)
    matched_odom = np.array(matched_odom)

    n_matched = len(matched_map)
    print(f"   Matched {n_matched}/{S} camera positions voi odom")

    if n_matched < 3:
        print("   WARNING: Qua it diem match! Dung identity transform")
        return np.eye(3), np.zeros(3), np.eye(4), float('inf')

    # Convert GLB coordinates to ROS convention before alignment
    matched_map_ros = matched_map.copy()
    matched_map_ros[:, 1] = matched_map[:, 2]  # y_ros = z_map
    matched_map_ros[:, 2] = matched_map[:, 1]  # z_ros = y_map (up)

    R, t, scale, rmse = compute_rigid_transform(matched_map_ros, matched_odom)

    transform_4x4 = np.eye(4)
    transform_4x4[:3, :3] = R
    transform_4x4[:3, 3] = t

    print(f"   Alignment RMSE: {rmse:.4f}m")
    print(f"   Scale: {scale:.4f}")
    print(f"   Translation: [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}]")

    return R, t, transform_4x4, rmse


def compute_manual_transform(initial_heading_deg=0.0, camera_height=0.15):
    """Tao coordinate transform manually (khi khong co odom)."""
    heading_rad = math.radians(initial_heading_deg)

    swap_yz = np.array([
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
    ], dtype=np.float64)

    cos_h = math.cos(heading_rad)
    sin_h = math.sin(heading_rad)
    heading_rot = np.array([
        [cos_h, -sin_h, 0],
        [sin_h,  cos_h, 0],
        [0,      0,     1],
    ], dtype=np.float64)

    R = heading_rot @ swap_yz
    t = np.array([0.0, 0.0, -camera_height])

    transform_4x4 = np.eye(4)
    transform_4x4[:3, :3] = R
    transform_4x4[:3, 3] = t

    return R, t, transform_4x4


def transform_point(point_map, R, t):
    """Chuyen diem tu map frame sang robot odom frame."""
    p = np.array(point_map)
    p_ros = np.array([p[0], p[2], p[1]])
    p_odom = R @ p_ros + t
    return p_odom.tolist()


# ============================================================
# MAIN EXPORT
# ============================================================
def export_nav_map(detections_path, output_path, odom_path=None,
                   predictions_path=None, metadata_path=None,
                   initial_heading=0.0, camera_height=0.15,
                   min_points=50):
    """Export semantic map cho robot navigation."""

    print("=" * 60)
    print("  EXPORT SEMANTIC MAP FOR ROBOT NAVIGATION (v2)")
    print("=" * 60)

    # === Load detections ===
    print(f"\n[1/4] Loading detections: {detections_path}")
    data = np.load(detections_path, allow_pickle=True)
    points = data["points"]
    labels = data["labels"]

    if "coord_transform" in data:
        transform_info = str(data["coord_transform"])
        print(f"   Coordinate system: {transform_info}")
    else:
        print("   WARNING: Old NPZ format, applying GLB transform")
        points_glb = points.copy()
        points_glb[:, 1] = -points_glb[:, 1]
        points_glb[:, 2] = -points_glb[:, 2]
        points = points_glb

    print(f"   Points: {len(points):,}")
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != -1]
    print(f"   Classes: {len(unique_labels)}")

    # === Compute coordinate transformation ===
    print(f"\n[2/4] Computing coordinate transformation...")

    R, t, transform_4x4 = None, None, None
    rmse = float('inf')
    alignment_method = "unknown"

    if odom_path and os.path.exists(odom_path):
        print(f"   Loading odometry: {odom_path}")
        odom_timestamps, odom_positions = load_odom_tum(odom_path)
        print(f"   Odom entries: {len(odom_timestamps)}")

        cam_positions = None
        if predictions_path and os.path.exists(predictions_path):
            print(f"   Loading camera extrinsics: {predictions_path}")
            cam_positions = load_map_camera_positions(predictions_path)

        if cam_positions is not None and len(odom_timestamps) >= 3:
            frame_timestamps = None
            if metadata_path and os.path.exists(metadata_path):
                print(f"   Loading metadata: {metadata_path}")
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                frames_info = metadata.get('frames', [])
                if frames_info:
                    frame_timestamps = [fi.get('timestamp', fi.get('elapsed', 0))
                                        for fi in frames_info]

            print(f"   Aligning camera trajectory voi odometry...")
            R, t, transform_4x4, rmse = align_map_to_odom(
                cam_positions, odom_timestamps, odom_positions,
                capture_fps=2.0, frame_timestamps=frame_timestamps
            )
            alignment_method = "odom_alignment"
        else:
            print("   Cannot auto-align (missing extrinsics or odom), using manual")
            R, t, transform_4x4 = compute_manual_transform(initial_heading, camera_height)
            rmse = -1
            alignment_method = "manual_heading"
    else:
        print(f"   No odometry provided, using manual alignment")
        print(f"   Initial heading: {initial_heading} degrees")
        print(f"   Camera height: {camera_height}m")
        R, t, transform_4x4 = compute_manual_transform(initial_heading, camera_height)
        rmse = -1
        alignment_method = "manual_heading"

    print(f"   Alignment method: {alignment_method}")
    if rmse >= 0:
        print(f"   Alignment RMSE: {rmse:.4f}m")

    # === Cluster objects (INLINE - no external import needed) ===
    print(f"\n[3/4] Clustering objects...")

    yolo_names = load_yolo_names("yolo11n.pt")
    objects = cluster_objects(
        points, labels, yolo_names,
        min_points=min_points,
        outlier_removal=True,
        iqr_factor=1.5,
    )
    print(f"   Found {len(objects)} object instances")

    # === Transform object positions to robot frame ===
    print(f"\n[4/4] Transforming to robot odom frame...")

    nav_objects = []
    for obj in objects:
        pos_map = [obj["position"]["x"], obj["position"]["y"], obj["position"]["z"]]
        pos_odom = transform_point(pos_map, R, t)

        bbox_min_map = [obj["bbox_min"]["x"], obj["bbox_min"]["y"], obj["bbox_min"]["z"]]
        bbox_max_map = [obj["bbox_max"]["x"], obj["bbox_max"]["y"], obj["bbox_max"]["z"]]
        bbox_min_odom = transform_point(bbox_min_map, R, t)
        bbox_max_odom = transform_point(bbox_max_map, R, t)

        nav_obj = {
            "object_id": obj["object_id"],
            "instance_name": obj["instance_name"],
            "class_name": obj["class_name"],
            "class_id": obj["class_id"],
            "confidence": obj["confidence"],
            "num_points": obj["num_points"],
            "position_odom": {
                "x": round(pos_odom[0], 4),
                "y": round(pos_odom[1], 4),
                "z": round(pos_odom[2], 4),
            },
            "position_map": obj["position"],
            "size": obj["size"],
            "bbox_min_odom": {
                "x": round(bbox_min_odom[0], 4),
                "y": round(bbox_min_odom[1], 4),
                "z": round(bbox_min_odom[2], 4),
            },
            "bbox_max_odom": {
                "x": round(bbox_max_odom[0], 4),
                "y": round(bbox_max_odom[1], 4),
                "z": round(bbox_max_odom[2], 4),
            },
            "color": obj.get("color", [128, 128, 128]),
        }
        nav_objects.append(nav_obj)

    # Compute distances from robot origin
    for obj in nav_objects:
        p = obj["position_odom"]
        dist_2d = math.sqrt(p["x"]**2 + p["y"]**2)
        dist_3d = math.sqrt(p["x"]**2 + p["y"]**2 + p["z"]**2)
        angle = math.degrees(math.atan2(p["y"], p["x"]))
        obj["distance_2d"] = round(dist_2d, 3)
        obj["distance_3d"] = round(dist_3d, 3)
        obj["direction_deg"] = round(angle, 1)

    nav_objects.sort(key=lambda o: o["distance_2d"])
    for i, obj in enumerate(nav_objects):
        obj["object_id"] = i + 1

    # Build output
    nav_map = {
        "version": "1.0",
        "description": "Semantic map for robot navigation (distributed system)",
        "coordinate_frame": "robot_odom",
        "alignment_method": alignment_method,
        "alignment_rmse": round(rmse, 4) if rmse >= 0 else None,
        "transform_map_to_odom": transform_4x4.tolist(),
        "robot_start": {
            "position_odom": {"x": 0.0, "y": 0.0, "z": 0.0},
            "heading_deg": initial_heading if alignment_method == "manual_heading" else 0,
            "note": "Robot start position in its own odometry frame is always (0,0,0)",
        },
        "scene_info": {
            "total_objects": len(nav_objects),
            "object_classes": sorted(list(set(o["class_name"] for o in nav_objects))),
            "class_counts": {},
        },
        "objects": nav_objects,
        "navigation_queries": {},
    }

    for obj in nav_objects:
        cn = obj["class_name"]
        nav_map["scene_info"]["class_counts"][cn] = \
            nav_map["scene_info"]["class_counts"].get(cn, 0) + 1

    for cn in nav_map["scene_info"]["object_classes"]:
        matching = [o for o in nav_objects if o["class_name"] == cn]
        if matching:
            nearest = matching[0]
            nav_map["navigation_queries"][f"nearest_{cn}"] = {
                "instance_name": nearest["instance_name"],
                "position_odom": nearest["position_odom"],
                "distance_2d": nearest["distance_2d"],
                "direction_deg": nearest["direction_deg"],
            }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(nav_map, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"  EXPORT COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Output: {output_path}")
    print(f"  Objects: {len(nav_objects)}")
    print(f"  Alignment: {alignment_method}")
    if rmse >= 0:
        print(f"  RMSE: {rmse:.4f}m")
    print(f"  Coordinate frame: robot_odom (X=forward, Y=left, Z=up)")
    print(f"\n  Nearest objects from robot start:")
    for cn in nav_map["scene_info"]["object_classes"][:10]:
        q = nav_map["navigation_queries"].get(f"nearest_{cn}")
        if q:
            p = q["position_odom"]
            print(f"    {cn}: ({p['x']:.2f}, {p['y']:.2f}) - "
                  f"{q['distance_2d']:.2f}m @ {q['direction_deg']:.0f} deg")
    print(f"\n  Chuyen file nay sang Machine B va chay:")
    print(f"    python semantic_nav_node.py --map {output_path}")
    print(f"{'=' * 60}")

    return nav_map


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export Semantic Map cho Robot Navigation (v2 - self-contained)"
    )
    parser.add_argument(
        "--detections", type=str,
        default="semantic_3d_output/detections.npz",
        help="Path to detections.npz (from gradio_to_semantic.py)"
    )
    parser.add_argument(
        "--output", type=str,
        default="robot_nav_map.json",
        help="Output JSON path (default: robot_nav_map.json)"
    )
    parser.add_argument(
        "--odom", type=str,
        default="",
        help="Path to odom_tum.txt (from hawkbot_capture.py, optional)"
    )
    parser.add_argument(
        "--predictions", type=str,
        default="",
        help="Path to predictions.npz (for camera extrinsics, optional)"
    )
    parser.add_argument(
        "--metadata", type=str,
        default="",
        help="Path to metadata.json (from hawkbot_capture.py, optional)"
    )
    parser.add_argument(
        "--initial_heading", type=float,
        default=0.0,
        help="Robot heading (degrees) khi capture (default: 0)"
    )
    parser.add_argument(
        "--camera_height", type=float,
        default=0.15,
        help="Chieu cao camera tu mat dat (meters, default: 0.15)"
    )
    parser.add_argument(
        "--min_points", type=int,
        default=50,
        help="Min points cho 1 object (default: 50)"
    )
    args = parser.parse_args()

    export_nav_map(
        detections_path=args.detections,
        output_path=args.output,
        odom_path=args.odom if args.odom else None,
        predictions_path=args.predictions if args.predictions else None,
        metadata_path=args.metadata if args.metadata else None,
        initial_heading=args.initial_heading,
        camera_height=args.camera_height,
        min_points=args.min_points,
    )
