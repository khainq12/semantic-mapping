#!/usr/bin/env python3
"""
YOLO + MapAnything: Semantic 3D Map
- MapAnything: tạo 3D point cloud từ ảnh/video
- YOLO: detect object trong từng frame
- Kết hợp: gán nhãn 3D points theo YOLO detection → Semantic 3D Map
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
import torch
import numpy as np
from pathlib import Path

# ====== MapAnything imports ======
from mapanything.models import MapAnything
from mapanything.utils.image import load_images
from mapanything.utils.geometry import depthmap_to_world_frame
from mapanything.utils.viz import predictions_to_glb

# ====== YOLO imports ======
from ultralytics import YOLO


def extract_frames(video_path, output_dir, interval_sec=1.0):
    """Extract frames từ video"""
    os.makedirs(output_dir, exist_ok=True)
    vs = cv2.VideoCapture(video_path)
    fps = vs.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * interval_sec)
    
    count, saved = 0, 0
    while True:
        gotit, frame = vs.read()
        if not gotit:
            break
        count += 1
        if count % frame_interval == 0:
            cv2.imwrite(os.path.join(output_dir, f"{saved:06d}.png"), frame)
            saved += 1
    vs.release()
    print(f"Extracted {saved} frames")
    return saved


def run_yolo_on_frames(frames_dir, yolo_model, conf_threshold=0.3):
    """
    Chạy YOLO trên tất cả frames → trả về detections per frame.
    Mỗi detection: (class_id, class_name, confidence, bbox_xyxy)
    """
    results = yolo_model.predict(
        source=frames_dir,
        conf=conf_threshold,
        save=False,
        verbose=False,
    )
    
    all_detections = []
    for r in results:
        frame_dets = []
        if r.boxes is not None:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = yolo_model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                frame_dets.append({
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2],  # pixel coords
                })
        all_detections.append(frame_dets)
    
    return all_detections


def project_detections_to_3d(predictions, yolo_detections, orig_frame_sizes=None, model_resolution=518):
    """
    Project 2D YOLO bounding boxes vào 3D space.
    Gán class label cho mỗi 3D point dựa trên bounding box overlap.
    
    Args:
        predictions: MapAnything outputs
        yolo_detections: YOLO detections per frame
        orig_frame_sizes: list of (H_orig, W_orig) for each frame
        model_resolution: MapAnything model resolution
    
    Returns:
        all_points_3d: (N, 3) all 3D points
        all_labels: (N,) class labels cho mỗi point
        all_colors: (N, 3) RGB colors
    """
    # Class → Color mapping (distinct colors cho mỗi class)
    CLASS_COLORS = {
        'person':   [255, 0, 0],      # Đỏ
        'car':      [0, 255, 0],      # Xanh lá
        'truck':    [0, 200, 0],      
        'bus':      [0, 150, 0],
        'bicycle':  [0, 0, 255],      # Xanh dương
        'motorbike': [0, 0, 200],
        'chair':    [255, 255, 0],    # Vàng
        'diningtable': [200, 200, 0],
        'table':    [200, 200, 0],
        'couch':    [150, 150, 0],
        'tv':       [255, 0, 255],    # Hồng
        'laptop':   [200, 0, 200],
        'phone':    [150, 0, 150],
        'bottle':   [0, 255, 255],    # Cyan
        'cup':      [0, 200, 200],
        'dog':      [255, 128, 0],    # Cam
        'cat':      [200, 100, 0],
        'refrigerator': [128, 0, 255],
        'keyboard': [255, 165, 0],
        'mouse':    [0, 128, 128],
        'sink':     [64, 224, 208],
        'handbag':  [255, 192, 203],
        'traffic light': [255, 215, 0],
        'train':    [165, 42, 42],
        'potted plant': [34, 139, 34],
    }
    DEFAULT_COLOR = [128, 128, 128]  # Grey cho background
    NO_CLASS = -1
    
    all_points_list = []
    all_labels_list = []
    all_colors_list = []
    
    class_counts = {}
    
    for view_idx, pred in enumerate(predictions):
        # Lấy 3D points từ MapAnything
        depth = pred["depth_z"][0].squeeze(-1)       # (H, W)
        K = pred["intrinsics"][0]                      # (3, 3)
        pose = pred["camera_poses"][0]                 # (4, 4)
        mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
        img = pred["img_no_norm"][0].cpu().numpy()     # (H, W, 3)
        
        # Tính 3D points
        pts3d, valid = depthmap_to_world_frame(depth, K, pose)
        pts3d_np = pts3d.cpu().numpy()                 # (H, W, 3)
        mask = mask & valid.cpu().numpy()
        
        H, W = mask.shape
        
        # ============================================================
        # FIX 1: Scale bbox ĐÚNG từ original resolution → model resolution
        # ============================================================
        if orig_frame_sizes and view_idx < len(orig_frame_sizes):
            H_orig, W_orig = orig_frame_sizes[view_idx]
        else:
            # Fallback: lấy từ img shape (có thể không chính xác)
            H_orig, W_orig = H, W
        
        scale_x = W / W_orig if W_orig > 0 else 1.0
        scale_y = H / H_orig if H_orig > 0 else 1.0
        
        # Tạo label map cho frame này (mặc định = no class)
        label_map = np.full((H, W), NO_CLASS, dtype=np.int32)
        # Confidence map để xử lý overlap (lấy detection có conf cao nhất)
        conf_map = np.full((H, W), 0.0, dtype=np.float32)
        
        # Lấy YOLO detections cho frame này
        if view_idx < len(yolo_detections):
            for det in yolo_detections[view_idx]:
                x1, y1, x2, y2 = det['bbox']
                cls_id = det['class_id']
                cls_name = det['class_name']
                conf = det.get('confidence', 0.5)
                
                # ✅ Scale bbox ĐÚNG
                sx1 = int(x1 * scale_x)
                sy1 = int(y1 * scale_y)
                sx2 = int(x2 * scale_x)
                sy2 = int(y2 * scale_y)
                
                # Clamp
                sx1 = max(0, min(sx1, W-1))
                sy1 = max(0, min(sy1, H-1))
                sx2 = max(0, min(sx2, W-1))
                sy2 = max(0, min(sy2, H-1))
                
                if sx2 <= sx1 or sy2 <= sy1:
                    continue
                
                # ============================================================
                # FIX 2: Thu nhỏ bbox 10% để tránh background ở viền
                # ============================================================
                margin_x = int((sx2 - sx1) * 0.10)
                margin_y = int((sy2 - sy1) * 0.10)
                sx1 = min(sx1 + margin_x, W-1)
                sy1 = min(sy1 + margin_y, H-1)
                sx2 = max(sx2 - margin_x, 0)
                sy2 = max(sy2 - margin_y, 0)
                
                # ✅ Chỉ gán label cho pixels có confidence cao hơn
                bbox_conf = conf_map[sy1:sy2, sx1:sx2]
                bbox_label = label_map[sy1:sy2, sx1:sx2]
                
                # Pixels chưa có label hoặc có label với confidence thấp hơn
                update_mask = conf > bbox_conf
                bbox_label[update_mask] = cls_id
                bbox_conf[update_mask] = conf
                
                label_map[sy1:sy2, sx1:sx2] = bbox_label
                conf_map[sy1:sy2, sx1:sx2] = bbox_conf
                
                # Count
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        # Extract valid points
        valid_pts = pts3d_np[mask]
        valid_labels = label_map[mask]
        valid_colors = img[mask]
        
        # Map class labels → colors (alpha blending)
        ALPHA = 0.45  # 45% YOLO color + 55% original color
        for i in range(len(valid_pts)):
            cls_id = valid_labels[i]
            if cls_id == NO_CLASS:
                all_colors_list.append(valid_colors[i])
            else:
                cls_name = yolo_model_names.get(cls_id, f"class_{cls_id}")
                yolo_color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
                # Alpha blending: giữ lại texture gốc
                blended = [
                    int(yolo_color[0] * ALPHA + valid_colors[i][0] * (1-ALPHA)),
                    int(yolo_color[1] * ALPHA + valid_colors[i][1] * (1-ALPHA)),
                    int(yolo_color[2] * ALPHA + valid_colors[i][2] * (1-ALPHA)),
                ]
                all_colors_list.append(blended)
        
        all_points_list.append(valid_pts)
        all_labels_list.append(valid_labels)
    
    # Stack all
    all_points_3d = np.concatenate(all_points_list, axis=0)
    all_labels = np.concatenate(all_labels_list, axis=0)
    all_colors = np.array(all_colors_list)
    
    print(f"\n📊 Detection Summary:")
    for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"   {cls_name}: {count} detections across frames")
    
    return all_points_3d, all_labels, all_colors


def save_semantic_ply(points, colors, labels, class_names, output_path):
    """Lưu semantic 3D point cloud dạng PLY (có thể xem bằng 3dviewer.net)"""
    # Tạo mesh-like object cho GLB export
    from trimesh import PointCloud
    
    # Normalize colors to [0, 255]
    colors_uint8 = np.clip(colors, 0, 255).astype(np.uint8)
    
    pc = PointCloud(points, colors_uint8)
    pc.export(output_path)
    print(f"✅ Saved: {output_path}")


def save_semantic_glb(points, colors, output_path):
    """Lưu semantic 3D point cloud dạng GLB"""
    from trimesh import PointCloud
    
    colors_uint8 = np.clip(colors, 0, 255).astype(np.uint8)
    
    pc = PointCloud(points, colors_uint8)
    # Export as GLB
    pc.export(output_path)
    print(f"✅ Saved: {output_path}")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="YOLO + MapAnything Semantic 3D Map")
    parser.add_argument("--input", type=str, required=True, help="Video file hoặc thư mục ảnh")
    parser.add_argument("--yolo_model", type=str, default="yolo11n.pt", help="YOLO model (yolo11n.pt, yolo11s.pt, yolo11m.pt...)")
    parser.add_argument("--frame_interval", type=float, default=1.0, help="Khoảng thời gian lấy frame (giây)")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO confidence threshold")
    parser.add_argument("--output_dir", type=str, default="semantic_3d_output", help="Thư mục output")
    parser.add_argument("--apache", action="store_true", help="Dùng model Apache 2.0")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ====== Step 1: Chuẩn bị ảnh ======
    # Lưu original frame sizes để scale bbox cho đúng
    orig_frame_sizes = []
    
    if args.input.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        print(f"🎬 Extracting frames from video: {args.input}")
        frames_dir = os.path.join(args.output_dir, "frames")
        extract_frames(args.input, frames_dir, args.frame_interval)
        # Đọc kích thước ảnh gốc
        import glob as glob_mod
        frame_files = sorted(glob_mod.glob(os.path.join(frames_dir, '*.png')))
        for ff in frame_files:
            h_w = cv2.imread(ff).shape[:2]  # (H, W)
            orig_frame_sizes.append(h_w)
    else:
        frames_dir = args.input
        print(f"📁 Using image folder: {frames_dir}")
        import glob as glob_mod
        frame_files = sorted(glob_mod.glob(os.path.join(frames_dir, '*.png')) + glob_mod.glob(os.path.join(frames_dir, '*.jpg')))
        for ff in frame_files:
            h_w = cv2.imread(ff).shape[:2]
            orig_frame_sizes.append(h_w)
    
    print(f"   Frame sizes: {orig_frame_sizes[0] if orig_frame_sizes else 'N/A'}")
    
    # ====== Step 2: Chạy YOLO detection ======
    print(f"\n🔍 Running YOLO ({args.yolo_model}) on frames...")
    yolo = YOLO(args.yolo_model)
    yolo_model_names = yolo.model.names
    yolo_detections = run_yolo_on_frames(frames_dir, yolo, args.conf)
    total_dets = sum(len(d) for d in yolo_detections)
    print(f"   Detected {total_dets} objects across {len(yolo_detections)} frames")
    
    # ====== Step 3: Chạy MapAnything 3D reconstruction ======
    print(f"\n🗺️ Running MapAnything 3D reconstruction...")
    model_name = "facebook/map-anything-apache" if args.apache else "facebook/map-anything"
    ma_model = MapAnything.from_pretrained(model_name).to(device)
    
    views = load_images(frames_dir)
    print(f"   Loaded {len(views)} views")
    
    outputs = ma_model.infer(
        views,
        memory_efficient_inference=True,
        minibatch_size=1,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=True,
        mask_edges=True,
    )
    print("   Inference complete!")
    
    # ====== Step 4: Kết hợp YOLO + MapAnything ======
    print(f"\n🔗 Projecting YOLO detections into 3D...")
    # yolo_model_names is already in scope from Step 2 above
    
    all_points, all_labels, all_colors = project_detections_to_3d(
        outputs, yolo_detections, orig_frame_sizes=orig_frame_sizes
    )
    
    # ====== Step 5: Lưu kết quả ======
    # Lưu original 3D map
    print(f"\n💾 Saving results to {args.output_dir}/")
    
    # 5a. Original map (không YOLO)
    orig_pts = []
    orig_imgs = []
    orig_masks = []
    for pred in outputs:
        depth = pred["depth_z"][0].squeeze(-1)
        K = pred["intrinsics"][0]
        pose = pred["camera_poses"][0]
        pts3d, valid = depthmap_to_world_frame(depth, K, pose)
        mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool) & valid.cpu().numpy()
        orig_pts.append(pts3d.cpu().numpy())
        orig_imgs.append(pred["img_no_norm"][0].cpu().numpy())
        orig_masks.append(mask)
    
    predictions = {
        "world_points": np.stack(orig_pts),
        "images": np.stack(orig_imgs),
        "final_masks": np.stack(orig_masks),
    }
    orig_glb = os.path.join(args.output_dir, "original_3d_map.glb")
    scene = predictions_to_glb(predictions, as_mesh=True)
    scene.export(orig_glb)
    print(f"   ✅ Original map: {orig_glb}")
    
    # 5b. Semantic map (có YOLO colors)
    sem_glb = os.path.join(args.output_dir, "semantic_3d_map.glb")
    sem_ply = os.path.join(args.output_dir, "semantic_3d_map.ply")
    
    from trimesh import PointCloud
    colors_uint8 = np.clip(all_colors, 0, 255).astype(np.uint8)
    pc = PointCloud(all_points, colors_uint8)
    pc.export(sem_glb)
    pc.export(sem_ply)
    print(f"   ✅ Semantic map (GLB): {sem_glb}")
    print(f"   ✅ Semantic map (PLY): {sem_ply}")
    
    # 5c. Lưu detections info
    det_path = os.path.join(args.output_dir, "detections.npz")
    np.savez(det_path, 
             points=all_points, 
             labels=all_labels, 
             colors=all_colors)
    print(f"   ✅ Detections data: {det_path}")
    
    # ====== Summary ======
    unique_classes = set()
    for dets in yolo_detections:
        for d in dets:
            unique_classes.add(d['class_name'])
    
    print(f"\n{'='*50}")
    print(f"📊 SUMMARY")
    print(f"{'='*50}")
    print(f"   Frames: {len(yolo_detections)}")
    print(f"   3D Points: {len(all_points):,}")
    print(f"   Objects detected: {total_dets}")
    print(f"   Object classes: {', '.join(sorted(unique_classes))}")
    print(f"   Output: {args.output_dir}/")
    print(f"{'='*50}")
    print(f"\n🌐 View GLB at: https://3dviewer.net/")
