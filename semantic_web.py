import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch, numpy as np, cv2, json, glob, shutil, struct
from collections import Counter
from flask import Flask, request, render_template_string, send_file, redirect, jsonify
from mapanything.models import MapAnything
from mapanything.utils.image import load_images
from mapanything.utils.geometry import depthmap_to_world_frame
from ultralytics import YOLO
import multiprocessing

app = Flask(__name__)

STATUS_FILE = os.path.expanduser("~/semantic_map_output/build_status.json")

CLASS_COLORS = {
    'person': [255, 0, 0], 'car': [0, 255, 0], 'truck': [0, 200, 0],
    'bus': [0, 150, 0], 'bicycle': [0, 0, 255], 'motorbike': [0, 0, 200],
    'chair': [255, 255, 0], 'diningtable': [200, 200, 0], 'table': [200, 200, 0],
    'couch': [150, 150, 0], 'tv': [255, 0, 255], 'laptop': [200, 0, 200],
    'phone': [150, 0, 150], 'bottle': [0, 255, 255], 'cup': [0, 200, 200],
    'dog': [255, 128, 0], 'cat': [200, 100, 0], 'refrigerator': [128, 0, 255],
    'keyboard': [255, 165, 0], 'mouse': [0, 128, 128], 'sink': [64, 224, 208],
    'handbag': [255, 192, 203], 'traffic light': [255, 215, 0],
    'train': [165, 42, 42], 'potted plant': [34, 139, 34],
    'sports ball': [255, 140, 0], 'book': [139, 69, 19],
    'clock': [0, 206, 209], 'vase': [218, 112, 214],
}
DEFAULT_COLOR = [128, 128, 128]
NO_CLASS = -1


def update_status(status, message="", progress=""):
    d = os.path.dirname(STATUS_FILE)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(STATUS_FILE, 'w') as f:
        json.dump({"status": status, "message": message, "progress": progress}, f)


def read_status():
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE) as f:
            return json.load(f)
    return {"status": "idle", "message": "", "progress": ""}


def save_ply_binary(path, points, colors):
    n = len(points)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    header += "property float x\nproperty float y\nproperty float z\n"
    header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    header += "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        data = bytearray(n * 15)
        for i in range(n):
            x, y, z = float(points[i][0]), float(points[i][1]), float(points[i][2])
            r = min(255, max(0, int(colors[i][0]*255)))
            g = min(255, max(0, int(colors[i][1]*255)))
            b = min(255, max(0, int(colors[i][2]*255)))
            struct.pack_into("<fff", data, i*15, x, y, z)
            data[i*15+12] = r
            data[i*15+13] = g
            data[i*15+14] = b
        f.write(data)


def extract_frames(video_path, output_dir, max_frames=60, interval=1.0):
    if not os.path.exists(video_path):
        return 0, "Video file not found!"
    if os.path.getsize(video_path) < 1000:
        return 0, "Video too small - upload failed!"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, "Cannot open video!"
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total <= 0:
        cap.release()
        import subprocess
        try:
            fps_str = f"1/{interval}" if interval >= 1 else f"{1.0/interval:.1f}"
            cmd = ["ffmpeg", "-i", video_path, "-vf", f"fps={fps_str}",
                   "-vframes", str(max_frames), "-q:v", "2",
                   os.path.join(output_dir, "frame_%04d.jpg"), "-y", "-loglevel", "error"]
            subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            frames = sorted(glob.glob(os.path.join(output_dir, "frame_*.jpg")))
            if len(frames) == 0:
                return 0, "ffmpeg also failed!"
            return min(len(frames), max_frames), None
        except Exception as e:
            return 0, f"ffmpeg failed: {e}"
    frame_interval = max(1, int(fps * interval))
    count = 0
    saved = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            cv2.imwrite(os.path.join(output_dir, f"frame_{saved:04d}.jpg"), frame)
            saved += 1
            if saved >= max_frames:
                break
        count += 1
    cap.release()
    if saved == 0:
        return 0, "No frames extracted!"
    return saved, None


def run_build(img_dir):
    """Run in separate process - own CUDA context, no segfault!"""
    try:
        update_status("running", "", "Loading models...")
        ma_model = MapAnything.from_pretrained("facebook/map-anything").to("cuda").eval()
        yolo_model = YOLO("yolo11n-seg.pt")
        yolo_names = yolo_model.model.names

        img_files = sorted(glob.glob(os.path.join(img_dir, "*")))
        img_files = [f for f in img_files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        if len(img_files) == 0:
            update_status("error", "No images found!", "")
            return

        # Limit to 15 frames
        if len(img_files) > 15:
            step = len(img_files) / 15
            img_files = [img_files[int(i * step)] for i in range(15)]

        orig_sizes = []
        for f in img_files:
            im = cv2.imread(f)
            orig_sizes.append((im.shape[0], im.shape[1]) if im is not None else (480, 640))

        BATCH = 3
        all_pts, all_col, all_lbl = [], [], []
        class_names = {0: "background"}
        total_batches = (len(img_files) + BATCH - 1) // BATCH

        for bi in range(total_batches):
            start = bi * BATCH
            end = min(start + BATCH, len(img_files))
            batch_files = img_files[start:end]
            batch_orig = orig_sizes[start:end]

            update_status("running", "", f"Batch {bi+1}/{total_batches}: MapAnything {len(batch_files)} views...")

            tmp = os.path.join(img_dir, f"_b{bi}")
            if os.path.exists(tmp):
                shutil.rmtree(tmp)
            os.makedirs(tmp)
            for f in batch_files:
                shutil.copy2(f, tmp)

            views = load_images(tmp)
            if len(views) == 0:
                shutil.rmtree(tmp)
                continue

            with torch.no_grad():
                preds = ma_model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16")
            torch.cuda.empty_cache()

            update_status("running", "", f"Batch {bi+1}/{total_batches}: YOLO + 3D projection...")

            for vi, pred in enumerate(preds):
                depth = pred["depth_z"][0].squeeze(-1)
                K = pred["intrinsics"][0]
                pose = pred["camera_poses"][0]
                mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
                img = pred["img_no_norm"][0].cpu().numpy()

                pts3d, valid = depthmap_to_world_frame(depth, K, pose)
                pts3d_np = pts3d.cpu().numpy()
                mask = mask & valid.cpu().numpy()
                H, W = mask.shape

                if vi < len(batch_orig):
                    H_orig, W_orig = batch_orig[vi]
                else:
                    H_orig, W_orig = H, W
                scale_x = W / W_orig if W_orig > 0 else 1.0
                scale_y = H / H_orig if H_orig > 0 else 1.0

                label_map = np.full((H, W), NO_CLASS, dtype=np.int32)
                conf_map = np.full((H, W), 0.0, dtype=np.float32)

                if vi < len(batch_files):
                    res = yolo_model(batch_files[vi], verbose=False)
                    r = res[0]
                    # Bbox detection
                    if r.boxes is not None:
                        for j in range(len(r.boxes)):
                            cid = int(r.boxes.cls[j])
                            conf = float(r.boxes.conf[j])
                            x1, y1, x2, y2 = r.boxes.xyxy[j].cpu().numpy()
                            sx1 = max(0, min(int(x1 * scale_x), W-1))
                            sy1 = max(0, min(int(y1 * scale_y), H-1))
                            sx2 = max(0, min(int(x2 * scale_x), W-1))
                            sy2 = max(0, min(int(y2 * scale_y), H-1))
                            if sx2 <= sx1 or sy2 <= sy1:
                                continue
                            mx = int((sx2 - sx1) * 0.10)
                            my = int((sy2 - sy1) * 0.10)
                            sx1 = min(sx1 + mx, W-1)
                            sy1 = min(sy1 + my, H-1)
                            sx2 = max(sx2 - mx, 0)
                            sy2 = max(sy2 - my, 0)
                            lid = cid + 1
                            class_names[lid] = r.names[cid]
                            bbox_conf = conf_map[sy1:sy2, sx1:sx2]
                            bbox_label = label_map[sy1:sy2, sx1:sx2]
                            umask = conf > bbox_conf
                            bbox_label[umask] = lid
                            bbox_conf[umask] = conf
                            label_map[sy1:sy2, sx1:sx2] = bbox_label
                            conf_map[sy1:sy2, sx1:sx2] = bbox_conf
                    # Segmentation masks
                    if r.masks is not None:
                        oh, ow = r.orig_shape
                        for j in range(len(r.masks.data)):
                            cid2 = int(r.boxes.cls[j])
                            lid2 = cid2 + 1
                            class_names[lid2] = r.names[cid2]
                            m = r.masks.data[j].cpu().numpy()[:oh, :ow] > 0.5
                            if m.shape[0] != H or m.shape[1] != W:
                                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
                            label_map[m] = lid2

                valid_pts = pts3d_np[mask]
                valid_labels = label_map[mask]
                valid_colors = img[mask]

                ALPHA = 0.45
                blended = valid_colors.copy()
                for i in range(len(valid_pts)):
                    cls_id = valid_labels[i]
                    if cls_id != NO_CLASS:
                        cls_name = class_names.get(cls_id, "")
                        yc = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
                        blended[i] = [
                            yc[0] * ALPHA + valid_colors[i][0] * (1-ALPHA),
                            yc[1] * ALPHA + valid_colors[i][1] * (1-ALPHA),
                            yc[2] * ALPHA + valid_colors[i][2] * (1-ALPHA),
                        ]

                all_pts.append(valid_pts)
                all_col.append(blended / 255.0)
                all_lbl.append(valid_labels)

            shutil.rmtree(tmp)

        if len(all_pts) == 0:
            update_status("error", "No 3D points!", "")
            return

        update_status("running", "", "Saving map...")
        pts = np.vstack(all_pts).astype(np.float32)
        col = np.vstack(all_col).astype(np.float32)
        lbl = np.concatenate(all_lbl).astype(np.int32)
        out_dir = os.path.expanduser("~/semantic_map_output")
        os.makedirs(out_dir, exist_ok=True)
        stride = max(1, len(pts) // 300000)
        pts_ds = pts[::stride]
        col_ds = col[::stride]
        lbl_ds = lbl[::stride]
        save_ply_binary(os.path.join(out_dir, "semantic_map_rgb.ply"), pts_ds, col_ds)
        np.random.seed(42)
        ccolors = {}
        for lid in class_names:
            ccolors[lid] = np.array([0.3, 0.3, 0.3]) if lid == 0 else np.random.uniform(0.2, 1.0, 3)
        sem_col = np.array([ccolors.get(l, [0.5, 0.5, 0.5]) for l in lbl_ds], dtype=np.float32)
        save_ply_binary(os.path.join(out_dir, "semantic_map_labels.ply"), pts_ds, sem_col)
        np.savez_compressed(os.path.join(out_dir, "semantic_map.npz"),
            points=pts, colors=col, labels=lbl,
            label_names=np.array([class_names.get(l, f"class_{l}") for l in lbl]))
        np.savez(os.path.join(out_dir, "semantic_map_view.npz"),
            points=pts_ds, colors=col_ds, labels=lbl_ds)
        meta = {
            "total_points": int(len(pts)), "display_points": int(len(pts_ds)),
            "num_classes": len(class_names), "stride": stride,
            "class_distribution": {class_names.get(l, str(l)): int(c) for l, c in Counter(lbl).most_common()},
            "class_colors": {class_names.get(lid, str(lid)): [float(c[0]), float(c[1]), float(c[2])] for lid, c in ccolors.items()}
        }
        with open(os.path.join(out_dir, "map_metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        counter = Counter(lbl)
        msg = f"Done! {len(pts):,} points ({len(pts_ds):,} displayed), {len(class_names)} classes\n\n"
        for lid, count in counter.most_common():
            name = class_names.get(lid, f"class_{lid}")
            msg += f"  {name}: {count:,} ({count/len(pts)*100:.1f}%)\n"
        update_status("done", msg, "Complete!")
    except Exception as e:
        import traceback
        update_status("error", f"Error: {str(e)}\n{traceback.format_exc()}", f"Failed: {str(e)}")


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Semantic 3D Map Builder</title>
<style>
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Arial, sans-serif; max-width: 1400px; margin: 0 auto; padding: 20px; background: #0d1117; color: #c9d1d9; }
h1 { color: #58a6ff; margin-bottom: 5px; }
h2 { color: #f0f6fc; margin-top: 20px; font-size: 18px; }
.subtitle { color: #8b949e; margin-top: 0; }
.card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; margin: 15px 0; }
.btn { background: #238636; color: white; padding: 10px 20px; border: none; border-radius: 6px; cursor: pointer; font-size: 14px; text-decoration: none; display: inline-block; margin: 5px; transition: background 0.2s; }
.btn:hover { background: #2ea043; }
.btn-blue { background: #1f6feb; }
.btn-blue:hover { background: #388bfd; }
.btn-orange { background: #d29922; }
.btn-orange:hover { background: #e3b341; color: #000; }
.btn:disabled { background: #21262d; color: #484f58; cursor: not-allowed; }
.status-box { padding: 15px; border-radius: 6px; margin: 10px 0; font-size: 14px; }
.idle { background: #161b22; border: 1px solid #30363d; }
.ready { background: #0d1117; border-left: 4px solid #58a6ff; }
.running { background: #1c1204; border-left: 4px solid #d29922; }
.done { background: #0d1f0d; border-left: 4px solid #238636; }
.error { background: #1f0606; border-left: 4px solid #da3633; }
pre { background: #0d1117; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 13px; border: 1px solid #30363d; color: #c9d1d9; white-space: pre-wrap; }
#viewer-container { position: relative; }
#viewer { width: 100%; height: 650px; border: 1px solid #30363d; border-radius: 8px; background: #010409; display: block; }
.viewer-controls { margin: 10px 0; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.viewer-controls label { margin-right: 5px; color: #8b949e; }
#point-size { width: 120px; }
#loading-indicator { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); background: rgba(0,0,0,0.8); padding: 15px 25px; border-radius: 8px; color: #58a6ff; font-size: 16px; z-index: 20; display: none; }
#legend { position: absolute; top: 10px; right: 10px; z-index: 10; background: rgba(22,27,34,0.9); border: 1px solid #30363d; border-radius: 6px; padding: 10px; max-height: 300px; overflow-y: auto; display: none; }
#legend h3 { margin: 0 0 8px 0; font-size: 13px; color: #8b949e; }
.legend-item { display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 12px; }
.legend-color { width: 14px; height: 14px; border-radius: 3px; border: 1px solid #30363d; }
input[type="file"] { margin: 10px 0; color: #c9d1d9; }
input[type="number"] { width: 80px; padding: 6px 8px; background: #0d1117; border: 1px solid #30363d; border-radius: 4px; color: #c9d1d9; }
input[type="range"] { accent-color: #58a6ff; }
.upload-grid { display: flex; gap: 20px; flex-wrap: wrap; }
.upload-grid form { flex: 1; min-width: 280px; }
</style>
</head>
<body>
<h1>Semantic 3D Map Builder</h1>
<p class="subtitle">Map Anything + YOLO - Upload images or video</p>
<div class="card">
<h2>1. Upload Data</h2>
<div class="upload-grid">
<form action="/upload" method="post" enctype="multipart/form-data">
  <b>Images:</b> <input type="file" name="images" multiple accept="image/*"><br>
  <button class="btn btn-blue" type="submit">Upload Images</button>
</form>
<form action="/upload_video" method="post" enctype="multipart/form-data">
  <b>Video:</b> <input type="file" name="video" accept="video/*"><br>
  Max frames: <input type="number" name="max_frames" value="60" min="10" max="200">
  Interval: <input type="number" name="interval" value="0.5" min="0.1" max="5" step="0.1"> sec<br>
  <button class="btn btn-blue" type="submit" style="margin-top:8px">Upload Video</button>
</form>
</div>
</div>
<div class="card">
<h2>2. Build Map</h2>
<form action="/build" method="post">
  <button class="btn" type="submit" id="build-btn" style="font-size:16px;padding:14px 35px;">Build Semantic 3D Map</button>
</form>
</div>
<div class="card">
<h2>3. Status</h2>
<div class="status-box idle" id="status-box">
  <b id="status-text">idle</b><br>
  <span id="progress-text"></span>
  <pre id="message-text"></pre>
</div>
</div>
<div class="card">
<h2>4. View 3D Map</h2>
<div class="viewer-controls">
  <button class="btn btn-blue" onclick="loadPointCloud('rgb')">RGB Colors</button>
  <button class="btn btn-orange" onclick="loadPointCloud('semantic')">Semantic Labels</button>
  <button class="btn" onclick="resetCamera()">Reset Camera</button>
  <label>Point Size: <input type="range" id="point-size" min="0.5" max="10" step="0.5" value="2" onchange="updatePointSize(this.value)"></label>
  <span id="point-info" style="color:#8b949e;font-size:13px;margin-left:10px;"></span>
</div>
<div id="viewer-container">
  <div id="viewer"></div>
  <div id="loading-indicator">Loading point cloud...</div>
  <div id="legend"><h3>SEMANTIC LEGEND</h3><div id="legend-items"></div></div>
</div>
</div>
<div class="card">
<h2>5. Download</h2>
<a href="/download/semantic_map_rgb.ply" class="btn btn-blue">RGB PLY</a>
<a href="/download/semantic_map_labels.ply" class="btn btn-orange">Labels PLY</a>
<a href="/download/semantic_map.npz" class="btn">NPZ (full data)</a>
<a href="/download/map_metadata.json" class="btn">Metadata</a>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function(){var s=document.createElement('script');s.src='https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js';s.onload=function(){initViewer();};document.head.appendChild(s);})();
var scene,camera,renderer,controls,currentMesh;var currentPointSize=2;
function initViewer(){var c=document.getElementById('viewer');var w=c.clientWidth;var h=c.clientHeight;scene=new THREE.Scene();scene.background=new THREE.Color(0x010409);camera=new THREE.PerspectiveCamera(60,w/h,0.01,500);camera.position.set(3,3,3);renderer=new THREE.WebGLRenderer({antialias:true});renderer.setSize(w,h);renderer.setPixelRatio(window.devicePixelRatio);c.appendChild(renderer.domElement);controls=new THREE.OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=0.1;var g=new THREE.GridHelper(20,40,0x21262d,0x161b22);scene.add(g);var a=new THREE.AxesHelper(2);scene.add(a);scene.add(new THREE.AmbientLight(0xffffff,1.0));window.addEventListener('resize',function(){var w2=c.clientWidth;var h2=c.clientHeight;camera.aspect=w2/h2;camera.updateProjectionMatrix();renderer.setSize(w2,h2);});animate();checkAndAutoLoad();}
function animate(){requestAnimationFrame(animate);if(controls)controls.update();if(renderer&&scene&&camera)renderer.render(scene,camera);}
function checkAndAutoLoad(){fetch('/api/map_exists').then(function(r){return r.json();}).then(function(d){if(d.exists)loadPointCloud('rgb');}).catch(function(){});}
function showLoading(s){document.getElementById('loading-indicator').style.display=s?'block':'none';}
function loadPointCloud(mode){if(!renderer)return;showLoading(true);if(currentMesh){scene.remove(currentMesh);currentMesh.geometry.dispose();currentMesh.material.dispose();currentMesh=null;}fetch('/api/pointcloud?mode='+mode).then(function(r){if(!r.ok)throw new Error('No map data. Build first!');return r.json();}).then(function(data){var n=data.points.length/3;var pos=new Float32Array(data.points);var col=new Float32Array(data.colors);var geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(pos,3));geo.setAttribute('color',new THREE.BufferAttribute(col,3));var mat=new THREE.PointsMaterial({size:currentPointSize*0.001,vertexColors:true,sizeAttenuation:true,transparent:true,opacity:0.9});currentMesh=new THREE.Points(geo,mat);scene.add(currentMesh);geo.computeBoundingBox();var box=geo.boundingBox;var center=new THREE.Vector3();box.getCenter(center);var size=new THREE.Vector3();box.getSize(size);var md=Math.max(size.x,size.y,size.z);camera.position.set(center.x+md*0.8,center.y+md*0.6,center.z+md*0.8);controls.target.copy(center);controls.update();mat.size=md*0.002*(currentPointSize/2);showLoading(false);document.getElementById('point-info').textContent=n.toLocaleString()+' pts | '+(mode==='rgb'?'RGB':'Semantic');if(mode==='semantic'&&data.legend)showLegend(data.legend);else document.getElementById('legend').style.display='none';}).catch(function(err){showLoading(false);document.getElementById('point-info').textContent='Error: '+err.message;});}
function showLegend(legend){var c=document.getElementById('legend-items');c.innerHTML='';for(var i=0;i<legend.length;i++){var item=legend[i];var div=document.createElement('div');div.className='legend-item';var cb=document.createElement('div');cb.className='legend-color';cb.style.background='rgb('+Math.round(item.color[0]*255)+','+Math.round(item.color[1]*255)+','+Math.round(item.color[2]*255)+')';var lb=document.createElement('span');lb.textContent=item.name+' ('+item.count.toLocaleString()+')';div.appendChild(cb);div.appendChild(lb);c.appendChild(div);}document.getElementById('legend').style.display='block';}
function updatePointSize(v){currentPointSize=parseFloat(v);if(currentMesh&&currentMesh.geometry.boundingBox){var box=currentMesh.geometry.boundingBox;var size=new THREE.Vector3();box.getSize(size);var md=Math.max(size.x,size.y,size.z);currentMesh.material.size=md*0.002*(currentPointSize/2);}}
function resetCamera(){if(currentMesh&&currentMesh.geometry.boundingBox){var box=currentMesh.geometry.boundingBox;var center=new THREE.Vector3();box.getCenter(center);var size=new THREE.Vector3();box.getSize(size);var md=Math.max(size.x,size.y,size.z);camera.position.set(center.x+md*0.8,center.y+md*0.6,center.z+md*0.8);controls.target.copy(center);controls.update();}}
var si=null;function refreshStatus(){fetch('/api/status').then(function(r){return r.json();}).then(function(d){var box=document.getElementById('status-box');box.className='status-box '+(d.status||'idle');document.getElementById('status-text').textContent=d.status||'idle';document.getElementById('progress-text').textContent=d.progress||'';document.getElementById('message-text').textContent=d.message||'';var btn=document.getElementById('build-btn');if(d.status==='running'){btn.disabled=true;btn.textContent='Building...';if(!si)si=setInterval(refreshStatus,2000);}else{btn.disabled=false;btn.textContent='Build Semantic 3D Map';if(si){clearInterval(si);si=null;}if(d.status==='done'&&renderer)loadPointCloud('rgb');}}).catch(function(){});}
refreshStatus();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/upload", methods=["POST"])
def upload():
    tmp_dir = os.path.expanduser("~/semantic_upload")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)
    files = request.files.getlist("images")
    for i, f in enumerate(files):
        f.save(os.path.join(tmp_dir, f"img_{i:03d}.jpg"))
    update_status("ready", f"Uploaded {len(files)} images. Click Build!", f"{len(files)} images ready")
    return redirect("/")


@app.route("/upload_video", methods=["POST"])
def upload_video():
    tmp_dir = os.path.expanduser("~/semantic_upload")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)
    f = request.files["video"]
    video_path = os.path.join(tmp_dir, "video.mp4")
    f.save(video_path)
    max_frames = int(request.form.get("max_frames", 60))
    interval = float(request.form.get("interval", 0.5))
    n, err = extract_frames(video_path, tmp_dir, max_frames, interval)
    if os.path.exists(video_path):
        os.remove(video_path)
    if err:
        update_status("error", f"Video failed: {err}", "Try images instead")
    else:
        update_status("ready", f"Extracted {n} frames. Click Build!", f"{n} frames ready")
    return redirect("/")


@app.route("/build", methods=["POST"])
def build():
    img_dir = os.path.expanduser("~/semantic_upload")
    if not os.path.exists(img_dir):
        update_status("error", "No images uploaded!", "")
        return redirect("/")
    # Use multiprocessing - separate CUDA context, no segfault!
    p = multiprocessing.Process(target=run_build, args=(img_dir,))
    p.daemon = True
    p.start()
    update_status("running", "", "Starting build...")
    return redirect("/")


@app.route("/api/status")
def api_status():
    return jsonify(read_status())


@app.route("/api/map_exists")
def api_map_exists():
    meta = os.path.expanduser("~/semantic_map_output/map_metadata.json")
    return jsonify({"exists": os.path.exists(meta)})


@app.route("/api/pointcloud")
def api_pointcloud():
    mode = request.args.get("mode", "rgb")
    out_dir = os.path.expanduser("~/semantic_map_output")
    view_npz = os.path.join(out_dir, "semantic_map_view.npz")
    full_npz = os.path.join(out_dir, "semantic_map.npz")
    meta_path = os.path.join(out_dir, "map_metadata.json")
    if not os.path.exists(view_npz) and not os.path.exists(full_npz):
        return jsonify({"error": "No map data!"}), 404
    npz_path = view_npz if os.path.exists(view_npz) else full_npz
    data = np.load(npz_path, allow_pickle=True)
    points = data["points"].astype(np.float32)
    colors = data["colors"].astype(np.float32)
    labels = data.get("labels", None)
    max_pts = 200000
    if len(points) > max_pts:
        stride = max(1, len(points) // max_pts)
        points = points[::stride]
        colors = colors[::stride]
        if labels is not None:
            labels = labels[::stride]
    legend = []
    if mode == "semantic" and labels is not None:
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
        class_colors = meta.get("class_colors", {})
        unique_labels = np.unique(labels)
        np.random.seed(42)
        lcm = {}
        for l in unique_labels:
            ls = str(l)
            if ls in class_colors:
                lcm[l] = class_colors[ls]
            else:
                lcm[l] = np.random.uniform(0.2, 1.0, 3).tolist()
        colors = np.array([lcm.get(int(l), [0.5,0.5,0.5]) for l in labels], dtype=np.float32)
        counter = Counter(labels.tolist())
        ln = data.get("label_names", None)
        for l in unique_labels:
            count = counter.get(int(l), 0)
            name = f"class_{l}"
            if ln is not None:
                idx = np.where(labels == l)[0]
                if len(idx) > 0:
                    name = str(ln[idx[0]])
            legend.append({"name": name, "count": count, "color": lcm.get(int(l), [0.5,0.5,0.5])})
        legend.sort(key=lambda x: -x["count"])
    result = {"points": points.reshape(-1).tolist(), "colors": colors.reshape(-1).tolist(), "num_points": len(points)}
    if legend:
        result["legend"] = legend
    return jsonify(result)


@app.route("/download/<filename>")
def download(filename):
    path = os.path.join(os.path.expanduser("~/semantic_map_output"), filename)
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    return "File not found", 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False, threaded=True)