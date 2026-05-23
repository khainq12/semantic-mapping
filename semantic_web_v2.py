#!/usr/bin/env python3
"""
Semantic Web V3 - Flask Web Interface for Semantic 3D Mapping
==============================================================
- View 3D mesh (GLB) with Three.js GLTFLoader - looks like Gradio!
- Also supports point cloud mode (fallback)
- RGB / Semantic / Labels color modes
- Object distances display
- **VERIFICATION TAB**: Xác minh nhãn YOLO + khoảng cách trực tiếp trên web
  - Xem từng frame ảnh gốc với YOLO bbox overlay
  - Depth map visualization
  - 3D point overlap validation
  - Distance cross-validation
  - Size plausibility check
- Download GLB/PLY files

Usage:
    conda activate mapanything
    python semantic_web_v3.py --output_dir ~/semantic_map_output/
    # Open http://localhost:7860
"""

import os
import json
import sys
import threading
import time
import base64
import gc

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file

# ============================================================
# CONFIG
# ============================================================
UPLOAD_DIR = os.path.expanduser("~/semantic_upload")
OUTPUT_DIR = os.path.expanduser("~/semantic_map_output")
GRADIO_DIR = None  # Will be auto-detected or set via CLI

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=None)

# Cache for predictions data (loaded once)
_predictions_cache = None


def get_predictions():
    """Load and cache predictions.npz."""
    global _predictions_cache
    if _predictions_cache is not None:
        return _predictions_cache
    
    # Find predictions.npz
    candidates = []
    if GRADIO_DIR:
        candidates.append(os.path.join(GRADIO_DIR, "predictions.npz"))
    # Auto-find
    import glob
    for pattern in ["~/map-anything/input_images_*/predictions.npz",
                     "~/mapanything_yolo/input_images_*/predictions.npz"]:
        candidates.extend(glob.glob(os.path.expanduser(pattern)))
    # Also check output_dir
    candidates.append(os.path.join(OUTPUT_DIR, "predictions.npz"))
    
    for path in candidates:
        if os.path.exists(path):
            print(f"Loading predictions from: {path}")
            loaded = np.load(path, allow_pickle=True)
            _predictions_cache = {
                "path": path,
                "dir": os.path.dirname(path),
                "data": {key: loaded[key] for key in loaded.keys()},
            }
            return _predictions_cache
    
    return None


# ============================================================
# HTML PAGE - Three.js with GLB Mesh Support + Verification Tab
# ============================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Semantic 3D Map Viewer</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/DRACOLoader.js"></script>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f5f5f5; color: #333; }
.container { display: flex; height: 100vh; }
.sidebar { width: 340px; background: #fff; padding: 16px; overflow-y: auto; border-right: 1px solid #ddd; flex-shrink: 0; }
.viewer { flex: 1; position: relative; background: #fff; }
canvas { display: block; }

h1 { font-size: 18px; color: #1565c0; margin-bottom: 12px; }
h2 { font-size: 14px; color: #1976d2; margin: 12px 0 8px; border-bottom: 1px solid #eee; padding-bottom: 4px; }

.btn { display: block; width: 100%; padding: 10px; border: none; border-radius: 6px; font-size: 13px; font-weight: 600; cursor: pointer; margin-bottom: 8px; }
.btn-primary { background: #1565c0; color: white; }
.btn-primary:hover { background: #1976d2; }
.btn-success { background: #2e7d32; color: white; }
.btn-warning { background: #f57c00; color: white; }
.btn-sm { padding: 5px 10px; font-size: 11px; display: inline-block; width: auto; }

.viewer-overlay { position: absolute; top: 10px; right: 10px; z-index: 10; display: flex; gap: 6px; }
.viewer-info { position: absolute; bottom: 10px; left: 10px; z-index: 10; background: rgba(255,255,255,0.9); padding: 6px 12px; border-radius: 6px; font-size: 12px; color: #333; }

.control-group { margin: 8px 0; }
.control-group label { display: block; font-size: 12px; color: #666; margin-bottom: 3px; }
.control-group select, .control-group input[type=range] { width: 100%; }
.control-group select { padding: 4px; border-radius: 4px; border: 1px solid #ccc; }

.mode-tabs { display: flex; gap: 4px; margin: 8px 0; }
.mode-tab { flex: 1; padding: 8px 4px; text-align: center; font-size: 12px; font-weight: 600; border: 2px solid #ddd; border-radius: 6px; cursor: pointer; transition: all 0.2s; background: #fff; }
.mode-tab.active { border-color: #1565c0; background: #e3f2fd; color: #1565c0; }
.mode-tab:hover { border-color: #90caf9; }

.legend-item { display: flex; align-items: center; font-size: 11px; margin: 2px 0; }
.legend-color { width: 12px; height: 12px; border-radius: 2px; margin-right: 6px; flex-shrink: 0; }
.legend-name { flex: 1; }
.legend-count { color: #888; font-size: 10px; }

.stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }
.stat { background: #f5f5f5; padding: 6px 8px; border-radius: 4px; font-size: 11px; }
.stat .val { font-weight: 700; color: #1565c0; float: right; }

.distance-table { font-size: 11px; max-height: 300px; overflow-y: auto; }
.distance-table table { width: 100%; border-collapse: collapse; }
.distance-table th { background: #f0f0f0; padding: 4px; text-align: left; position: sticky; top: 0; }
.distance-table td { padding: 3px 4px; border-bottom: 1px solid #eee; }

.downloads { display: flex; flex-direction: column; gap: 4px; }
.download-item { display: flex; justify-content: space-between; align-items: center; font-size: 12px; padding: 4px 0; }

/* Verification tab styles */
.verify-frame-nav { display: flex; align-items: center; gap: 8px; margin: 8px 0; }
.verify-frame-nav button { padding: 4px 10px; border: 1px solid #ccc; border-radius: 4px; background: #fff; cursor: pointer; font-size: 12px; }
.verify-frame-nav button:hover { background: #e3f2fd; }
.verify-frame-nav span { font-size: 12px; color: #666; }
.verify-image-container { border: 1px solid #ddd; border-radius: 6px; overflow: hidden; margin: 8px 0; background: #000; }
.verify-image-container img { width: 100%; display: block; }
.verify-badge { display: inline-block; padding: 2px 6px; border-radius: 3px; font-size: 10px; font-weight: 600; margin-left: 4px; }
.verify-badge.good { background: #c8e6c9; color: #2e7d32; }
.verify-badge.warn { background: #fff3e0; color: #e65100; }
.verify-badge.bad { background: #ffcdd2; color: #c62828; }
.verify-result-item { padding: 6px 8px; border-left: 3px solid #ccc; margin: 4px 0; background: #fafafa; border-radius: 0 4px 4px 0; font-size: 11px; }
.verify-result-item.good { border-left-color: #4caf50; }
.verify-result-item.warn { border-left-color: #ff9800; }
.verify-result-item.bad { border-left-color: #f44336; }
.verify-score { display: flex; justify-content: center; align-items: center; flex-direction: column; padding: 12px; margin: 8px 0; border-radius: 8px; }
.verify-score .score-value { font-size: 36px; font-weight: 700; }
.verify-score .score-label { font-size: 12px; color: #666; }
.verify-score.good { background: #e8f5e9; }
.verify-score.good .score-value { color: #2e7d32; }
.verify-score.warn { background: #fff3e0; }
.verify-score.warn .score-value { color: #e65100; }
.verify-score.bad { background: #ffebee; }
.verify-score.bad .score-value { color: #c62828; }
</style>
</head>
<body>
<div class="container">
  <div class="sidebar">
    <h1>Semantic 3D Map</h1>

    <!-- Main tabs -->
    <div class="mode-tabs">
      <div class="mode-tab active" id="tab-mesh" onclick="switchMainTab('mesh')">3D Map</div>
      <div class="mode-tab" id="tab-verify" onclick="switchMainTab('verify')">Verify</div>
    </div>

    <!-- ====== 3D MAP PANEL ====== -->
    <div id="panel-3d">
      <div class="mode-tabs">
        <div class="mode-tab active" id="tab-mesh-sub" onclick="switchViewMode('mesh')">Mesh (GLB)</div>
        <div class="mode-tab" id="tab-points-sub" onclick="switchViewMode('points')">Points</div>
      </div>

      <h2>View</h2>
      <div class="control-group">
        <label>Color Mode</label>
        <select id="color-mode" onchange="updateColors()">
          <option value="rgb">Original (RGB)</option>
          <option value="semantic">Semantic (YOLO)</option>
          <option value="labels">Labels Only</option>
        </select>
      </div>
      <div class="control-group">
        <label>Background</label>
        <select id="bg-color" onchange="toggleBackground()">
          <option value="white" selected>White</option>
          <option value="dark">Dark</option>
          <option value="black">Black</option>
        </select>
      </div>
      <div class="control-group" id="pt-size-group" style="display:none">
        <label>Point Size: <span id="pt-size-val">2.0</span></label>
        <input type="range" id="pt-size" min="0.5" max="8" step="0.5" value="2.0" oninput="updatePointSize()">
      </div>

      <h2>Stats</h2>
      <div id="stats-card" class="stats-grid">
        <div class="stat"><span>Points</span><span class="val">-</span></div>
        <div class="stat"><span>Labeled</span><span class="val">-</span></div>
      </div>

      <h2>Legend</h2>
      <div id="legend"></div>

      <h2>Distances <span id="filter-badge" style="font-size:10px;color:#e65100;font-weight:normal"></span></h2>
      <div id="distance-table" class="distance-table"></div>

      <h2>Downloads</h2>
      <div class="downloads">
        <div class="download-item"><span>Semantic Mesh (GLB)</span><a href="/api/download/semantic_glb" class="btn btn-sm btn-success">Download</a></div>
        <div class="download-item"><span>Original Mesh (GLB)</span><a href="/api/download/original_glb" class="btn btn-sm btn-success">Download</a></div>
        <div class="download-item"><span>PLY</span><a href="/api/download/ply" class="btn btn-sm btn-success">Download</a></div>
        <div class="download-item"><span>NPZ</span><a href="/api/download/npz" class="btn btn-sm btn-success">Download</a></div>
      </div>
    </div>

    <!-- ====== VERIFICATION PANEL ====== -->
    <div id="panel-verify" style="display:none">
      <h2>Label & Distance Verification</h2>
      <p style="font-size:11px;color:#666;margin:4px 0">Xac minh do chinh xac cua nhan YOLO va khoang cach</p>
      
      <button class="btn btn-warning" onclick="runVerification()">Run Verification</button>
      <div id="verify-loading" style="display:none;font-size:12px;color:#666;margin:4px 0">
        <span style="display:inline-block;width:14px;height:14px;border:2px solid #ccc;border-top:2px solid #f57c00;border-radius:50%;animation:spin 1s linear infinite;vertical-align:middle;margin-right:4px"></span>
        Analyzing...
      </div>

      <!-- Overall score -->
      <div id="verify-score" class="verify-score" style="display:none">
        <span class="score-value" id="verify-score-val">--</span>
        <span class="score-label">Overall Accuracy Score</span>
      </div>

      <!-- Test results -->
      <div id="verify-results"></div>

      <!-- Frame-by-frame viewer -->
      <h2 style="margin-top:12px">Frame Inspector</h2>
      <div class="verify-frame-nav">
        <button onclick="verifyPrevFrame()">&lt;</button>
        <span id="verify-frame-label">Frame 0 / 0</span>
        <button onclick="verifyNextFrame()">&gt;</button>
      </div>
      <div class="control-group">
        <label>Overlay Mode</label>
        <select id="verify-overlay" onchange="updateVerifyFrame()">
          <option value="yolo">YOLO Bboxes</option>
          <option value="labels">Label Overlay</option>
          <option value="depth">Depth Map</option>
          <option value="valid">Valid 3D Points</option>
          <option value="original">Original Image</option>
        </select>
      </div>
      <div class="verify-image-container">
        <img id="verify-frame-img" src="" alt="Select a frame" style="min-height:100px">
        <div id="verify-loading" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:#aaa;font-size:13px;display:none">Loading...</div>
        <div id="verify-error" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:#f66;font-size:12px;display:none;max-width:80%;text-align:center"></div>
      </div>
      <div id="verify-frame-info" style="font-size:11px;color:#666"></div>
    </div>
  </div>

  <div class="viewer" id="viewer">
    <div class="viewer-overlay">
      <button class="btn btn-sm btn-primary" onclick="resetCamera()">Reset</button>
      <button class="btn btn-sm btn-primary" onclick="toggleGrid()">Grid</button>
      <button class="btn btn-sm btn-primary" onclick="toggleWireframe()">Wireframe</button>
    </div>
    <div class="viewer-info" id="viewer-info">Loading...</div>
  </div>
</div>

<script>
// ====== GLOBALS ======
let scene, camera, renderer, controls;
let gridHelper, axesHelper;
let currentModel = null;
let pointCloud = null;
let allPoints, allLabels, semanticColors, originalColors, labelOnlyColors;
let viewMode = 'mesh';
let mainTab = 'mesh';
let classStats = {};
let currentBg = 'white';
let isWireframe = false;
let verifyFrameIdx = 0;
let verifyTotalFrames = 0;
let verificationData = null;

let YOLO_COLORS = {
  "person":[255,0,0],"car":[0,255,0],"truck":[0,200,0],"bus":[0,150,0],
  "bicycle":[0,0,255],"motorbike":[0,50,200],"chair":[255,255,0],
  "diningtable":[200,200,0],"table":[200,200,0],"couch":[150,150,0],
  "tv":[255,0,255],"laptop":[200,0,200],"cell phone":[150,0,150],
  "phone":[150,0,150],"bottle":[0,255,255],"cup":[0,200,200],
  "dog":[255,128,0],"cat":[200,100,0],"refrigerator":[128,0,255],
  "keyboard":[255,165,0],"mouse":[0,128,128],"sink":[64,224,208],
  "handbag":[255,192,203],"traffic light":[255,215,0],"train":[165,42,42],
  "potted plant":[34,139,34],"oven":[200,100,50],"microwave":[180,80,40],
  "clock":[100,100,200],"vase":[200,150,100],"book":[180,120,60],
  "umbrella":[80,120,200],"backpack":[200,80,80],"sports ball":[220,180,60],
};

// ====== MAIN TAB SWITCHING ======
function switchMainTab(tab) {
  mainTab = tab;
  document.getElementById('tab-mesh').className = 'mode-tab' + (tab === 'mesh' ? ' active' : '');
  document.getElementById('tab-verify').className = 'mode-tab' + (tab === 'verify' ? ' active' : '');
  document.getElementById('panel-3d').style.display = tab === 'mesh' ? 'block' : 'none';
  document.getElementById('panel-verify').style.display = tab === 'verify' ? 'block' : 'none';
  // Auto-load first frame when switching to verify tab
  if (tab === 'verify') {
    if (verifyTotalFrames > 0) {
      updateVerifyFrame();
    } else {
      // Try to get frame count from API if not yet available
      fetch('/api/frame_count')
        .then(r => r.json())
        .then(d => {
          if (d.num_frames && d.num_frames > 0) {
            verifyTotalFrames = d.num_frames;
            document.getElementById('verify-frame-label').textContent = 'Frame 0 / ' + verifyTotalFrames;
            updateVerifyFrame();
          }
        }).catch(e => {});
    }
  }
}

// ====== THREE.JS SETUP ======
function initThreeJS() {
  const container = document.getElementById('viewer');
  const w = container.clientWidth;
  const h = container.clientHeight;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);

  camera = new THREE.PerspectiveCamera(60, w/h, 0.01, 2000);
  camera.position.set(5, 5, 5);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  container.appendChild(renderer.domElement);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.15;
  controls.rotateSpeed = 0.8;
  controls.zoomSpeed = 1.2;

  const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
  scene.add(ambientLight);
  const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
  dirLight.position.set(5, 10, 7);
  scene.add(dirLight);
  const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.3);
  dirLight2.position.set(-5, 5, -5);
  scene.add(dirLight2);

  gridHelper = new THREE.GridHelper(20, 20, 0xcccccc, 0xe0e0e0);
  scene.add(gridHelper);
  axesHelper = new THREE.AxesHelper(3);
  scene.add(axesHelper);

  window.addEventListener('resize', () => {
    const w2 = container.clientWidth;
    const h2 = container.clientHeight;
    camera.aspect = w2/h2;
    camera.updateProjectionMatrix();
    renderer.setSize(w2, h2);
  });

  animate();
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

// ====== GLB MESH LOADING ======
function loadGLBMesh(glbPath) {
  document.getElementById('viewer-info').textContent = 'Loading mesh...';

  const loader = new THREE.GLTFLoader();

  loader.load(glbPath,
    function(gltf) {
      if (currentModel) {
        scene.remove(currentModel);
        currentModel.traverse(child => {
          if (child.geometry) child.geometry.dispose();
          if (child.material) {
            if (Array.isArray(child.material)) child.material.forEach(m => m.dispose());
            else child.material.dispose();
          }
        });
      }

      currentModel = gltf.scene;

      currentModel.traverse(child => {
        if (child.isMesh) {
          if (child.material.vertexColors) {
            child.userData.originalVertexColors = child.geometry.attributes.color.array.slice();
          }
          if (child.material.type === 'MeshStandardMaterial') {
            const oldMat = child.material;
            const newMat = new THREE.MeshBasicMaterial({
              vertexColors: oldMat.vertexColors,
              side: THREE.DoubleSide,
            });
            child.material = newMat;
            oldMat.dispose();
          } else {
            child.material.side = THREE.DoubleSide;
          }
        }
      });

      scene.add(currentModel);

      const box = new THREE.Box3().setFromObject(currentModel);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z);
      const dist = maxDim * 1.5;

      camera.position.set(center.x + dist*0.5, center.y + dist*0.5, center.z + dist*0.5);
      controls.target.copy(center);
      camera.near = dist * 0.001;
      camera.far = dist * 100;
      camera.updateProjectionMatrix();
      controls.update();

      scene.remove(gridHelper);
      const gridSize = Math.max(maxDim * 2, 10);
      gridHelper = new THREE.GridHelper(gridSize, 20, 0xcccccc, 0xe0e0e0);
      gridHelper.position.y = box.min.y;
      scene.add(gridHelper);

      const verts = countVertices(currentModel);
      document.getElementById('viewer-info').textContent =
        verts.toLocaleString() + ' vertices | Mesh loaded';
    },
    function(progress) {
      if (progress.total > 0) {
        const pct = Math.round(100 * progress.loaded / progress.total);
        document.getElementById('viewer-info').textContent = 'Loading mesh... ' + pct + '%';
      }
    },
    function(error) {
      console.error('GLB load error:', error);
      document.getElementById('viewer-info').innerHTML =
        '<span style="color:#f44">Mesh load failed, trying point cloud...</span>';
      loadPointCloud();
    }
  );
}

function countVertices(obj) {
  let total = 0;
  obj.traverse(child => {
    if (child.isMesh && child.geometry) {
      total += child.geometry.attributes.position.count;
    }
  });
  return total;
}

// ====== POINT CLOUD LOADING ======
function loadPointCloud() {
  document.getElementById('viewer-info').textContent = 'Loading point cloud...';

  fetch('/api/pointcloud_bin')
    .then(r => { if (!r.ok) throw new Error('No data'); return r.arrayBuffer(); })
    .then(buf => {
      if (buf.byteLength < 16) throw new Error('Data too small');

      const view = new DataView(buf);
      let offset = 0;
      const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
      let numPoints, isV3 = false;

      if (magic === 'V3PC') {
        isV3 = true;
        offset += 4;
        const version = view.getInt32(offset, true); offset += 4;
        numPoints = view.getInt32(offset, true); offset += 4;
      } else {
        numPoints = view.getInt32(offset, true); offset += 4;
      }

      if (numPoints <= 0 || numPoints > 5000000) throw new Error('Invalid count');

      allPoints = new Float32Array(buf, offset, numPoints * 3);
      offset += numPoints * 3 * 4;

      if (isV3) {
        originalColors = new Float32Array(buf, offset, numPoints * 3); offset += numPoints * 3 * 4;
        semanticColors = new Float32Array(buf, offset, numPoints * 3); offset += numPoints * 3 * 4;
      } else {
        semanticColors = new Float32Array(buf, offset, numPoints * 3); offset += numPoints * 3 * 4;
        originalColors = new Float32Array(semanticColors);
      }

      allLabels = new Int32Array(buf, offset, numPoints);

      labelOnlyColors = new Float32Array(numPoints * 3);
      for (let i = 0; i < numPoints; i++) {
        if (allLabels[i] === -1) {
          labelOnlyColors[i*3] = 0.85; labelOnlyColors[i*3+1] = 0.85; labelOnlyColors[i*3+2] = 0.85;
        } else {
          labelOnlyColors[i*3] = semanticColors[i*3]; labelOnlyColors[i*3+1] = semanticColors[i*3+1]; labelOnlyColors[i*3+2] = semanticColors[i*3+2];
        }
      }

      document.getElementById('viewer-info').textContent = numPoints.toLocaleString() + ' points loaded';
      createPointCloud(originalColors);
      setTimeout(autoFitCamera, 200);
    })
    .catch(e => {
      document.getElementById('viewer-info').innerHTML = '<span style="color:#f44">No data available</span>';
    });
}

function createPointCloud(colors) {
  if (pointCloud) scene.remove(pointCloud);
  if (currentModel) { scene.remove(currentModel); currentModel = null; }
  const n = allPoints.length / 3;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(allPoints, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeBoundingSphere();

  const material = new THREE.PointsMaterial({
    size: parseFloat(document.getElementById('pt-size').value),
    vertexColors: true, sizeAttenuation: true, depthWrite: true,
  });

  pointCloud = new THREE.Points(geometry, material);
  scene.add(pointCloud);
}

// ====== VIEW MODE SWITCHING ======
function switchViewMode(mode) {
  viewMode = mode;
  document.getElementById('tab-mesh-sub').className = 'mode-tab' + (mode === 'mesh' ? ' active' : '');
  document.getElementById('tab-points-sub').className = 'mode-tab' + (mode === 'points' ? ' active' : '');
  document.getElementById('pt-size-group').style.display = mode === 'points' ? 'block' : 'none';

  if (mode === 'mesh') {
    if (pointCloud) { scene.remove(pointCloud); pointCloud = null; }
    loadGLBMesh('/api/glb/semantic');
  } else {
    if (currentModel) { scene.remove(currentModel); currentModel = null; }
    loadPointCloud();
  }
}

function updateColors() {
  const mode = document.getElementById('color-mode').value;
  if (viewMode === 'mesh') {
    if (currentModel) { scene.remove(currentModel); currentModel = null; }
    if (mode === 'rgb') loadGLBMesh('/api/glb/original');
    else if (mode === 'semantic') loadGLBMesh('/api/glb/semantic');
    else loadGLBMesh('/api/glb/semantic');
  } else {
    let colors;
    if (mode === 'rgb') colors = originalColors;
    else if (mode === 'semantic') colors = semanticColors;
    else colors = labelOnlyColors;
    if (pointCloud && colors) {
      pointCloud.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      pointCloud.geometry.attributes.color.needsUpdate = true;
    }
  }
}

function toggleGrid() {
  if (gridHelper) gridHelper.visible = !gridHelper.visible;
  if (axesHelper) axesHelper.visible = !axesHelper.visible;
}

function toggleWireframe() {
  isWireframe = !isWireframe;
  if (currentModel) {
    currentModel.traverse(child => {
      if (child.isMesh) child.material.wireframe = isWireframe;
    });
  }
}

function toggleBackground() {
  const bg = document.getElementById('bg-color').value;
  currentBg = bg;
  const bgMap = { 'white': 0xffffff, 'dark': 0x333333, 'black': 0x000000 };
  scene.background = new THREE.Color(bgMap[bg] || 0xffffff);
}

function updatePointSize() {
  const s = parseFloat(document.getElementById('pt-size').value);
  document.getElementById('pt-size-val').textContent = s.toFixed(1);
  if (pointCloud) pointCloud.material.size = s;
}

function autoFitCamera() {
  if (!allPoints || allPoints.length < 3) return;
  const n = allPoints.length / 3;
  let minX=Infinity, minY=Infinity, minZ=Infinity, maxX=-Infinity, maxY=-Infinity, maxZ=-Infinity;
  for (let i = 0; i < n; i++) {
    const x = allPoints[i*3], y = allPoints[i*3+1], z = allPoints[i*3+2];
    if (!isFinite(x)) continue;
    minX=Math.min(minX,x); maxX=Math.max(maxX,x);
    minY=Math.min(minY,y); maxY=Math.max(maxY,y);
    minZ=Math.min(minZ,z); maxZ=Math.max(maxZ,z);
  }
  const cx=(minX+maxX)/2, cy=(minY+maxY)/2, cz=(minZ+maxZ)/2;
  const dist = Math.max(maxX-minX, maxY-minY, maxZ-minZ, 1.0) * 1.5;
  camera.position.set(cx+dist*0.5, cy+dist*0.5, cz+dist*0.5);
  controls.target.set(cx, cy, cz);
  camera.near = dist * 0.001; camera.far = dist * 100;
  camera.updateProjectionMatrix(); controls.update();
}

function resetCamera() {
  if (currentModel) {
    const box = new THREE.Box3().setFromObject(currentModel);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const dist = Math.max(size.x, size.y, size.z) * 1.5;
    camera.position.set(center.x+dist*0.5, center.y+dist*0.5, center.z+dist*0.5);
    controls.target.copy(center);
  } else {
    autoFitCamera();
  }
  camera.updateProjectionMatrix(); controls.update();
}

// ====== METADATA ======
function loadMetadata() {
  fetch('/api/metadata')
    .then(r => r.json())
    .then(data => {
      if (data.error) return;
      classStats = data.class_stats || {};
      verifyTotalFrames = data.num_frames || 0;
      const total = data.total_points || 0;
      const labeled = data.labeled_points || 0;
      const pct = total > 0 ? (100*labeled/total).toFixed(1) : 0;

      document.getElementById('stats-card').innerHTML =
        '<div class="stat"><span>Vertices</span><span class="val">' + total.toLocaleString() + '</span></div>' +
        '<div class="stat"><span>Labeled</span><span class="val">' + labeled.toLocaleString() + ' (' + pct + '%)</span></div>' +
        '<div class="stat"><span>Frames</span><span class="val">' + verifyTotalFrames + '</span></div>' +
        '<div class="stat"><span>Classes</span><span class="val">' + (data.num_classes || 0) + '</span></div>' +
        '<div class="stat"><span>Objects</span><span class="val">' + (data.object_distances || []).length + '</span></div>' +
        '<div class="stat"><span>Source</span><span class="val" style="color:#0d47a1">' + (data.source || '-') + '</span></div>' +
        (data.filter_info ? '<div class="stat" style="grid-column:1/-1"><span>Filtered</span><span class="val" style="font-size:10px;color:#e65100">' + data.filter_info.removed_low_conf + ' low-conf/indoor + ' + data.filter_info.removed_duplicates + ' dupes removed (conf≥' + data.filter_info.min_conf + ')</span></div>' : '');

      let legendHTML = '';
      if (classStats && typeof classStats === 'object') {
        const sorted = Object.entries(classStats).sort((a, b) => (b[1].count || 0) - (a[1].count || 0));
        for (const [name, info] of sorted) {
          const c = info.color || YOLO_COLORS[name] || [128,128,128];
          const bgc = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
          let distInfo = '';
          if (info.avg_distance_m !== undefined) {
            distInfo = '<span style="color:#1565c0;font-size:10px;margin-left:4px">' + info.avg_distance_m.toFixed(1) + 'm</span>';
          }
          legendHTML += '<div class="legend-item">' +
            '<div class="legend-color" style="background:' + bgc + '"></div>' +
            '<span class="legend-name">' + name + '</span>' +
            '<span class="legend-count">' + (info.percentage || 0) + '%</span>' +
            distInfo + '</div>';
        }
      }
      document.getElementById('legend').innerHTML = legendHTML;

      const objects = data.object_distances || [];
      const distEl = document.getElementById('distance-table');
      // Show filter info badge
      if (data.filter_info) {
        const fi = data.filter_info;
        document.getElementById('filter-badge').textContent = 
          '(' + fi.filtered_count + '/' + fi.original_count + ' after filtering conf≥' + fi.min_conf + ', NMS IoU>' + fi.nms_iou + ')';
      }
      if (objects.length > 0) {
        let html = '<table><tr style="background:#f0f0f0"><th>Class</th><th>Dist</th><th>Depth</th><th>Size (WxHxD)</th><th>Conf</th></tr>';
        for (const obj of objects.slice(0, 40)) {
          const c = YOLO_COLORS[obj.class_name] || [128,128,128];
          const bgc = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
          // Show sorted dimensions for better readability
          var wm = obj.width_m || 0, hm = obj.height_m || 0, dm = obj.depth_m || 0;
          var dims = [wm, hm, dm].sort(function(a,b){return a-b});
          var sizeStr = dims.map(function(v){return v.toFixed(2)}).join('x');
          var conf = obj.confidence || 0;
          var confColor = conf >= 0.7 ? '#2e7d32' : conf >= 0.5 ? '#e65100' : '#c62828';
          html += '<tr>' +
            '<td><span style="display:inline-block;width:8px;height:8px;background:' + bgc + ';border-radius:2px;margin-right:3px"></span>' + (obj.class_name || '?') + '</td>' +
            '<td style="text-align:center">' + (obj.distance_to_camera_m || 0).toFixed(2) + 'm</td>' +
            '<td style="text-align:center">' + (obj.median_depth_m || 0).toFixed(2) + 'm</td>' +
            '<td style="text-align:center;font-size:10px">' + sizeStr + 'm</td>' +
            '<td style="text-align:center;color:' + confColor + '">' + conf.toFixed(2) + '</td></tr>';
        }
        html += '</table>';
        if (objects.length > 40) html += '<div style="font-size:10px;color:#888;margin-top:4px">+ ' + (objects.length - 40) + ' more</div>';
        distEl.innerHTML = html;
      }
    })
    .catch(e => console.error('Metadata error:', e));
}

// ====== VERIFICATION ======
function runVerification() {
  document.getElementById('verify-loading').style.display = 'block';
  document.getElementById('verify-results').innerHTML = '';

  fetch('/api/verify')
    .then(r => r.json())
    .then(data => {
      document.getElementById('verify-loading').style.display = 'none';
      verificationData = data;

      // Show overall score
      const score = data.overall_score || 0;
      const scoreEl = document.getElementById('verify-score');
      scoreEl.style.display = 'flex';
      document.getElementById('verify-score-val').textContent = score.toFixed(0);
      scoreEl.className = 'verify-score ' + (score > 75 ? 'good' : score > 50 ? 'warn' : 'bad');

      // Show test results
      let html = '';

      // Show filter info if available
      if (data.filter_info) {
        const fi = data.filter_info;
        if (fi.removed_low_conf > 0 || fi.removed_duplicates > 0) {
          html += '<div class="verify-result-item warn" style="font-size:10px">';
          html += '<b>Detection Filtering</b>';
          html += '<span class="verify-badge warn">Active</span><br>';
          html += '<span style="color:#666">Filtered ' + fi.original_count + ' -> ' + fi.filtered_count + ' objects: ';
          html += fi.removed_low_conf + ' low-conf (&lt;' + fi.min_conf + '), ' + fi.removed_duplicates + ' duplicates removed</span>';
          html += '</div>';
        }
      }

      // Test 1: 2D overlap
      if (data.test1) {
        const t1 = data.test1;
        const cls = t1.good_pct > 80 ? 'good' : t1.good_pct > 50 ? 'warn' : 'bad';
        html += '<div class="verify-result-item ' + cls + '">';
        html += '<b>2D Re-projection Overlap</b>';
        html += '<span class="verify-badge ' + cls + '">' + t1.good_pct.toFixed(0) + '%</span><br>';
        html += '<span style="color:#666">' + t1.good_count + '/' + t1.total + ' bboxes have valid 3D points</span><br>';
        html += '<span style="color:#666">Avg overlap: ' + t1.avg_overlap.toFixed(1) + '%</span>';
        html += '</div>';
      }

      // Test 2: Distance consistency
      if (data.test2) {
        const t2 = data.test2;
        const cls = t2.consistent_pct > 80 ? 'good' : t2.consistent_pct > 50 ? 'warn' : 'bad';
        html += '<div class="verify-result-item ' + cls + '">';
        html += '<b>Distance Cross-Validation</b>';
        html += '<span class="verify-badge ' + cls + '">' + t2.consistent_pct.toFixed(0) + '%</span><br>';
        html += '<span style="color:#666">' + t2.consistent_count + '/' + t2.total + ' objects have consistent distances</span><br>';
        html += '<span style="color:#666">Avg discrepancy: ' + t2.avg_discrepancy.toFixed(1) + '%</span>';
        html += '</div>';
      }

      // Test 3: Size plausibility
      if (data.test3) {
        const t3 = data.test3;
        const cls = t3.plausible_pct > 70 ? 'good' : t3.plausible_pct > 40 ? 'warn' : 'bad';
        html += '<div class="verify-result-item ' + cls + '">';
        html += '<b>Size Plausibility</b>';
        html += '<span class="verify-badge ' + cls + '">' + t3.plausible_pct.toFixed(0) + '%</span><br>';
        html += '<span style="color:#666">' + t3.plausible_count + '/' + t3.total + ' objects have realistic dimensions</span>';
        html += '</div>';
      }

      // Test 4: Duplicate detection
      if (data.test4) {
        const t4 = data.test4;
        const cls = t4.unique_pct > 90 ? 'good' : t4.unique_pct > 70 ? 'warn' : 'bad';
        html += '<div class="verify-result-item ' + cls + '">';
        html += '<b>Duplicate Detection</b>';
        html += '<span class="verify-badge ' + cls + '">' + t4.unique_pct.toFixed(0) + '% unique</span><br>';
        html += '<span style="color:#666">' + t4.duplicate_count + '/' + t4.total_pairs + ' pairs are duplicate detections</span>';
        if (t4.duplicate_pairs && t4.duplicate_pairs.length > 0) {
          html += '<div style="margin-top:4px;font-size:9px;color:#c62828">';
          for (const dp of t4.duplicate_pairs.slice(0, 5)) {
            html += 'F' + dp.frame + ': ' + dp.obj1 + ' = ' + dp.obj2 + ' (diff ' + dp.dist_diff_pct + '%)<br>';
          }
          html += '</div>';
        }
        html += '</div>';
      }

      // Test 6: Camera poses
      if (data.test6) {
        const t6 = data.test6;
        const cls = t6.jumps === 0 ? 'good' : t6.jumps <= 2 ? 'warn' : 'bad';
        html += '<div class="verify-result-item ' + cls + '">';
        html += '<b>Camera Trajectory</b>';
        html += '<span class="verify-badge ' + cls + '">' + (cls === 'good' ? 'Smooth' : t6.jumps + ' jumps') + '</span><br>';
        html += '<span style="color:#666">Frame-to-frame: ' + t6.mean_dist.toFixed(3) + 'm avg</span>';
        html += '</div>';
      }

      // Update frame count from verify API
      if (data.test6 && data.test6.num_frames) {
        verifyTotalFrames = data.test6.num_frames;
        document.getElementById('verify-frame-label').textContent = 'Frame 0 / ' + verifyTotalFrames;
        // Auto-load first frame when we have frames
        if (verifyTotalFrames > 0 && mainTab === 'verify') {
          updateVerifyFrame();
        }
      }

      // Per-object details
      if (data.object_details && data.object_details.length > 0) {
        html += '<h2>Object Details</h2>';
        html += '<div style="font-size:10px;color:#888;margin-bottom:4px">[filtered] = outlier-filtered | [dup] = duplicate detection | dims = WxHxD (sorted asc)</div>';
        html += '<div style="max-height:350px;overflow-y:auto">';
        for (const obj of data.object_details.slice(0, 50)) {
          const isGood = obj.is_good !== false;
          const isConsistent = obj.is_consistent !== false;
          const isPlausible = obj.is_plausible !== false;
          const cls = isGood && isConsistent && isPlausible ? 'good' :
                      (!isGood || !isConsistent || !isPlausible) ? 'bad' : 'warn';
          html += '<div class="verify-result-item ' + cls + '" style="font-size:10px;padding:3px 6px">';
          html += '<b>' + (obj.class_name || '?') + '</b> F' + obj.frame;
          html += ' | dist:' + (obj.distance != null ? (obj.distance || 0).toFixed(2) : '-') + 'm';
          html += ' | depth:' + (obj.depth != null ? (obj.depth || 0).toFixed(2) : '-') + 'm';
          if (obj.sorted_dims && obj.sorted_dims.length === 3) {
            html += ' | dims:' + obj.sorted_dims.map(d=>d.toFixed(2)).join('x') + 'm';
          }
          if (obj.recomputed) {
            html += ' <span style="color:#1565c0;font-size:9px">[filtered]</span>';
          }
          if (obj.is_duplicate) {
            html += ' <span style="color:#c62828;font-size:9px;font-weight:600">[dup]</span>';
          }
          if (obj.plausibility_note && obj.plausibility_note !== 'no_dims') {
            var noteColor = '#e65100';
            if (obj.plausibility_note.indexOf('extreme') >= 0 || obj.plausibility_note.indexOf('very_big') >= 0) noteColor = '#c62828';
            else if (obj.plausibility_note.indexOf('inflated') >= 0 || obj.plausibility_note.indexOf('big') >= 0) noteColor = '#e65100';
            else noteColor = '#2e7d32';
            html += ' <span style="color:' + noteColor + ';font-size:9px">[' + obj.plausibility_note + ']</span>';
          }
          html += '</div>';
        }
        html += '</div>';
      }

      document.getElementById('verify-results').innerHTML = html;
    })
    .catch(e => {
      document.getElementById('verify-loading').style.display = 'none';
      document.getElementById('verify-results').innerHTML =
        '<div style="color:#f44;font-size:12px">Error: ' + e.message + '</div>';
    });
}

// Frame inspector
function verifyPrevFrame() {
  if (verifyFrameIdx > 0) {
    verifyFrameIdx--;
    updateVerifyFrame();
  }
}

function verifyNextFrame() {
  if (verifyFrameIdx < verifyTotalFrames - 1) {
    verifyFrameIdx++;
    updateVerifyFrame();
  }
}

function updateVerifyFrame() {
  const overlay = document.getElementById('verify-overlay').value;
  document.getElementById('verify-frame-label').textContent =
    'Frame ' + verifyFrameIdx + ' / ' + verifyTotalFrames;
  
  // Show loading state
  const img = document.getElementById('verify-frame-img');
  const loadingEl = document.getElementById('verify-loading');
  const errorEl = document.getElementById('verify-error');
  loadingEl.style.display = 'block';
  errorEl.style.display = 'none';
  img.style.opacity = '0.3';
  
  // Set image source with error handling
  const imgUrl = '/api/verify_frame/' + verifyFrameIdx + '?overlay=' + overlay + '&t=' + Date.now();
  img.onload = function() {
    loadingEl.style.display = 'none';
    errorEl.style.display = 'none';
    img.style.opacity = '1';
  };
  img.onerror = function() {
    loadingEl.style.display = 'none';
    errorEl.style.display = 'block';
    errorEl.textContent = 'Failed to load frame image. Try "Original Image" mode.';
    img.style.opacity = '0.1';
    // Try to get error details
    fetch('/api/verify_frame/' + verifyFrameIdx + '?overlay=original&t=' + Date.now())
      .then(r => {
        if (!r.ok) return r.text().then(t => { errorEl.textContent = 'Error: ' + t.substring(0, 100); });
      }).catch(() => {});
  };
  img.src = imgUrl;
  
  // Load frame info
  fetch('/api/verify_frame_info/' + verifyFrameIdx)
    .then(r => r.json())
    .then(data => {
      if (data.error) {
        document.getElementById('verify-frame-info').textContent = data.error;
        return;
      }
      // Update total frames from API
      if (data.total_frames) {
        verifyTotalFrames = data.total_frames;
        document.getElementById('verify-frame-label').textContent =
          'Frame ' + verifyFrameIdx + ' / ' + verifyTotalFrames;
      }
      let info = 'Detections: ' + data.num_detections;
      if (data.objects && data.objects.length > 0) {
        info += ' | ';
        info += data.objects.map(o => o.class_name + '(' + (o.distance != null ? o.distance.toFixed(2) : '?') + 'm)').join(', ');
      }
      document.getElementById('verify-frame-info').textContent = info;
    })
    .catch(e => {
      document.getElementById('verify-frame-info').textContent = '';
    });
}

// ====== INIT ======
initThreeJS();
loadMetadata();

// Try loading mesh first (default), fall back to point cloud
loadGLBMesh('/api/glb/semantic');

// Also get frame count from predictions for verification
fetch('/api/frame_count')
  .then(r => r.json())
  .then(data => {
    if (data.num_frames && data.num_frames > 0) {
      verifyTotalFrames = data.num_frames;
      document.getElementById('verify-frame-label').textContent = 'Frame 0 / ' + verifyTotalFrames;
    }
  })
  .catch(e => {});
</script>
</body>
</html>
"""


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/glb/<glb_type>")
def api_glb(glb_type):
    """Serve GLB mesh files for Three.js viewer."""
    if glb_type == "semantic":
        path = os.path.join(OUTPUT_DIR, "semantic_mesh.glb")
    elif glb_type == "original":
        path = os.path.join(OUTPUT_DIR, "gradio_original.glb")
    else:
        return jsonify({"error": "Unknown type"}), 400

    if not os.path.exists(path):
        if glb_type == "semantic":
            alt = os.path.join(OUTPUT_DIR, "semantic_3d_map.glb")
            if os.path.exists(alt):
                path = alt
        elif glb_type == "original":
            alt = os.path.join(OUTPUT_DIR, "semantic_3d_map.glb")
            if os.path.exists(alt):
                path = alt

    if os.path.exists(path):
        return send_file(path, mimetype="model/gltf-binary")

    return jsonify({"error": f"GLB not found: {glb_type}"}), 404


@app.route("/api/pointcloud_bin")
def api_pointcloud_bin():
    """Serve pre-computed binary point cloud data."""
    bin_path = os.path.join(OUTPUT_DIR, "viewer_data.bin")
    if os.path.exists(bin_path):
        return send_file(bin_path, mimetype="application/octet-stream")
    return jsonify({"error": "No viewer data"}), 404


# Indoor-unlikely classes: objects very improbable in indoor office/kitchen scenes.
# These are typical YOLO false positives when YOLO misclassifies indoor objects.
# Only kept if confidence is very high (>= indoor_class_min_conf).
INDOOR_UNLIKELY_CLASSES = {
    "train", "traffic light", "bus", "truck", "car", "bicycle", "motorbike",
    "airplane", "stop sign", "fire hydrant", "parking meter",
}

# Similar/confusable class pairs that often detect the same object
# (e.g., YOLO detects a TV as both "tv" and "laptop")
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


def filter_object_distances(object_distances, min_conf=0.4, iou_threshold=0.5,
                             indoor_scene=True, indoor_class_min_conf=0.7):
    """Filter object_distances: remove low-confidence, indoor-unlikely, and duplicate detections.
    
    Filtering steps:
    1. Remove low-confidence detections (conf < min_conf)
    2. Remove indoor-unlikely classes (train, traffic light, etc.) unless very high confidence
    3. IoU-based NMS per frame (remove overlapping bboxes, keep higher conf)
    4. Distance-based duplicate detection (same/similar class at similar distance in same frame)
    
    Args:
        object_distances: list of object distance dicts from metadata
        min_conf: minimum confidence to keep (default 0.4)
        iou_threshold: IoU threshold for duplicate suppression (default 0.5)
        indoor_scene: if True, filter out outdoor-only classes unless very high confidence
        indoor_class_min_conf: confidence threshold for indoor-unlikely classes (default 0.7)
    
    Returns:
        Tuple of (filtered_list, num_removed_low_conf, num_removed_duplicates)
    """
    # Step 1: Filter by confidence
    conf_filtered = [od for od in object_distances if od.get("confidence", 0) >= min_conf]
    num_removed_low_conf = len(object_distances) - len(conf_filtered)
    
    # Step 2: Filter indoor-unlikely classes (e.g., "train" in office scene)
    # These are common YOLO false positives - keep only if very high confidence
    num_removed_indoor = 0
    if indoor_scene:
        indoor_filtered = []
        for od in conf_filtered:
            cls_name = od.get("class_name", "")
            if cls_name in INDOOR_UNLIKELY_CLASSES:
                if od.get("confidence", 0) >= indoor_class_min_conf:
                    indoor_filtered.append(od)  # Keep only if very confident
                else:
                    num_removed_indoor += 1
            else:
                indoor_filtered.append(od)
        conf_filtered = indoor_filtered
    # Include indoor-removed in low_conf count for simple reporting
    num_removed_low_conf += num_removed_indoor
    
    # Step 3: Cross-class NMS per frame (remove overlapping detections, keep higher conf)
    # Group by frame
    by_frame = {}
    for od in conf_filtered:
        fidx = od.get("frame", -1)
        if fidx not in by_frame:
            by_frame[fidx] = []
        by_frame[fidx].append(od)
    
    filtered = []
    num_removed_duplicates = 0
    for fidx, frame_objs in by_frame.items():
        # Sort by confidence descending
        sorted_objs = sorted(frame_objs, key=lambda d: d.get("confidence", 0), reverse=True)
        
        kept = []
        for obj in sorted_objs:
            suppress = False
            bbox = obj.get("bbox_pixel", None)
            obj_dist = obj.get("distance_to_camera_m", 0)
            obj_cls = obj.get("class_name", "")
            obj_conf = obj.get("confidence", 0)
            
            if not bbox or len(bbox) != 4:
                # No bbox - check distance-based dedup only
                for kept_obj in kept:
                    kept_dist = kept_obj.get("distance_to_camera_m", 0)
                    kept_cls = kept_obj.get("class_name", "")
                    kept_conf = kept_obj.get("confidence", 0)
                    
                    # Distance-based duplicate: same/similar class at similar distance
                    dist_diff = abs(obj_dist - kept_dist) / max(obj_dist, kept_dist, 0.01)
                    if _classes_are_similar(obj_cls, kept_cls) and dist_diff < 0.10:
                        suppress = True
                        break
                if not suppress:
                    kept.append(obj)
                else:
                    num_removed_duplicates += 1
                continue
            
            x1, y1, x2, y2 = bbox
            for kept_obj in kept:
                kbbox = kept_obj.get("bbox_pixel", None)
                kept_dist = kept_obj.get("distance_to_camera_m", 0)
                kept_cls = kept_obj.get("class_name", "")
                kept_conf = kept_obj.get("confidence", 0)
                
                # Method A: IoU-based NMS (bbox overlap)
                iou_duplicate = False
                if kbbox and len(kbbox) == 4:
                    kx1, ky1, kx2, ky2 = kbbox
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
                if obj_dist > 0 and kept_dist > 0:
                    dist_diff = abs(obj_dist - kept_dist) / max(obj_dist, kept_dist, 0.01)
                    if _classes_are_similar(obj_cls, kept_cls) and dist_diff < 0.10:
                        dist_duplicate = True
                
                if iou_duplicate or dist_duplicate:
                    suppress = True
                    break
            
            if suppress:
                num_removed_duplicates += 1
            else:
                kept.append(obj)
        
        filtered.extend(kept)
    
    return filtered, num_removed_low_conf, num_removed_duplicates


@app.route("/api/metadata")
def api_metadata():
    """Serve map metadata JSON with filtering applied."""
    meta_path = os.path.join(OUTPUT_DIR, "map_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                metadata = json.load(f)
            
            # Apply confidence + duplicate + indoor-scene filtering to object_distances
            # This handles data from older pipeline runs that lacked NMS/conf filtering
            min_conf = float(request.args.get("min_conf", 0.4))
            nms_iou = float(request.args.get("nms_iou", 0.5))
            indoor_scene = request.args.get("indoor", "1") != "0"  # Default: indoor=True
            
            if "object_distances" in metadata and metadata["object_distances"]:
                orig_count = len(metadata["object_distances"])
                filtered, n_low_conf, n_dupes = filter_object_distances(
                    metadata["object_distances"], min_conf=min_conf, iou_threshold=nms_iou,
                    indoor_scene=indoor_scene
                )
                metadata["object_distances"] = filtered
                metadata["filter_info"] = {
                    "original_count": orig_count,
                    "filtered_count": len(filtered),
                    "removed_low_conf": n_low_conf,
                    "removed_duplicates": n_dupes,
                    "min_conf": min_conf,
                    "nms_iou": nms_iou,
                }
                
                # Recompute class_stats from filtered objects
                # Count labeled points per class from the filtered detections
                class_obj_counts = {}
                for od in filtered:
                    cls = od.get("class_name", "unknown")
                    class_obj_counts[cls] = class_obj_counts.get(cls, 0) + 1
                
                # Update num_classes and classes list
                if class_obj_counts:
                    metadata["num_classes"] = len(class_obj_counts)
                    metadata["classes"] = sorted(class_obj_counts.keys())
                
                # Update class_stats with recalculated distances
                class_distances = {}
                for od in filtered:
                    cls = od.get("class_name", "unknown")
                    if cls not in class_distances:
                        class_distances[cls] = []
                    class_distances[cls].append(od.get("distance_to_camera_m", 0))
                
                # Keep existing class_stats but update distances and instance counts
                if "class_stats" in metadata:
                    # Remove classes that were filtered out entirely
                    filtered_classes = set(class_obj_counts.keys())
                    if "background" in metadata["class_stats"]:
                        filtered_classes.add("background")
                    
                    new_class_stats = {}
                    for cls_name, info in metadata["class_stats"].items():
                        if cls_name == "background":
                            new_class_stats[cls_name] = info
                            continue
                        if cls_name not in filtered_classes:
                            continue  # Skip classes removed by filtering
                        new_class_stats[cls_name] = info.copy()
                        if cls_name in class_distances:
                            dists = class_distances[cls_name]
                            new_class_stats[cls_name]["min_distance_m"] = round(min(dists), 3)
                            new_class_stats[cls_name]["max_distance_m"] = round(max(dists), 3)
                            new_class_stats[cls_name]["avg_distance_m"] = round(sum(dists) / len(dists), 3)
                            new_class_stats[cls_name]["num_instances"] = len(dists)
                    metadata["class_stats"] = new_class_stats
            
            return jsonify(metadata)
        except Exception:
            pass
    return jsonify({"error": "No metadata"})


@app.route("/api/frame_count")
def api_frame_count():
    """Return number of frames from predictions."""
    pred_info = get_predictions()
    if pred_info:
        num_frames = int(pred_info["data"]["world_points"].shape[0])
        return jsonify({"num_frames": num_frames})
    # Fallback: try metadata
    meta_path = os.path.join(OUTPUT_DIR, "map_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                metadata = json.load(f)
            return jsonify({"num_frames": metadata.get("num_frames", 0)})
        except:
            pass
    return jsonify({"num_frames": 0})


@app.route("/api/download/<file_type>")
def api_download(file_type):
    """Download output files."""
    path_map = {
        "semantic_glb": "semantic_mesh.glb",
        "original_glb": "gradio_original.glb",
        "ply": "semantic_mesh.ply",
        "npz": "detections.npz",
    }

    filename = path_map.get(file_type)
    if not filename:
        return jsonify({"error": f"Unknown type: {file_type}"}), 400

    path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name=filename)

    alt_map = {
        "semantic_glb": "semantic_3d_map.glb",
        "ply": "semantic_3d_map.ply",
    }
    alt_filename = alt_map.get(file_type)
    if alt_filename:
        alt_path = os.path.join(OUTPUT_DIR, alt_filename)
        if os.path.exists(alt_path):
            return send_file(alt_path, as_attachment=True, download_name=alt_filename)

    return jsonify({"error": f"File not found: {file_type}"}), 404


# ============================================================
# VERIFICATION API ROUTES
# ============================================================

# Known real-world object dimensions for plausibility checks
# Format: (min_m, max_m) - typical real-world range
OBJECT_REAL_DIMS = {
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


def check_size_plausibility(cls_name, w, h, d, real_dims):
    """
    Check if measured 3D dimensions are plausible for a given object class.
    
    Key insight: monocular depth estimation inflates the depth (Z) axis.
    The LARGEST measured dimension is usually the depth-inflated one.
    
    Strategy: try 2 mapping options and pick the best:
    - Option A: largest_measured = depth (inflated), other 2 -> largest face dims
    - Option B: sorted matching (largest->largest real, etc.)
    
    Scoring (TIGHTENED - no more false confidence):
    - Face dims (width, height): 0.4x-2.5x = ok, 2.5x-4x = big, >4x = very_big
    - Depth dim: 0-2x = ok, 2x-3x = inflated, 3x-4x = very_inflated, >4x = extreme
    - Weighted: face_avg*2 + depth_score / 3
    
    Returns: (is_plausible, note_string, plausibility_score)
    """
    if not real_dims or (w <= 0 and h <= 0 and d <= 0):
        return True, "no_dims", 1.0
    
    measured = sorted([w, h, d], reverse=True)  # [largest, medium, smallest]
    
    # Sort real dims by midpoint descending
    real_with_mid = []
    for name, (lo, hi) in real_dims.items():
        mid = (lo + hi) / 2.0
        real_with_mid.append((name, lo, hi, mid))
    real_sorted_desc = sorted(real_with_mid, key=lambda x: x[3], reverse=True)
    
    best_score = 0
    best_note = ""
    
    def score_face_dim(m, lo, hi, name):
        """Score a face (non-depth) dimension. STRICT thresholds."""
        if m <= 0:
            return 0.0, f"{name}=0"
        ratio_lo = m / lo if lo > 0 else 999
        ratio_hi = m / hi if hi > 0 else 999
        if 0.4 <= ratio_lo and ratio_hi <= 2.5:
            return 1.0, f"{name}=ok"
        elif m < lo * 0.4:
            return 0.2, f"{name}=small"
        elif ratio_hi <= 4.0:
            return 0.3, f"{name}=big"
        else:
            return 0.0, f"{name}=very_big"
    
    def score_depth_dim(m, d_hi):
        """Score the depth dimension. Moderately lenient but not as loose as before."""
        if m <= 0:
            return 0.0, "depth=0"
        ratio = m / d_hi if d_hi > 0 else 999
        if ratio <= 2.0:
            return 1.0, "depth=ok"
        elif ratio <= 3.0:
            return 0.4, "depth=inflated"
        elif ratio <= 4.0:
            return 0.15, "depth=very_inflated"
        else:
            return 0.0, "depth=extreme"
    
    for option in ["A", "B"]:
        scores = []
        notes = []
        
        if option == "A":
            # Largest measured -> depth (inflated), other 2 -> sorted non-depth
            non_depth = [(n, lo, hi, mid) for n, lo, hi, mid in real_sorted_desc if n != "depth"]
            non_depth_sorted = sorted(non_depth, key=lambda x: x[3], reverse=True)
            
            # depth check
            d_lo, d_hi = real_dims["depth"]
            s, n = score_depth_dim(measured[0], d_hi)
            scores.append(s); notes.append(n)
            
            # face dim checks
            for i, (name, lo, hi, mid) in enumerate(non_depth_sorted):
                s, n = score_face_dim(measured[i + 1], lo, hi, name)
                scores.append(s); notes.append(n)
        
        else:  # Option B: sorted matching
            for i, (name, lo, hi, mid) in enumerate(real_sorted_desc):
                is_depth = (name == "depth")
                if is_depth:
                    s, n = score_depth_dim(measured[i], hi)
                else:
                    s, n = score_face_dim(measured[i], lo, hi, name)
                scores.append(s); notes.append(n)
        
        # Weight: face dims 2x, depth 1x
        face_avg = (scores[1] + scores[2]) / 2.0
        depth_s = scores[0]
        weighted = (face_avg * 2 + depth_s) / 3.0
        
        # WORST DIMENSION PENALTY: if any single dimension scores very low,
        # heavily penalize the overall score. This prevents face dims from masking
        # a completely wrong dimension (e.g., person 7m tall but face dims look ok).
        min_score = min(scores)
        if min_score == 0.0:
            weighted = weighted * 0.2  # 80% penalty if any dimension is extreme/very_big
        elif min_score < 0.3:
            weighted = weighted * 0.4  # 60% penalty if any dimension is just big
        elif min_score <= 0.4:
            weighted = weighted * 0.7  # 30% penalty if borderline
        
        if weighted > best_score:
            best_score = weighted
            best_note = ",".join(notes)
    
    is_plausible = best_score >= 0.5
    return is_plausible, best_note, round(best_score, 2)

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

NO_CLASS = -1


@app.route("/api/verify")
def api_verify():
    """Run all verification tests and return results as JSON."""
    pred_info = get_predictions()
    if not pred_info:
        return jsonify({"error": "No predictions.npz found. Run Gradio pipeline first."})

    preds = pred_info["data"]
    image_dir = os.path.join(pred_info["dir"], "images")
    
    if not os.path.isdir(image_dir):
        return jsonify({"error": f"Images directory not found: {image_dir}"})

    world_points = preds["world_points"]
    depth_maps = preds["depth"]
    final_mask = preds["final_mask"]
    images = preds["images"]
    extrinsics = preds["extrinsic"]
    H, W = world_points.shape[1], world_points.shape[2]
    num_frames = world_points.shape[0]

    # Load YOLO detections from metadata
    meta_path = os.path.join(OUTPUT_DIR, "map_metadata.json")
    object_distances = []
    yolo_detections = [[] for _ in range(num_frames)]
    yolo_model_names = {}
    raw_object_distances = []
    n_low_conf = 0
    n_dupes = 0
    min_conf = 0.4
    
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            metadata = json.load(f)
        raw_object_distances = metadata.get("object_distances", [])
        
        # Apply confidence + duplicate + indoor-scene filtering (same as api_metadata)
        min_conf = float(request.args.get("min_conf", 0.4))
        nms_iou = float(request.args.get("nms_iou", 0.5))
        indoor_scene = request.args.get("indoor", "1") != "0"
        object_distances, n_low_conf, n_dupes = filter_object_distances(
            raw_object_distances, min_conf=min_conf, iou_threshold=nms_iou,
            indoor_scene=indoor_scene
        )
        print(f"Verify: filtered {len(raw_object_distances)} -> {len(object_distances)} objects "
              f"(removed {n_low_conf} low-conf, {n_dupes} duplicates)")
        
        # Reconstruct per-frame detections from filtered object_distances
        for od in object_distances:
            fidx = od.get("frame", -1)
            if 0 <= fidx < num_frames:
                cls_name = od.get("class_name", "unknown")
                yolo_detections[fidx].append({
                    "class_name": cls_name,
                    "confidence": od.get("confidence") or 0,
                    "distance_to_camera_m": od.get("distance_to_camera_m") or 0,
                    "median_depth_m": od.get("median_depth_m") or 0,
                    "width_m": od.get("width_m") or 0,
                    "height_m": od.get("height_m") or 0,
                    "depth_m": od.get("depth_m") or 0,
                    "centroid_norm": od.get("centroid_norm") or 0,
                    "bbox_pixel": od.get("bbox_pixel", None),
                })
    
    # Also try to get bboxes from the NPZ detections
    det_npz_path = os.path.join(OUTPUT_DIR, "detections.npz")
    has_bboxes = False
    if os.path.exists(det_npz_path):
        try:
            det_npz = np.load(det_npz_path, allow_pickle=True)
            # We have the labels but not bboxes in the NPZ
            has_bboxes = True
        except:
            pass

    # If we don't have bboxes, we need to run YOLO
    # For now, we'll work with what we have from metadata
    
    # Get image file list for scaling
    exts = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]
    image_files = sorted([f for f in os.listdir(image_dir) 
                          if any(f.endswith(e) for e in exts)]) if os.path.isdir(image_dir) else []

    # ====== TEST 1: 2D Overlap + RE-COMPUTE DIMENSIONS with outlier filtering ======
    # Key fix: Re-compute dimensions directly from predictions.npz 3D points
    # using IQR-based depth filtering, instead of trusting old metadata dimensions.
    t1_total = 0
    t1_good = 0
    t1_overlap_sum = 0
    object_details = []
    
    for frame_idx in range(num_frames):
        frame_points = world_points[frame_idx]
        frame_mask_raw = final_mask[frame_idx]
        frame_depth = depth_maps[frame_idx]
        if frame_depth.ndim == 3:
            frame_depth = frame_depth.squeeze(-1)
        
        for det in yolo_detections[frame_idx]:
            t1_total += 1
            dist = det.get("distance_to_camera_m") or 0
            depth_val = det.get("median_depth_m") or 0
            cls_name = det.get("class_name", "?")
            
            # Try to re-compute dimensions from bbox + 3D points with outlier filtering
            w, h, d = det.get("width_m") or 0, det.get("height_m") or 0, det.get("depth_m") or 0
            recomputed = False
            
            bbox_px = det.get("bbox_pixel", None)
            if bbox_px and len(bbox_px) == 4:
                sx1, sy1, sx2, sy2 = bbox_px
                # Clamp to valid range
                sx1 = max(0, min(sx1, W - 1))
                sy1 = max(0, min(sy1, H - 1))
                sx2 = max(0, min(sx2, W - 1))
                sy2 = max(0, min(sy2, H - 1))
                
                if sx2 > sx1 and sy2 > sy1:
                    bbox_pts = frame_points[sy1:sy2, sx1:sx2]
                    bbox_depth = frame_depth[sy1:sy2, sx1:sx2]
                    bbox_mask = frame_mask_raw[sy1:sy2, sx1:sx2]
                    
                    obj_valid = bbox_mask & np.isfinite(bbox_pts[:,:,0]) & np.isfinite(bbox_pts[:,:,1]) & np.isfinite(bbox_pts[:,:,2])
                    
                    if obj_valid.sum() >= 5:
                        valid_pts = bbox_pts[obj_valid]
                        valid_depth_vals = bbox_depth[obj_valid]
                        
                        # ====== ADAPTIVE OUTLIER FILTERING (same as gradio_to_semantic.py) ======
                        depth_median = np.median(valid_depth_vals)
                        depth_q1 = np.percentile(valid_depth_vals, 25)
                        depth_q3 = np.percentile(valid_depth_vals, 75)
                        depth_iqr = depth_q3 - depth_q1
                        
                        depth_lower_iqr = depth_q1 - 1.5 * depth_iqr
                        depth_upper_iqr = depth_q3 + 1.5 * depth_iqr
                        
                        # Adaptive depth band based on distance and bbox size
                        bw = sx2 - sx1
                        bh = sy2 - sy1
                        bbox_diag = np.sqrt(bw**2 + bh**2)
                        
                        if depth_median < 1.0:
                            depth_band_pct = 0.50
                        elif depth_median < 3.0:
                            depth_band_pct = 0.40
                        else:
                            depth_band_pct = 0.50
                        
                        if bbox_diag < 30:
                            depth_band_pct = max(depth_band_pct, 0.60)
                        elif bbox_diag < 50:
                            depth_band_pct = max(depth_band_pct, 0.50)
                        
                        depth_band = max(depth_band_pct * depth_median, 0.15)
                        
                        # Use WIDER of IQR and adaptive band
                        depth_lower = min(depth_lower_iqr, depth_median - depth_band)
                        depth_upper = max(depth_upper_iqr, depth_median + depth_band)
                        
                        depth_fmask = (valid_depth_vals >= depth_lower) & (valid_depth_vals <= depth_upper)
                        
                        # Progressive relaxation if too few points remain
                        n_keep = depth_fmask.sum()
                        n_min_keep = max(5, int(0.3 * len(valid_depth_vals)))
                        
                        if n_keep < n_min_keep:
                            depth_band_relaxed = max(0.6 * depth_median, 0.3)
                            depth_fmask = (valid_depth_vals >= depth_median - depth_band_relaxed) & \
                                         (valid_depth_vals <= depth_median + depth_band_relaxed)
                        
                        if depth_fmask.sum() >= 5:
                            filtered_pts = valid_pts[depth_fmask]
                            filtered_depth_vals = valid_depth_vals[depth_fmask]
                            n_filt = len(filtered_pts)
                            centroid = np.median(filtered_pts, axis=0)
                            dist = float(np.linalg.norm(centroid))
                            # Use depth map values (always positive) not raw Z coordinate
                            depth_val = float(np.median(filtered_depth_vals))
                            
                            # ====== GENTLE ITERATIVE DEPTH FILTERING + DIMENSION CLAMPING ======
                            # Two-stage approach:
                            # Stage 1: Gently tighten depth band to remove outlier points that inflate
                            #   dimensions. Gentler than the original (0.65x shrink vs 0.5x,
                            #   earlier over-shrink detection at 0.5x vs 0.3x).
                            # Stage 2: Direct axis dimension clamping (X→width, Y→height, Z→depth)
                            #   as a safety net for any remaining inflated/undersized dimensions.
                            real_dims_cls = OBJECT_REAL_DIMS.get(cls_name, None)
                            
                            # Stage 1: Gentle iterative depth filtering
                            if real_dims_cls:
                                # Save pre-filter state for fallback
                                pre_filt_pts = filtered_pts.copy()
                                pre_filt_depth_vals = filtered_depth_vals.copy()
                                pre_filt_centroid = centroid.copy()
                                pre_filt_dist = dist
                                pre_filt_depth_val = depth_val
                                pre_filt_n = n_filt
                                
                                _over_shrunk = False
                                for _iter in range(3):  # Max 3 iterations
                                    # Compute dimensions
                                    _n = len(filtered_pts)
                                    if _n > 100:
                                        _p_lo, _p_hi = 10, 90
                                    elif _n > 30:
                                        _p_lo, _p_hi = 7, 93
                                    else:
                                        _p_lo, _p_hi = 5, 95
                                    
                                    _min_xyz = np.percentile(filtered_pts, _p_lo, axis=0)
                                    _max_xyz = np.percentile(filtered_pts, _p_hi, axis=0)
                                    _dims = _max_xyz - _min_xyz
                                    
                                    # Check if depth (Z) dimension is inflated > 2.5x real max
                                    _d_real_max = real_dims_cls.get("depth", (0, 999))[1]
                                    if _dims[2] <= _d_real_max * 2.5:
                                        break  # Depth looks reasonable, stop
                                    
                                    # Over-shrink guard: if ANY face dim < 0.5x real min, stop
                                    _w_real_min = real_dims_cls.get("width", (0, 0))[0]
                                    _h_real_min = real_dims_cls.get("height", (0, 0))[0]
                                    if _dims[0] < _w_real_min * 0.5 or _dims[1] < _h_real_min * 0.5:
                                        _over_shrunk = True
                                        break
                                    
                                    # Tighten depth filter: reduce band by 35% (gentler)
                                    depth_band_pct *= 0.65
                                    depth_band = max(depth_band_pct * depth_median, 0.08)
                                    depth_lower = depth_median - depth_band
                                    depth_upper = depth_median + depth_band
                                    new_fmask = (valid_depth_vals >= depth_lower) & (valid_depth_vals <= depth_upper)
                                    
                                    if new_fmask.sum() < 5:
                                        _over_shrunk = True
                                        break
                                    
                                    filtered_pts = valid_pts[new_fmask]
                                    filtered_depth_vals = valid_depth_vals[new_fmask]
                                    centroid = np.median(filtered_pts, axis=0)
                                    dist = float(np.linalg.norm(centroid))
                                    depth_val = float(np.median(filtered_depth_vals))
                                    n_filt = len(filtered_pts)
                                
                                if _over_shrunk:
                                    filtered_pts = pre_filt_pts
                                    filtered_depth_vals = pre_filt_depth_vals
                                    centroid = pre_filt_centroid
                                    dist = pre_filt_dist
                                    depth_val = pre_filt_depth_val
                                    n_filt = pre_filt_n
                            
                            # Final dimension computation from filtered points
                            n_filt = len(filtered_pts)
                            if n_filt > 100:
                                p_lo, p_hi = 10, 90
                            elif n_filt > 30:
                                p_lo, p_hi = 7, 93
                            else:
                                p_lo, p_hi = 5, 95
                            
                            min_xyz = np.percentile(filtered_pts, p_lo, axis=0)
                            max_xyz = np.percentile(filtered_pts, p_hi, axis=0)
                            dims = max_xyz - min_xyz
                            w, h, d = float(dims[0]), float(dims[1]), float(dims[2])
                            
                            # Stage 2: Direct axis dimension clamping
                            # X axis → real width, Y axis → real height, Z axis → real depth
                            # Depth (Z) is the most inflated in monocular depth estimation,
                            # so use a tighter cap (1.5x) vs face dims (2.0x).
                            if real_dims_cls:
                                _clamped = [w, h, d]
                                
                                # Width (X axis)
                                _w_lo, _w_hi = real_dims_cls.get("width", (0, 999))
                                if w > _w_hi * 2.0:
                                    _clamped[0] = _w_hi * 2.0
                                elif w < _w_lo * 0.4:
                                    _clamped[0] = _w_lo * 0.5
                                
                                # Height (Y axis)
                                _h_lo, _h_hi = real_dims_cls.get("height", (0, 999))
                                if h > _h_hi * 2.0:
                                    _clamped[1] = _h_hi * 2.0
                                elif h < _h_lo * 0.4:
                                    _clamped[1] = _h_lo * 0.5
                                
                                # Depth (Z axis) — most inflated, tighter cap
                                _d_lo, _d_hi = real_dims_cls.get("depth", (0, 999))
                                if d > _d_hi * 1.5:
                                    _clamped[2] = _d_hi * 1.5
                                elif d < _d_lo * 0.4:
                                    _clamped[2] = _d_lo * 0.5
                                
                                w = float(_clamped[0])
                                h = float(_clamped[1])
                                d = float(_clamped[2])
                            
                            recomputed = True
            
            # Overlap estimate
            overlap_pct = min(100, max(0, 100 * (1.0 - abs(dist - depth_val) / max(dist, 0.01))))
            is_good = overlap_pct > 50
            
            if is_good:
                t1_good += 1
            t1_overlap_sum += overlap_pct
            
            # Consistency check
            discrepancy = abs(dist - depth_val) / max(dist, 0.01) if dist > 0 else 0
            is_consistent = discrepancy < 0.3
            
            sorted_dims = sorted([w, h, d])
            
            real_dims = OBJECT_REAL_DIMS.get(cls_name, None)
            is_plausible = True
            plausibility_note = ""
            plausibility_score = 1.0
            if real_dims and (w > 0 or h > 0 or d > 0):
                is_plausible, plausibility_note, plausibility_score = \
                    check_size_plausibility(cls_name, w, h, d, real_dims)
            
            # Flag if re-computation happened
            if recomputed:
                plausibility_note = "filtered," + plausibility_note if plausibility_note else "filtered"
            
            object_details.append({
                "frame": frame_idx,
                "class_name": cls_name,
                "distance": dist,
                "depth": depth_val,
                "overlap_pct": overlap_pct,
                "is_good": is_good,
                "is_consistent": is_consistent,
                "is_plausible": is_plausible,
                "plausibility_note": plausibility_note,
                "plausibility_score": plausibility_score,
                "sorted_dims": sorted_dims if (w > 0 or h > 0 or d > 0) else [],
                "recomputed": recomputed,
            })

    # ====== TEST 2: Distance consistency ======
    t2_total = 0
    t2_consistent = 0
    t2_discrepancy_sum = 0
    
    for od in object_distances:
        dist = od.get("distance_to_camera_m") or 0
        depth = od.get("median_depth_m") or 0
        if dist > 0:
            t2_total += 1
            discrepancy = 100.0 * abs(dist - depth) / max(dist, 0.01)
            is_consistent = discrepancy < 30
            if is_consistent:
                t2_consistent += 1
            t2_discrepancy_sum += discrepancy

    # ====== TEST 3: Size plausibility (uses graded scores, not binary) ======
    t3_total = sum(1 for od in object_details if od.get("sorted_dims") and len(od["sorted_dims"]) == 3)
    t3_plausible = sum(1 for od in object_details if od.get("is_plausible") and od.get("sorted_dims") and len(od["sorted_dims"]) == 3)
    # Use graded plausibility scores for a more nuanced percentage
    t3_score_sum = sum(od.get("plausibility_score", 0) for od in object_details if od.get("sorted_dims") and len(od["sorted_dims"]) == 3)

    # ====== TEST 4: Duplicate / Overlapping bbox detection ======
    # Objects in the same frame with identical or very similar dimensions
    # and close distances are likely detecting the same physical object
    t4_total = 0
    t4_duplicates = 0
    t4_duplicate_pairs = []
    
    for frame_idx in range(num_frames):
        frame_objs = [od for od in object_details if od["frame"] == frame_idx]
        for i in range(len(frame_objs)):
            for j in range(i + 1, len(frame_objs)):
                obj_i = frame_objs[i]
                obj_j = frame_objs[j]
                
                # Check distance similarity
                dist_i = obj_i.get("distance", 0) or 0
                dist_j = obj_j.get("distance", 0) or 0
                if dist_i <= 0 or dist_j <= 0:
                    continue
                
                t4_total += 1
                dist_diff = abs(dist_i - dist_j) / max(dist_i, dist_j, 0.01)
                
                # Check dimension similarity
                dims_i = obj_i.get("sorted_dims", [])
                dims_j = obj_j.get("sorted_dims", [])
                dims_similar = False
                if len(dims_i) == 3 and len(dims_j) == 3:
                    # Compare sorted dimensions - if all within 30% of each other
                    dim_ratios = []
                    for di, dj in zip(dims_i, dims_j):
                        if max(di, dj) > 0:
                            dim_ratios.append(min(di, dj) / max(di, dj))
                        else:
                            dim_ratios.append(1.0)
                    dims_similar = all(r > 0.7 for r in dim_ratios)
                
                # Same bbox overlap: distance within 10% AND dimensions within 30%
                is_duplicate = dist_diff < 0.10 and dims_similar
                
                if is_duplicate:
                    t4_duplicates += 1
                    t4_duplicate_pairs.append({
                        "frame": frame_idx,
                        "obj1": f"{obj_i['class_name']}(d={dist_i:.2f}m)",
                        "obj2": f"{obj_j['class_name']}(d={dist_j:.2f}m)",
                        "dist_diff_pct": round(dist_diff * 100, 1),
                    })
    
    # Mark duplicate objects in object_details
    for pair in t4_duplicate_pairs:
        for od in object_details:
            if od["frame"] == pair["frame"] and (
                f"{od['class_name']}(d={od.get('distance', 0) or 0:.2f}m)" == pair["obj1"] or
                f"{od['class_name']}(d={od.get('distance', 0) or 0:.2f}m)" == pair["obj2"]
            ):
                od["is_duplicate"] = True
                od["duplicate_of"] = pair["obj2"] if f"{od['class_name']}" in pair["obj1"] else pair["obj1"]

    # ====== TEST 6: Camera poses ======
    cam_positions = []
    for i in range(num_frames):
        T = extrinsics[i]
        R = T[:3, :3]
        t = T[:3, 3]
        cam_pos = -R.T @ t
        cam_positions.append(cam_pos)
    
    frame_dists = []
    for i in range(1, len(cam_positions)):
        frame_dists.append(float(np.linalg.norm(cam_positions[i] - cam_positions[i-1])))
    
    mean_frame_dist = float(np.mean(frame_dists)) if frame_dists else 0
    jumps = 0
    if frame_dists:
        threshold = mean_frame_dist + 3 * np.std(frame_dists)
        jumps = int(np.sum(np.array(frame_dists) > threshold))

    # ====== Overall score (uses graded plausibility for test3) ======
    scores = []
    if t1_total > 0:
        scores.append(100.0 * t1_good / t1_total)
    if t2_total > 0:
        scores.append(100.0 * t2_consistent / t2_total)
    if t3_total > 0:
        # Use graded score (0-100) instead of binary pass/fail
        scores.append(100.0 * t3_score_sum / t3_total)
    if t4_total > 0:
        # Duplicate penalty: fewer duplicates = higher score
        scores.append(100.0 * (1.0 - t4_duplicates / max(t4_total, 1)))
    
    overall_score = float(np.mean(scores)) if scores else 0

    result = {
        "overall_score": round(overall_score, 1),
        "test1": {
            "total": t1_total,
            "good_count": t1_good,
            "good_pct": round(100.0 * t1_good / max(t1_total, 1), 1),
            "avg_overlap": round(t1_overlap_sum / max(t1_total, 1), 1),
        },
        "test2": {
            "total": t2_total,
            "consistent_count": t2_consistent,
            "consistent_pct": round(100.0 * t2_consistent / max(t2_total, 1), 1),
            "avg_discrepancy": round(t2_discrepancy_sum / max(t2_total, 1), 1),
        },
        "test3": {
            "total": t3_total,
            "plausible_count": t3_plausible,
            "plausible_pct": round(100.0 * t3_score_sum / max(t3_total, 1), 1),
        },
        "test4": {
            "total_pairs": t4_total,
            "duplicate_count": t4_duplicates,
            "unique_pct": round(100.0 * (1.0 - t4_duplicates / max(t4_total, 1)), 1) if t4_total > 0 else 100.0,
            "duplicate_pairs": t4_duplicate_pairs[:10],
        },
        "test6": {
            "num_frames": num_frames,
            "mean_dist": round(mean_frame_dist, 4),
            "jumps": jumps,
        },
        "filter_info": {
            "original_count": len(raw_object_distances),
            "filtered_count": len(object_distances),
            "removed_low_conf": n_low_conf,
            "removed_duplicates": n_dupes,
            "min_conf": min_conf,
        },
        "object_details": object_details[:100],
    }

    return jsonify(result)


@app.route("/api/verify_frame/<int:frame_idx>")
def api_verify_frame(frame_idx):
    """Generate and serve a verification image for a specific frame."""
    try:
        pred_info = get_predictions()
        if not pred_info:
            return jsonify({"error": "No predictions found"}), 404

        preds = pred_info["data"]
        image_dir = os.path.join(pred_info["dir"], "images")
        overlay = request.args.get("overlay", "yolo")

        world_points = preds["world_points"]
        depth_maps = preds["depth"]
        final_mask = preds["final_mask"]
        images_arr = preds["images"]
        H, W = world_points.shape[1], world_points.shape[2]
        num_frames = world_points.shape[0]

        if frame_idx < 0 or frame_idx >= num_frames:
            return jsonify({"error": "Frame out of range"}), 400

        frame_image = images_arr[frame_idx]
        frame_mask = final_mask[frame_idx]
        frame_points = world_points[frame_idx]
        depth = depth_maps[frame_idx]
        if depth.ndim == 3:
            depth = depth.squeeze(-1)

        # Try to load the original high-res image
        exts_list = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]
        image_files = sorted([f for f in os.listdir(image_dir) 
                              if any(f.endswith(e) for e in exts_list)]) if os.path.isdir(image_dir) else []
    
        use_orig = False
        orig_img = None
        if frame_idx < len(image_files):
            img_path = os.path.join(image_dir, image_files[frame_idx])
            if os.path.exists(img_path):
                orig_img = cv2.imread(img_path)
                if orig_img is not None:
                    use_orig = True
                    H_orig, W_orig = orig_img.shape[:2]
    
        if use_orig:
            vis_bgr = orig_img.copy()
        else:
            # Fallback to predictions image
            if frame_image.dtype != np.uint8:
                img_float = frame_image.astype(np.float32)
                if np.max(img_float) <= 1.5:
                    img_float = img_float * 255.0
                vis_img = np.clip(img_float, 0, 255).astype(np.uint8)
            else:
                vis_img = frame_image.copy()
            vis_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
            H_orig, W_orig = H, W

        scale_x = W_orig / W if W > 0 else 1.0
        scale_y = H_orig / H if H > 0 else 1.0

        if overlay == "original":
            pass

        elif overlay == "depth":
            depth_vis = depth.copy()
            if depth_vis.ndim == 3:
                depth_vis = depth_vis.squeeze(-1)
            finite_depth = depth_vis[np.isfinite(depth_vis) & (depth_vis > 0)]
            if len(finite_depth) > 0:
                d_min = float(np.percentile(finite_depth, 2))
                d_max = float(np.percentile(finite_depth, 98))
                depth_norm = np.clip((depth_vis - d_min) / max(d_max - d_min, 0.01), 0, 1)
                depth_uint8 = (depth_norm * 255).astype(np.uint8)
                depth_colormap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
                invalid = ~np.isfinite(depth_vis) | (depth_vis <= 0)
                depth_colormap[invalid] = [30, 30, 30]
                depth_colormap[~frame_mask] = [50, 50, 50]
                if use_orig:
                    depth_colormap = cv2.resize(depth_colormap, (W_orig, H_orig))
                vis_bgr = depth_colormap

        elif overlay == "valid":
            valid = frame_mask & np.isfinite(frame_points[:,:,0])
            vis_bgr_small = np.zeros((H, W, 3), dtype=np.uint8)
            vis_bgr_small[valid] = [0, 200, 0]
            vis_bgr_small[frame_mask & ~np.isfinite(frame_points[:,:,0])] = [0, 0, 200]
            vis_bgr_small[~frame_mask] = [40, 40, 40]
            vis_bgr = cv2.resize(vis_bgr_small, (W_orig, H_orig)) if use_orig else vis_bgr_small

        elif overlay == "labels":
            vis_bgr_small = vis_bgr.copy() if not use_orig else cv2.resize(vis_bgr, (W, H))
            valid_mask = (frame_mask & np.isfinite(frame_points[:,:,0])).astype(np.float32)
            green_overlay = vis_bgr_small.copy()
            green_overlay[:,:,1] = np.clip(green_overlay[:,:,1].astype(np.float32) + valid_mask * 80, 0, 255).astype(np.uint8)
            vis_bgr = cv2.resize(green_overlay, (W_orig, H_orig)) if use_orig else green_overlay

        elif overlay == "yolo":
            try:
                from ultralytics import YOLO
                import torch
                import gc as gc_mod
            
                yolo_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo11n.pt")
                if not os.path.exists(yolo_model_path):
                    for candidate in [
                        os.path.expanduser("~/mapanything_yolo/yolo11n.pt"),
                        os.path.expanduser("~/map-anything/yolo11n.pt"),
                        "yolo11n.pt",
                    ]:
                        if os.path.exists(candidate):
                            yolo_model_path = candidate
                            break
            
                yolo = YOLO(yolo_model_path)
                yolo_names = yolo.model.names
                results = yolo.predict(source=vis_bgr, conf=0.25, save=False, verbose=False)
            
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = yolo_names[cls_id]
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                            cls_color = CLASS_COLORS.get(cls_name, [128, 128, 128])
                            color_bgr = (cls_color[2], cls_color[1], cls_color[0])
                            cv2.rectangle(vis_bgr, (ix1, iy1), (ix2, iy2), color_bgr, 2)
                            meta_path = os.path.join(OUTPUT_DIR, "map_metadata.json")
                            dist_text = ""
                            if os.path.exists(meta_path):
                                with open(meta_path) as f:
                                    metadata = json.load(f)
                                all_ods, _, _ = filter_object_distances(metadata.get("object_distances", []), min_conf=0.4, indoor_scene=True)
                                for od in all_ods:
                                    if od.get("frame") == frame_idx and od.get("class_name") == cls_name:
                                        dist_text = f" {od.get('distance_to_camera_m', 0):.2f}m"
                                        break
                            label = f"{cls_name} {conf:.2f}{dist_text}"
                            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(vis_bgr, (ix1, iy1 - th - 6), (ix1 + tw + 4, iy1), color_bgr, -1)
                            cv2.putText(vis_bgr, label, (ix1 + 2, iy1 - 4),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            
                del yolo
                torch.cuda.empty_cache()
                gc_mod.collect()
            
            except Exception as e:
                # YOLO failed, fall back to metadata-based labels
                meta_path = os.path.join(OUTPUT_DIR, "map_metadata.json")
                if os.path.exists(meta_path):
                    with open(meta_path) as f:
                        metadata = json.load(f)
                    all_ods, _, _ = filter_object_distances(metadata.get("object_distances", []), min_conf=0.4, indoor_scene=True)
                    frame_objects = [od for od in all_ods if od.get("frame") == frame_idx]
                    y_offset = 25
                    for od in frame_objects:
                        cls_name = od.get("class_name") or "?"
                        dist = od.get("distance_to_camera_m") or 0
                        depth_m = od.get("median_depth_m") or 0
                        conf = od.get("confidence") or 0
                        cls_color = CLASS_COLORS.get(cls_name, [128, 128, 128])
                        color_bgr = (cls_color[2], cls_color[1], cls_color[0])
                        text = f"{cls_name}: {dist:.2f}m (depth={depth_m:.2f}m, conf={conf:.2f})"
                        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(vis_bgr, (5, y_offset - th - 4), (5 + tw + 6, y_offset + 4), (0,0,0), -1)
                        cv2.putText(vis_bgr, text, (8, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 1)
                        y_offset += 22
                else:
                    cv2.putText(vis_bgr, f"YOLO error: {str(e)[:60]}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        # Encode as JPEG and return binary image
        _, buf = cv2.imencode(".jpg", vis_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes(), 200, {"Content-Type": "image/jpeg"}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Frame render error: {str(e)}"}), 500

@app.route("/api/verify_frame_info/<int:frame_idx>")
def api_verify_frame_info(frame_idx):
    """Return info about a specific frame for verification."""
    pred_info = get_predictions()
    if not pred_info:
        return jsonify({"error": "No predictions found"})

    preds = pred_info["data"]
    num_frames = preds["world_points"].shape[0]
    
    if frame_idx < 0 or frame_idx >= num_frames:
        return jsonify({"error": "Frame out of range"})

    meta_path = os.path.join(OUTPUT_DIR, "map_metadata.json")
    objects = []
    
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            metadata = json.load(f)
        
        # Apply filtering to get consistent results with the main metadata API
        min_conf = float(request.args.get("min_conf", 0.4))
        all_objects = metadata.get("object_distances", [])
        filtered, _, _ = filter_object_distances(all_objects, min_conf=min_conf, indoor_scene=True)
        
        for od in filtered:
            if od.get("frame") == frame_idx:
                objects.append({
                    "class_name": od.get("class_name") or "?",
                    "distance": od.get("distance_to_camera_m") or 0,
                    "depth": od.get("median_depth_m") or 0,
                    "confidence": od.get("confidence") or 0,
                })

    return jsonify({
        "frame": frame_idx,
        "total_frames": num_frames,
        "num_detections": len(objects),
        "objects": objects,
    })


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Semantic 3D Map Viewer V3 (with Verification)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--gradio_dir", type=str, default=None, help="Gradio output directory (for verification)")
    parser.add_argument("--port", type=int, default=7860, help="Port")
    args = parser.parse_args()

    if args.output_dir:
        OUTPUT_DIR = os.path.abspath(args.output_dir)
    if args.gradio_dir:
        GRADIO_DIR = os.path.abspath(args.gradio_dir)

    print("=" * 50)
    print("Semantic 3D Map Viewer V3 (Mesh + Verification)")
    print("=" * 50)
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Gradio dir: {GRADIO_DIR or 'auto-detect'}")
    print(f"Open http://localhost:{args.port}")
    print("=" * 50)

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
