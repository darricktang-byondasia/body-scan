import http.server
import json
import sys
import webbrowser
from pathlib import Path

PORT = 8080
OBJ_PATH = sys.argv[1] if len(sys.argv) > 1 else "outputs/output_body_best.obj"

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Body Scan 3D Viewer</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #1a1a2e; overflow: hidden; font-family: system-ui, sans-serif; }
  canvas { display: block; }
  #ui {
    position: fixed; top: 20px; left: 20px; color: #e0e0e0;
    background: rgba(0,0,0,0.6); padding: 16px 20px; border-radius: 12px;
    backdrop-filter: blur(10px); max-width: 260px; z-index: 10;
  }
  #ui h2 { font-size: 15px; margin-bottom: 8px; color: #00d4ff; }
  #ui p  { font-size: 12px; line-height: 1.5; opacity: 0.8; }
  #info {
    position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
    color: #888; font-size: 11px;
  }
</style>
</head>
<body>
<div id="ui">
  <h2>Body Scan Viewer</h2>
  <p>Drag to rotate<br>Scroll to zoom<br>Right-drag to pan</p>
</div>
<div id="info">Loading mesh…</div>

<script type="importmap">
{ "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.164.1/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.164.1/examples/jsm/"
}}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader }     from 'three/addons/loaders/OBJLoader.js';

const scene    = new THREE.Scene();
const camera   = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.1, 5000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(devicePixelRatio);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.2;
document.body.appendChild(renderer.domElement);

scene.background = new THREE.Color(0x1a1a2e);
scene.fog = new THREE.Fog(0x1a1a2e, 400, 1200);

scene.add(new THREE.AmbientLight(0xffffff, 0.4));
const key = new THREE.DirectionalLight(0xffffff, 1.0);
key.position.set(100, 200, 150);
scene.add(key);
const fill = new THREE.DirectionalLight(0x8888ff, 0.3);
fill.position.set(-100, 50, -100);
scene.add(fill);
const rim = new THREE.DirectionalLight(0xff8844, 0.25);
rim.position.set(0, 100, -200);
scene.add(rim);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 50;
controls.maxDistance = 800;

const OBJ_FILE = """ + json.dumps(OBJ_PATH) + """;

new OBJLoader().load(OBJ_FILE, obj => {
  const mat = new THREE.MeshStandardMaterial({
    color: 0x00d4ff,
    metalness: 0.1,
    roughness: 0.55,
    side: THREE.DoubleSide,
  });
  obj.traverse(c => { if (c.isMesh) c.material = mat; });

  const box = new THREE.Box3().setFromObject(obj);
  const center = box.getCenter(new THREE.Vector3());
  const size   = box.getSize(new THREE.Vector3());
  obj.position.sub(center);
  scene.add(obj);

  const dist = Math.max(size.x, size.y, size.z) * 1.8;
  camera.position.set(0, size.y * 0.3, dist);
  controls.target.set(0, 0, 0);
  controls.update();

  const sizeX = (box.max.x - box.min.x).toFixed(0);
  const sizeY = (box.max.y - box.min.y).toFixed(0);
  const sizeZ = (box.max.z - box.min.z).toFixed(0);
  document.getElementById('info').textContent =
    `Vertices: ${sizeX} x ${sizeY} x ${sizeZ} cm`;
});

window.addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

(function loop() {
  requestAnimationFrame(loop);
  controls.update();
  renderer.render(scene, camera);
})();
</script>
</body>
</html>"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in {"/", "/index.html"}:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(HTML.encode())
        else:
            super().do_GET()

    def log_message(self, fmt, *args):
        pass


def main():
    obj = Path(OBJ_PATH)
    if not obj.exists():
        print(f"Error: {OBJ_PATH} not found")
        sys.exit(1)

    print(f"Serving {obj.name} at http://localhost:{PORT}")
    print("Press Ctrl+C to stop")
    webbrowser.open(f"http://localhost:{PORT}")
    http.server.HTTPServer(("", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
