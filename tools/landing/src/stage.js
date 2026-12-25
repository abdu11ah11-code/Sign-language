// The stage behind the page: one canvas for every 3D scene. A scene belongs to a section of the
// page and is drawn only inside it. Everything is placed in page pixels, so the hands stand
// where the layout says and scroll with it.
import * as THREE from "three";
import { renderer, room } from "./studio.js";

export const PX = 1000;                                                // page pixels per unit
const FOV = 18, RAD = Math.PI / 180;

export class Act {
  constructor(stage, el, { shade = 0x060b4a, dark = 0.5, wall = -0.12, light = [1.5, 1.35, 2.2], power = 3.9, map = 2048 } = {}) {
    this.stage = stage; this.el = el;
    const s = this.scene = new THREE.Scene();
    s.environment = stage.room; s.environmentIntensity = 0.8;
    this.from = new THREE.Vector3(...light);
    const key = this.key = new THREE.DirectionalLight(0xfff0de, power);
    key.castShadow = true; key.shadow.mapSize.set(map, map);
    key.shadow.bias = -0.0004; key.shadow.normalBias = 0.0012; key.shadow.radius = 5;
    const rim = this.rim = new THREE.DirectionalLight(0xdfe9ff, 2.6);
    this.wall = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ color: shade, opacity: dark }));
    this.wall.position.z = wall; this.wall.receiveShadow = true;
    const fill = this.fill = new THREE.DirectionalLight(0xffe6d2, 0.95);
    s.add(key, key.target, rim, rim.target, fill, fill.target, this.wall);
    stage.acts.push(this);
  }
  // Page pixels to scene units.
  x(px) { return (px - this.stage.W / 2) / PX; }
  y(px) { return -px / PX; }
  resize() {
    const r = this.el.getBoundingClientRect(), { W, H } = this.stage;
    this.box = { x: r.left, y: r.top + scrollY, w: r.width, h: r.height };
    const c = this.key.shadow.camera, w = W / PX / 2 + 0.12, h = H / PX / 2 + 0.2;
    Object.assign(c, { left: -w, right: w, top: h, bottom: -h, near: 0.5, far: 6 }); c.updateProjectionMatrix();
    this.wall.scale.set(W / PX * 1.3, H / PX * 1.4, 1);
    this.place?.();
  }
  light(y) {                                                           // follow the view in whole shadow pixels
    const { mapSize, camera } = this.key.shadow, f = this.from, up = Math.hypot(f.x, f.z) / f.length();
    const grid = (camera.top - camera.bottom) / mapSize.y / up, at = Math.round(y / grid) * grid;
    this.key.target.position.set(0, at, 0); this.key.position.set(f.x, at + f.y, f.z);
    this.rim.target.position.set(0, y, 0); this.rim.position.set(-1.8, y + 0.9, -1.4);
    this.fill.target.position.set(0, y, 0); this.fill.position.set(-1.1, y - 0.35, 2.2);
    this.wall.position.y = y;
  }
}

export class Stage {
  constructor(canvas) {
    this.canvas = canvas; this.acts = []; this.pointer = { x: 0, y: 0, on: 0 };
    this.r = renderer(canvas);
    this.r.setScissorTest(true);
    this.room = room(this.r);
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 40);
    this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.quality = 1; this.slow = []; this.dirty = 3;
    addEventListener("resize", () => this.resize());
    addEventListener("scroll", () => { this.dirty = 2; }, { passive: true });
    addEventListener("pointermove", (e) => { if (e.pointerType !== "touch") Object.assign(this.pointer, { x: e.clientX, y: e.clientY, on: 1 }); }, { passive: true });
    document.documentElement.addEventListener("pointerleave", () => { this.pointer.on = 0; });
    // The page can grow after the first look (fonts, pictures): then everything is placed again.
    let due; new ResizeObserver(() => { cancelAnimationFrame(due); due = requestAnimationFrame(() => this.resize()); }).observe(document.body);
    this.resize();
  }
  // Builds one act's shaders beside the page, on as many threads as the driver has. Built at the
  // first picture instead, they would stop the page for half a second.
  async prepare(act) {
    const { r, camera } = this, used = new Set(r.compile(act.scene, camera));
    r.setRenderTarget(this.small ??= new THREE.WebGLRenderTarget(4, 4));          // shadows are drawn into a texture, not on the screen
    act.scene.traverse((o) => {
      const m = o.customDepthMaterial, own = o.material;
      if (!m) return;
      Object.assign(m, { map: own.map ?? null, side: own.side === THREE.DoubleSide ? THREE.DoubleSide : THREE.BackSide });   // as three.js sets them for a shadow
      o.material = m; r.compile(o, camera, act.scene); used.add(m); o.material = own;
    });
    r.setRenderTarget(null);
    const programs = [...used].flatMap((m) => [...(r.properties.get(m).programs?.values() ?? [])]);
    while (!programs.every((p) => p.isReady())) await new Promise((go) => setTimeout(go, 8));
    act.built = true;
  }
  resize() {
    const W = this.W = document.documentElement.clientWidth, H = this.H = innerHeight;
    const most = 3.4e6 * this.quality, ratio = Math.min(devicePixelRatio || 1, 2, Math.sqrt(most / (W * H)));
    this.r.setPixelRatio(ratio); this.r.setSize(W, H, false);
    this.camera.aspect = W / H; this.camera.position.z = H / PX / 2 / Math.tan(FOV / 2 * RAD); this.camera.updateProjectionMatrix();
    for (const a of this.acts) a.resize();
    this.dirty = 3;
  }
  // Drops the resolution a little when the computer cannot keep up.
  #pace(dt) {
    this.slow.push(dt);
    if (this.slow.length < 45) return;
    const mid = this.slow.sort((a, b) => a - b)[22]; this.slow = [];
    if (mid > 0.024 && this.quality > 0.3) { this.quality *= 0.7; this.resize(); }
  }
  start() {
    let last = performance.now();
    const loop = (now) => { requestAnimationFrame(loop); this.frame(now / 1000, Math.min((now - last) / 1000, 0.05)); this.#pace((now - last) / 1000); last = now; };
    requestAnimationFrame(loop);
  }
  frame(now, dt) {
    const { W, H, r, camera } = this, top = scrollY;
    if (this.still && !this.dirty) return;
    this.dirty = Math.max(0, this.dirty - 1);
    camera.position.y = -(top + H / 2) / PX; camera.updateMatrixWorld();
    r.setScissor(0, 0, W, H); r.clear();
    for (const a of this.acts) {
      const b = a.box, from = Math.max(0, b.y - top), to = Math.min(H, b.y + b.h - top);
      a.seen = to - from > 1;
      if (!a.seen) continue;
      a.update(now, dt, top); a.light(camera.position.y);
      r.autoClear = false; r.setScissor(0, H - to, W, to - from);
      r.render(a.scene, camera);
    }
  }
}
