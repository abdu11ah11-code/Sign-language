// Teaching marks over the picture: finger bones and joints, which hand is which, and the path
// a hand travels. They are drawn on a flat canvas from the skeleton's real joint positions, so
// they always sit on the hand that is shown, in any camera and also when the picture is mirrored.
import { Quaternion, Vector3 } from "three";

export const FINGERS = [["thumb", "Thumb", "#E69F00"], ["index", "Index", "#56B4E9"], ["middle", "Middle", "#1FAE82"],
  ["ring", "Ring", "#CC79A7"], ["pinky", "Little", "#E4572E"]];
export const HAND_COLOR = { r: "#1E5A45", l: "#A8731E" };
const v = new Vector3(), q = new Quaternion();

export class Overlay {
  constructor(canvas, avatar, stage) { Object.assign(this, { canvas, avatar, stage, g: canvas.getContext("2d"), flip: false, lefty: false }); }

  resize(w, h, ratio) {
    this.w = w; this.h = h;
    this.canvas.width = Math.round(w * ratio); this.canvas.height = Math.round(h * ratio);
    this.g.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  clear() { this.g.clearRect(0, 0, this.w, this.h); }

  // a point of the scene in picture coordinates
  at(p) {
    v.copy(p).project(this.stage.camera);
    const x = (v.x * 0.5 + 0.5) * this.w;
    return [this.flip ? this.w - x : x, (0.5 - v.y * 0.5) * this.h, v.z];
  }

  tip(f, s) {
    const b = this.avatar.bones[`${f}_03_${s}`], r = this.avatar.skeleton.rest, a = r[`${f}_tip_${s}`], c = r[`${f}_03_${s}`];
    b.getWorldQuaternion(q);
    return new Vector3(a[0] - c[0], a[1] - c[1], a[2] - c[2]).applyQuaternion(q).add(b.getWorldPosition(new Vector3()));
  }

  line(pts, color, width) {
    const g = this.g;
    g.lineCap = g.lineJoin = "round"; g.strokeStyle = color; g.lineWidth = width;
    g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
  }

  // finger bones; `active` = the fingers the sign's description names (the others are drawn thinner)
  joints(sides, active) {
    const k = Math.max(0.8, Math.min(1.6, this.h / 520)), g = this.g;
    for (const s of sides) {
      const wrist = this.at(this.avatar.joint(`hand_${s}`));
      const far = (f) => this.avatar.joint(`${f[0]}_02_${s}`).distanceTo(this.stage.camera.position);
      for (const f of [...FINGERS].sort((a, b) => far(b) - far(a))) {
        const on = !active || !active.length || active.includes(f[0]);
        const pts = [1, 2, 3].map((n) => this.at(this.avatar.joint(`${f[0]}_0${n}_${s}`)));
        pts.push(this.at(this.tip(f[0], s)));
        const all = f[0] === "thumb" ? pts : [wrist, ...pts];
        this.line(all, "rgba(255,255,255,.92)", (on ? 5 : 3.4) * k);
        this.line(all, f[2], (on ? 2.6 : 1.2) * k);
        for (const [x, y] of pts) {
          g.beginPath(); g.arc(x, y, (on ? 3.6 : 2.4) * k, 0, 7); g.fillStyle = "#fff"; g.fill();
          g.lineWidth = 1.6 * k; g.strokeStyle = f[2]; g.stroke();
        }
      }
    }
  }

  // which hand is which, next to the wrist
  names(sides) {
    const g = this.g;
    for (const s of sides) {
      const a = this.at(this.avatar.joint(`hand_${s}`)), b = this.at(this.avatar.joint(`lowerarm_${s}`));
      const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, x = a[0] + (b[0] - a[0]) / d * 26, y = a[1] + (b[1] - a[1]) / d * 26;
      const shown = this.lefty ? (s === "r" ? "l" : "r") : s;
      g.beginPath(); g.arc(x, y, 11, 0, 7); g.fillStyle = "#fff"; g.fill();
      g.beginPath(); g.arc(x, y, 9.5, 0, 7); g.fillStyle = HAND_COLOR[shown]; g.fill();
      g.fillStyle = "#fff"; g.font = "600 12px Inter, 'Segoe UI', system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(shown.toUpperCase(), x, y + 0.5);
    }
  }

  // the way each hand goes: what is done is solid, what is to come is dashed
  path(clip, frame, sides) {
    const g = this.g, p = new Vector3();
    for (const s of sides) {
      const t = clip.track[s], shown = this.lefty ? (s === "r" ? "l" : "r") : s, color = HAND_COLOR[shown];
      const use = clip.used[s];
      if (!t || !use) continue;
      const a = Math.max(clip.on, use[0]), b = Math.min(clip.off, use[1]);
      const pts = [];
      for (let i = a; i <= b; i++) pts.push(this.at(p.fromArray(t, i * 3)));
      if (pts.length < 2) continue;
      const cut = Math.max(0, Math.min(pts.length - 1, frame - a)), n = Math.floor(cut);
      const here = pts[n].map((c, i) => c + ((pts[Math.min(n + 1, pts.length - 1)][i] - c) * (cut - n)));
      g.setLineDash([]);
      this.line(pts, "rgba(255,255,255,.75)", 6);
      g.setLineDash([2, 7]); this.line([here, ...pts.slice(n + 1)], color, 2.4); g.setLineDash([]);
      this.line([...pts.slice(0, n + 1), here], color, 3.2);
      // arrow head at the end of the path
      const e = pts[pts.length - 1];
      let k = pts.length - 2;
      while (k > 0 && Math.hypot(e[0] - pts[k][0], e[1] - pts[k][1]) < 9) k--;
      const u = Math.atan2(e[1] - pts[k][1], e[0] - pts[k][0]);
      g.fillStyle = color; g.beginPath(); g.moveTo(e[0] + Math.cos(u) * 6, e[1] + Math.sin(u) * 6);
      g.lineTo(e[0] + Math.cos(u + 2.4) * 9, e[1] + Math.sin(u + 2.4) * 9); g.lineTo(e[0] + Math.cos(u - 2.4) * 9, e[1] + Math.sin(u - 2.4) * 9); g.fill();
      g.beginPath(); g.arc(pts[0][0], pts[0][1], 4.5, 0, 7); g.fillStyle = "#fff"; g.fill(); g.lineWidth = 2.4; g.strokeStyle = color; g.stroke();
      if (frame >= a - 1 && frame <= b + 1) { g.beginPath(); g.arc(here[0], here[1], 6.5, 0, 7); g.fillStyle = color; g.fill(); g.lineWidth = 2; g.strokeStyle = "#fff"; g.stroke(); }
    }
  }
}
