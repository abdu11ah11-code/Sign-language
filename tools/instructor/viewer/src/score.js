// The timeline, written like a movement score: one line for each hand, its height showing how
// fast the hand moves. A flat bar is a hold. The learner drags across it to go through the sign.
import { HAND_COLOR } from "./overlays.js";

const PHASE = { raise: "Raise", move: "Move", hold: "Hold", lower: "Lower" };

export class Score {
  constructor(el, onSeek) {
    this.el = el; this.canvas = el.querySelector("canvas"); this.head = el.querySelector(".head"); this.g = this.canvas.getContext("2d");
    const seek = (e) => { const b = el.getBoundingClientRect(); onSeek(Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * this.duration); };
    el.addEventListener("pointerdown", (e) => { el.setPointerCapture(e.pointerId); this.drag = true; seek(e); });
    el.addEventListener("pointermove", (e) => this.drag && seek(e));
    for (const n of ["pointerup", "pointercancel"]) el.addEventListener(n, () => { this.drag = false; });
  }

  set(seq, labels) {
    this.seq = seq; this.duration = seq.duration; this.labels = labels;
    this.lanes = ["r", "l"].map((s) => {
      const pts = [], peak = { v: 0.2 };
      for (const p of seq.parts) {
        if (p.kind !== "sign") continue;
        const c = seq.clips[p.clip], t = c.track[s], use = c.used[s];
        for (let i = p.a; i <= p.b; i++) {
          const j = Math.min(c.n - 2, i) * 3, d = t ? Math.hypot(t[j + 3] - t[j], t[j + 4] - t[j + 1], t[j + 5] - t[j + 2]) * c.fps : 0;
          pts.push([p.t0 + (i - p.a) / c.fps, use ? d : 0, Boolean(use)]);
          peak.v = Math.max(peak.v, d);
        }
      }
      return { s, pts, peak: peak.v, any: pts.some((p) => p[2]) };
    });
    this.draw();
  }

  draw() {
    if (!this.seq) return;
    const W = this.el.clientWidth, H = this.el.clientHeight, r = Math.min(devicePixelRatio || 1, 2), g = this.g, x = (t) => t / this.duration * W;
    this.canvas.width = W * r; this.canvas.height = H * r; g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    const lanes = this.lanes.filter((l) => l.any), text = 18, h = (H - text - 4) / Math.max(1, lanes.length);
    g.font = "500 11px Inter, 'Segoe UI', system-ui, sans-serif"; g.textBaseline = "alphabetic";
    // raising and lowering the hands is not part of the sign: hatched paper
    const spans = [];
    for (const p of this.seq.parts) {
      if (p.kind !== "sign") { spans.push([p.t0, p.t1, "Next", true]); continue; }
      const c = this.seq.clips[p.clip];
      for (const f of c.phases) {
        const a = Math.max(f.a, p.a), b = Math.min(f.b, p.b);
        if (b > a) spans.push([p.t0 + (a - p.a) / c.fps, p.t0 + (b - p.a) / c.fps, this.seq.clips.length > 1 ? "" : PHASE[f.kind], f.kind === "raise" || f.kind === "lower", f.kind]);
      }
    }
    for (const [a, b, name, outside, kind] of spans) {
      const X = x(a), w = x(b) - X;
      if (outside) {
        g.save(); g.beginPath(); g.rect(X, 0, w, H - text); g.clip(); g.strokeStyle = "rgba(24,22,17,.10)"; g.lineWidth = 1;
        for (let k = X - H; k < X + w; k += 6) { g.beginPath(); g.moveTo(k, H - text); g.lineTo(k + H, -text); g.stroke(); }
        g.restore();
      }
      if (kind === "hold") { g.fillStyle = "rgba(168,115,30,.16)"; g.fillRect(X, 0, w, H - text); }
      if (name && g.measureText(name).width < w - 4) { g.fillStyle = "#6E6857"; g.fillText(name, X + 2, H - 5); }
      g.fillStyle = "#D9D3C4"; g.fillRect(X, 0, 1, H - text);
    }
    lanes.forEach((l, i) => {
      const base = (i + 1) * h, up = h - 5;
      g.fillStyle = HAND_COLOR[this.lefty ? (l.s === "r" ? "l" : "r") : l.s];
      g.beginPath(); g.moveTo(x(l.pts[0][0]), base);
      for (const [t, v] of l.pts) g.lineTo(x(t), base - 1.5 - Math.sqrt(v / l.peak) * (up - 1.5));
      g.lineTo(x(l.pts[l.pts.length - 1][0]), base); g.closePath(); g.globalAlpha = 0.82; g.fill(); g.globalAlpha = 1;
    });
    if (this.seq.clips.length > 1) {
      g.fillStyle = "#181611"; g.font = "600 12px Inter, 'Segoe UI', system-ui, sans-serif";
      for (const p of this.seq.parts) if (p.kind === "sign") { g.save(); g.beginPath(); g.rect(x(p.t0), 0, x(p.t1) - x(p.t0) - 3, H); g.clip(); g.fillText(this.labels[p.clip], x(p.t0) + 2, H - 5); g.restore(); }
    }
  }

  move(t) { this.head.style.transform = `translateX(${t / this.duration * this.el.clientWidth}px)`; }
}
