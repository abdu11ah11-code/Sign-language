// A row of hands that spells a word, set like type: every letter gets the room its hand needs.
import * as THREE from "three";
import { Act, PX } from "./stage.js";
import { Actor } from "./actor.js";
import { sleeveShape } from "./sleeve.js";

const W = { yellow: "#ffc21a", milk: "#f7f1e6", coral: "#ff5436", teal: "#08ab9b", pink: "#ff9fc3", navy: "#17239c" };
export const WOOL = W;
export const LOOKS = [
  { base: W.yellow, ink: W.navy }, { base: W.milk, trim: W.coral, ink: W.coral, stripe: 1 }, { base: W.coral, ink: W.milk },
  { base: W.teal, trim: W.yellow, ink: W.yellow, stripe: 1 }, { base: W.pink, ink: W.navy }, { base: W.milk, trim: W.navy, ink: W.navy, stripe: 1 },
  { base: W.yellow, trim: W.coral, ink: W.coral, stripe: 1 }, { base: W.teal, ink: W.milk }, { base: W.coral, trim: W.pink, ink: W.pink, stripe: 1 },
  { base: W.milk, trim: W.yellow, ink: W.teal }, { base: W.pink, trim: W.coral, ink: W.coral, stripe: 1 }, { base: W.yellow, trim: W.teal, ink: W.teal, stripe: 1 }];
const TONES = [[-0.1, 0.2], [1.45, 0.3], [0.55, 0.5], [-0.35, 0.1], [2.0, 0], [0.85, 0.4], [0.15, 0.6], [1.75, 0.2], [-0.2, 0.4], [1.15, 0], [0.4, 0.2], [2.3, 0.2]];
const GAP = 0.026, SHOWN = 0.166;                                      // metres: between hands, and of arm below the wrist
const room = (s) => [s.box[0] - (s.lean > 0.3 ? 0.044 : 0), s.box[1]];  // a leaning arm needs space for its sleeve

export class Row extends Act {
  constructor(stage, kit, el, { most = 12, tall = 0.55, edge = 0.03, under = [], ...rest } = {}) {
    super(stage, el, rest);
    Object.assign(this, { kit, tall, edge, under, word: "" });
    const shape = sleeveShape();
    this.hands = Array.from({ length: most }, (_, i) => {
      const a = new Actor(kit, shape, { look: LOOKS[i % LOOKS.length], melanin: TONES[i % 12][0], warmth: TONES[i % 12][1], seed: i * 1.7 + 0.3 });
      Object.assign(a, { x: 0, y: -0.5, z: 0, vx: 0, vy: 0, size: 1, up: 0, tx: 0, ty: -0.5, tz: 0, go: 0 });
      this.scene.add(a.root); return a;
    });
  }
  // Rows of letters: one on a wide page, two on an upright one.
  lines(word) {
    if (this.box.w > this.box.h || word.length < 6) return [word];
    const cut = word === "SIGNBRIDGE" ? 4 : Math.floor(word.length / 2);
    return [word.slice(0, cut), word.slice(cut)];
  }
  place() {
    const { box, kit } = this, word = this.word || "", lines = this.lines(word), M = 1000;
    const hands = lines.map((l) => [...l].reduce((s, c) => { const [p, q] = room(kit.shapes[c]); return s + q - p; }, 0)), gaps = lines.map((l) => Math.max(1, l.length - 1));
    const rise = lines.length > 1 ? 0.262 : 0;
    // As wide as the page, but no higher than the words above leave room for (px per metre).
    const free = box.h - Math.max(0, ...this.under.map((e) => e.getBoundingClientRect().bottom + scrollY - box.y)) - box.h * 0.012, full = box.w * (1 - 2 * this.edge);
    const scale = Math.min(full / Math.max(...hands.map((w, i) => w + GAP * gaps[i]), 0.1), Math.min(box.h * this.tall, Math.max(free, box.h * 0.3)) / (0.182 + SHOWN + rise));
    const gap = hands.map((w, i) => Math.min(GAP * 2.4, (full / scale - w) / gaps[i])), wide = hands.map((w, i) => w + gap[i] * (lines[i].length - 1));
    this.scale = scale / M; this.size ??= this.scale;
    let k = 0;
    lines.forEach((line, r) => {
      let x = box.x + box.w / 2 - wide[r] * scale / 2;
      const back = lines.length - 1 - r;
      for (const c of line) {
        const a = this.hands[k], b = room(kit.shapes[c]), out = kit.shapes[c].lean > 0.3;
        a.tx = this.x(x - b[0] * scale); a.ty = this.y(box.y + box.h) + (SHOWN + rise * back + 0.010 * Math.sin(k * 2.3)) * this.scale + 0.012;
        a.tz = (out ? -0.03 : 0.012 * Math.sin(k * 1.7)) - back * 0.07;
        x += (b[1] - b[0] + gap[r]) * scale; k++;
      }
    });
    this.hands.forEach((a, i) => {
      if (i >= k) { a.ty = this.y(box.y + box.h) - 0.26 * this.scale; if (!a.up) a.tx = this.x(box.x + box.w * (0.9)); }
      if (this.set !== scale) { a.x = a.tx; if (a.up) a.y = a.ty; }
    });
    this.set = scale;
  }
  spell(word, now, { rise = false } = {}) {
    word = [...word.toUpperCase()].filter((c) => c >= "A" && c <= "Z").slice(0, this.hands.length).join("");
    this.word = word; const before = this.set; this.set = undefined;
    const olds = this.hands.map((a) => [a.x, a.y]); this.place(); this.hands.forEach((a, i) => { [a.x, a.y] = olds[i]; });
    if (rise || before === undefined) this.hands.forEach((a) => { a.x = a.tx; a.y = this.y(this.box.y + this.box.h) - 0.24 * this.scale; a.vy = a.vx = 0; });
    this.hands.forEach((a, i) => {
      const c = word[i], late = now + i * (rise ? 0.075 : 0.045);
      a.go = late;
      if (this.stage.still) { if (c) a.hold(c, c); a.up = c ? 1 : 0; return; }
      if (c) { if (!a.up) { a.x = a.tx; a.jump(i % 2 ? "FIST" : "OPEN"); } if (a.name !== c || !a.up) a.to(c, late + (a.up ? 0 : 0.34), 0.6, c); a.up = 1; } else a.up = 0;
    });
  }
  update(now, dt, top) {
    this.size += (this.scale - this.size) * (this.stage.still ? 1 : Math.min(1, dt * 7));
    const { pointer: p, still } = this.stage, px = this.x(p.x), py = this.y(p.y + top), n = Math.max(1, Math.ceil(dt / 0.009)), h = dt / n;
    for (const a of this.hands) {
      if (still) { a.x = a.tx; a.y = a.ty; a.z = a.tz; a.vy = 0; }
      else if (now > a.go) for (let i = 0; i < n; i++) {
        a.vy += ((a.ty - a.y) * 130 - a.vy * 15) * h; a.y += a.vy * h;
        a.vx += ((a.tx - a.x) * 120 - a.vx * 19) * h; a.x += a.vx * h;
      }
      a.z += (a.tz - a.z) * Math.min(1, dt * 6);
      a.root.visible = a.up || a.y > a.ty + 0.01;
      if (!a.root.visible) continue;
      const dx = px - a.x, dy = py - (a.y + 0.08 * this.scale), near = p.on ? Math.exp(-(dx * dx + dy * dy * 0.5) / 0.05) : 0, k = Math.min(1, dt * 7);
      const lx = p.on ? THREE.MathUtils.clamp(dx * 0.55, -0.42, 0.42) * (0.35 + 0.65 * near) : 0, ly = p.on ? THREE.MathUtils.clamp(-dy * 0.25, -0.12, 0.12) : 0;
      a.look.x += (lx - a.look.x) * k; a.look.y += (ly - a.look.y) * k; a.lift = (a.lift ?? 0) + (near * 0.012 - (a.lift ?? 0)) * k;
      a.root.position.set(a.x, a.y + a.lift * this.size, a.z); a.root.scale.setScalar(this.size);
      a.update(now, dt, still ? 0 : 1);
    }
  }
}
export { PX };
