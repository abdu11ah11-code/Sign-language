// Plays the recorded signs: per-bone quaternions and face weights, sampled at any time.
// Nothing here changes a sign. Between key frames the bones turn along the shortest arc
// (slerp); the only added movement is the way from one sign to the next in a sentence,
// and breathing and blinking, which never touch the arms or hands (see idle.js).
import { Quaternion, MathUtils } from "three";

const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

export class Clip {
  constructor(d) {
    Object.assign(this, d);
    const q = bytes(d.q);
    this.q = new Int16Array(q.buffer, q.byteOffset, q.byteLength / 2);
    this.w = d.face ? bytes(d.face.w) : null;
    this.faces = d.face ? d.face.names : [];
    this.B = d.bones.length;
    this.duration = (d.n - 1) / d.fps;
    // where each hand is in every frame (metres), for the path, the timeline and the cameras
    this.track = {};
    for (const s in d.track || {}) {
      const t = bytes(d.track[s]);
      this.track[s] = Float32Array.from(new Int16Array(t.buffer, t.byteOffset, t.byteLength / 2), (x) => x / 1000);
    }
    this.used = d.used || {};
    this.phases = d.phases || [{ kind: "move", a: 0, b: d.n - 1 }];
    this.on = d.on ?? 0;
    this.off = d.off ?? d.n - 1;
  }

  // pose at frame f (fractional) into out = {q: Float32Array(B*4), w: Float32Array(F)}
  sample(f, out) {
    f = MathUtils.clamp(f, 0, this.n - 1);
    const i = Math.min(this.n - 2, Math.floor(f)), t = this.n < 2 ? 0 : f - i, B4 = this.B * 4;
    const a = Math.max(0, i) * B4, b = Math.min(this.n - 1, i + 1) * B4;
    for (let k = 0; k < B4; k += 4) slerpInto(out.q, k, this.q, a + k, this.q, b + k, t);
    if (this.w) {
      const F = this.faces.length, u = Math.max(0, i) * F, v = Math.min(this.n - 1, i + 1) * F;
      for (let k = 0; k < F; k++) out.w[k] = (this.w[u + k] * (1 - t) + this.w[v + k] * t) / 255;
    }
    return out;
  }
}

const qa = new Quaternion(), qb = new Quaternion();
function slerpInto(out, k, A, a, B, b, t) {
  qa.set(A[a], A[a + 1], A[a + 2], A[a + 3]).normalize();
  if (t > 0) qa.slerp(qb.set(B[b], B[b + 1], B[b + 2], B[b + 3]).normalize(), t);
  out[k] = qa.x; out[k + 1] = qa.y; out[k + 2] = qa.z; out[k + 3] = qa.w;
}

const smooth = (t) => t * t * t * (t * (t * 6 - 15) + 10); // starts and ends at rest

// A row of clips played one after another. The clips' own preparation and retraction are
// used at the two ends; between two signs the hands go straight from one to the next.
export class Sequence {
  constructor(clips) {
    this.clips = clips;
    this.parts = [];
    let t = 0;
    clips.forEach((c, i) => {
      const a = i === 0 ? 0 : c.on, b = i === clips.length - 1 ? c.n - 1 : c.off;
      if (i > 0) {
        const d = this.#travel(clips[i - 1], c), T = MathUtils.clamp(0.18 + d * 0.16, 0.22, 0.5);
        this.parts.push({ kind: "move", clip: i, from: clips[i - 1], to: c, t0: t, t1: (t += T) });
      }
      this.parts.push({ kind: "sign", clip: i, a, b, t0: t, t1: (t += (b - a) / c.fps) });
    });
    this.duration = Math.max(t, 0.01);
    const c0 = clips[0];
    this.pose = { q: new Float32Array(c0.B * 4), w: new Float32Array(c0.faces.length) };
    this.tmp = { q: new Float32Array(c0.B * 4), w: new Float32Array(c0.faces.length) };
  }

  // how far the bones turn between the end of one sign and the start of the next (radians)
  #travel(a, b) {
    let s = 0;
    for (let k = 0; k < a.B; k++) {
      if (!/arm|clav/i.test(a.bones[k])) continue;
      const i = a.off * a.B * 4 + k * 4, j = b.on * b.B * 4 + k * 4;
      qa.set(a.q[i], a.q[i + 1], a.q[i + 2], a.q[i + 3]).normalize();
      qb.set(b.q[j], b.q[j + 1], b.q[j + 2], b.q[j + 3]).normalize();
      s = Math.max(s, qa.angleTo(qb));
    }
    return s;
  }

  part(t) {
    for (const p of this.parts) if (t <= p.t1) return p;
    return this.parts[this.parts.length - 1];
  }

  at(t) {
    const p = this.part(t);
    if (p.kind === "sign") {
      const c = this.clips[p.clip];
      c.sample(p.a + (t - p.t0) * c.fps, this.pose);
      return { clip: p.clip, frame: p.a + (t - p.t0) * c.fps, moving: false, pose: this.pose };
    }
    const u = smooth(MathUtils.clamp((t - p.t0) / (p.t1 - p.t0), 0, 1));
    p.from.sample(p.from.off, this.pose);
    p.to.sample(p.to.on, this.tmp);
    for (let k = 0; k < this.pose.q.length; k += 4) slerpF(this.pose.q, k, this.tmp.q, u);
    for (let k = 0; k < this.pose.w.length; k++) this.pose.w[k] += (this.tmp.w[k] - this.pose.w[k]) * u;
    return { clip: u < 0.5 ? p.clip - 1 : p.clip, frame: u < 0.5 ? p.from.off : p.to.on, moving: true, pose: this.pose };
  }

  // time of a clip's frame (first match), for jumping to steps and phases
  timeOf(clip, frame) {
    const p = this.parts.find((x) => x.kind === "sign" && x.clip === clip);
    return p.t0 + (MathUtils.clamp(frame, p.a, p.b) - p.a) / this.clips[clip].fps;
  }
}

function slerpF(q, k, r, t) {
  qa.set(q[k], q[k + 1], q[k + 2], q[k + 3]);
  qa.slerp(qb.set(r[k], r[k + 1], r[k + 2], r[k + 3]), t);
  q[k] = qa.x; q[k + 1] = qa.y; q[k + 2] = qa.z; q[k + 3] = qa.w;
}
