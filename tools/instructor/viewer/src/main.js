// signBRIDGE learning viewer: one instructor, any row of signs, and the tools to study them.
//   SignInstructor.mount(element, { signs: [...], base: "/app/static/", options: {...} })
import { Vector3 } from "three";
import { Avatar } from "./avatar.js";
import { Cameras } from "./cameras.js";
import { Clip, Sequence } from "./motion.js";
import { FINGERS, Overlay } from "./overlays.js";
import { Score } from "./score.js";
import { Stage } from "./stage.js";
import { CSS } from "./style.js";

const ICON = {
  play: "M5 3.2v13.6L16.4 10z", pause: "M4.5 3h4v14h-4zM11.5 3h4v14h-4z", again: "M10 3.2a6.8 6.8 0 1 0 6.8 6.8h-2a4.8 4.8 0 1 1-1.5-3.5L11 8.8h6V2.8l-2.3 2.3A6.8 6.8 0 0 0 10 3.2z",
  back: "M3 3h2.6v14H3zM17 3v14L7 10z", next: "M14.4 3H17v14h-2.6zM3 3v14l10-7z",
  loop: "M5 6h8.2v2.6L17.4 5l-4.2-3.6V4H3v6h2zm10 8H6.8v-2.6L2.6 15l4.2 3.6V16H17v-6h-2z",
};
const VIEWS = [["front", "Front"], ["side", "Side"], ["eyes", "Signer's eyes"], ["hands", "Hands"], ["face", "Face"]];
const HEAD = new Set(["skin_head", "mouth", "sclera", "iris", "pupil", "brows", "lashes", "shirt", "skin_chest"]);
const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const svg = (d) => `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="${d}"/></svg>`;

export class Viewer {
  constructor(root, data) {
    const o = this.o = { speed: 1, mirror: false, lefty: false, loop: true, play: true, view: "front", panel: true, joints: false, path: false, ...data.options };
    this.#take(data);
    this.rate = o.speed; this.loop = o.loop; this.playing = false; this.clock = 0;
    this.show = { joints: o.joints, path: o.path };
    this.#build(root);
    // Nothing is loaded until the viewer can be seen (it may sit in a closed tab).
    const go = () => this.#start(root, data.base || "/app/static/").catch((e) => { console.error(e); this.#sorry(e); });
    const look = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) { look.disconnect(); go(); } });
    look.observe(this.stageBox);
    addEventListener("pagehide", () => this.stage?.renderer.dispose(), { once: true });
  }

  #take(data) {
    this.data = data;
    this.clips = data.signs.map((s) => new Clip(s));
    this.seq = new Sequence(this.clips);
    this.t = 0; this.rest = 0; this.range = null; this.at = null; this.word = null; this.told = null;
  }

  // The next sign in the same viewer. The character stays, and so do the learner's camera,
  // speed, hand and marks; only the movement and its explanation change.
  next(data) {
    this.#take(data);
    this.#name();
    if (!this.cameras) return;                           // still loading: it starts with this sign
    this.cameras.frame(this.clips);
    this.dominant = this.clips[0].dominant || "r"; this.away = null;
    this.score.set(this.seq, data.signs.map((x) => x.label));
    if (!this.ready) return;
    if (this.cameras.free) this.#sync(); else this.view(this.cameras.name);
    if (this.o.play && !matchMedia("(prefers-reduced-motion: reduce)").matches) this.play(); else this.seek(this.seq.timeOf(0, this.clips[0].on));
  }

  // everything on the page that belongs to one sign
  #name() {
    const one = this.clips.length === 1, s = this.data.signs[0];
    this.box.setAttribute("aria-label", `${one ? s.label : this.data.signs.map((x) => x.label).join(" ")}, shown by the 3D instructor`);
    this.box.classList.toggle("panel", Boolean(this.o.panel) && one);
    this.$(".side").replaceChildren(); this.$(".word").textContent = "";
    if (one) this.#panel(s);
  }

  #build(root) {
    if (!document.getElementById("si-css")) { const c = document.createElement("style"); c.id = "si-css"; c.textContent = CSS; document.head.append(c); }
    const box = this.box = el(`<section class="si">
      <div class="main">
        <div class="stage"><canvas class="gl" aria-hidden="true"></canvas><canvas class="marks" aria-hidden="true"></canvas>
          <div class="views" role="group" aria-label="Camera">${VIEWS.map(([k, n]) => `<button data-view="${k}" aria-pressed="false">${n}</button>`).join("")}</div>
          <div class="mirror-tag">Mirror practice</div><div class="word" aria-live="polite"></div>
          <div class="fingers">${FINGERS.map(([k, n, c]) => `<span data-f="${k}"><i style="background:${c}"></i>${n}</span>`).join("")}</div>
          <div class="wait" role="status">Loading the instructor</div></div>
        <div class="says"></div>
        <div class="score" tabindex="0" role="slider" aria-label="Position in the sign" aria-valuemin="0"><canvas></canvas><div class="head"></div></div>
        <div class="bar">
          <div class="set"><button data-do="again" class="move" title="Replay from the start" aria-label="Replay from the start">${svg(ICON.again)}</button>
            <button data-do="back" class="move" title="One frame back (left arrow)" aria-label="One frame back">${svg(ICON.back)}</button>
            <button data-do="play" class="play" title="Play or pause (space)"></button>
            <button data-do="next" class="move" title="One frame on (right arrow)" aria-label="One frame on">${svg(ICON.next)}</button>
            <button data-do="loop" title="Repeat" aria-label="Repeat">${svg(ICON.loop)}</button></div>
          <div class="set" role="group" aria-label="Speed">${[0.25, 0.5, 0.75, 1].map((r) => `<button data-rate="${r}">${r}×</button>`).join("")}</div>
          <div class="set"><button data-do="joints" title="Draw the finger bones and joints">Joints</button><button data-do="path" title="Draw the way each hand goes">Path</button>
            <button data-do="mirror" title="Swap left and right, to copy it like a mirror">Mirror practice</button></div>
        </div>
      </div>
      <aside class="side"></aside></section>`);
    root.replaceChildren(box);
    this.$ = (q) => box.querySelector(q);
    this.stageBox = this.$(".stage");
    this.#name();
    this.score = new Score(this.$(".score"), (t) => { this.pause(); this.range = null; this.seek(t); this.#sync(); });
    this.score.lefty = this.o.lefty;
    box.addEventListener("click", (e) => this.#click(e.target.closest("button")));
    box.addEventListener("keydown", (e) => this.#key(e));
  }

  #panel(s) {
    const r = s.record, side = this.$(".side");
    side.append(el(`<div><h2>${esc(s.label)}</h2><p class="sub">${esc(s.about || "")}</p></div>`));
    const steps = el(`<ol class="steps"></ol>`);
    (s.steps || []).forEach((x, i) => steps.append(el(`<li><button data-step="${i}" aria-pressed="false"><b>${esc(x.title)}</b><span>${esc(x.text)}</span></button></li>`)));
    side.append(steps);
    side.append(el(`<div class="hand" role="group" aria-label="Signing hand">I sign with my <button data-hand="r">right</button><button data-hand="l">left</button> hand</div>`));
    if (r) {
      side.append(el(`<details class="${esc(r.status)}"><summary><i></i>${esc(r.label)}</summary>
        <p>${esc(r.reviewer)}</p><p>${esc(r.source)}</p>
        ${r.limits?.length ? `<ul>${r.limits.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</details>`));
    }
  }

  async #start(root, base) {
    const began = performance.now();
    const small = Math.min(innerWidth, innerHeight) < 520 || /Android|iPhone|iPad/.test(navigator.userAgent);
    this.avatar = new Avatar();
    // The skin's pictures go to the graphics card one by one, as they arrive.
    const send = (t) => { if (this.stage) this.stage.renderer.initTexture(t); };
    const here = this.avatar.load((f) => base + f, { maxTexture: small ? 1024 : 4096, hair: small ? 0.55 : 1, taps: small ? 7 : 14, send });
    this.stage = new Stage(this.$(".gl"), { quality: small ? "low" : "high", check: this.o.check });
    this.overlay = new Overlay(this.$(".marks"), this.avatar, this.stage);
    this.cameras = new Cameras(this.stage.camera);
    this.cameras.frame(this.clips);
    this.score.set(this.seq, this.data.signs.map((x) => x.label));
    this.#resize(); this.#sync();
    await here;
    this.stage.scene.add(this.avatar.group);
    this.stage.hidden.push(this.avatar.hair, ...this.avatar.meshes.filter((m) => ["brows", "lashes"].includes(m.name)));
    this.ratio = this.top = Math.min(devicePixelRatio || 1, 2);
    this.dominant = this.clips[0].dominant || "r";
    this.#resize();
    this.view(this.o.view, true);
    this.cameras.update(1);
    this.avatar.apply(this.clips[0], this.seq.at(0).pose);
    await Promise.all([this.stage.prepare(this.avatar.meshes), this.avatar.dressed]);
    new ResizeObserver(() => this.#resize()).observe(this.box);
    this.#drag();
    this.visible = true;
    new IntersectionObserver((e) => { this.visible = e[e.length - 1].isIntersecting; }).observe(this.stageBox);
    if (this.o.at != null) this.seek(this.o.at);
    if (this.o.play && !matchMedia("(prefers-reduced-motion: reduce)").matches) this.play(); else if (this.o.at == null) this.seek(this.seq.timeOf(0, this.clips[0].on));
    this.last = performance.now(); this.slow = 0; this.frames = 0;
    this.#draw(0);
    this.stageBox.classList.add("ready");
    const tick = (now) => {
      requestAnimationFrame(tick);
      const dt = Math.min(0.1, (now - this.last) / 1000); this.last = now;
      if (!this.visible || document.hidden) return;
      this.#advance(dt); this.#draw(dt); this.#pace(dt);
    };
    requestAnimationFrame(tick);
    this.ready = true;
    root.dispatchEvent(new CustomEvent("instructor-ready"));
    console.log(`LOG viewer ready after ${Math.round(performance.now() - began)} ms`);
  }

  #sorry() {
    this.$(".wait").innerHTML = "The 3D picture needs WebGL, which this browser or device has switched off.<br>Turn on hardware acceleration in the browser's settings, then reload. The steps still work as text.";
  }

  // keeps to 60 pictures a second by drawing fewer pixels when the device cannot follow
  #pace(dt) {
    this.slow += dt; this.frames++;
    if (this.slow < 0.8) return;
    const ms = this.slow / this.frames * 1000; this.slow = 0; this.frames = 0; this.ms = ms;
    let r = this.ratio;
    if (ms > 19) r = Math.max(0.6, r * 0.85); else if (ms < 17.4 && r < this.top && !this.held) r = Math.min(this.top, r * 1.08);
    if (ms > 19) this.held = true;                       // found the limit: do not creep back over it
    if (Math.abs(r - this.ratio) > 0.02) { this.ratio = r; this.#resize(); }
  }

  #resize() {
    const b = this.box, w = b.clientWidth;
    b.classList.toggle("wide", w >= 860);
    b.style.setProperty("--stage", `${Math.round(Math.min(Math.max(300, w * 0.95), this.o.stage || 520))}px`);
    const W = this.stageBox.clientWidth, H = this.stageBox.clientHeight;
    if (!W || !H) return;
    this.stage.resize(W, H, this.ratio || 1);
    this.overlay.resize(W, H, Math.min(devicePixelRatio || 1, 2));
    if (this.aspect && Math.abs(this.aspect - W / H) > 0.01) { this.aspect = W / H; if (!this.cameras.free) this.cameras.go(this.cameras.name, this.aspect, this.away); }
    this.aspect = W / H;
    this.score.draw();
  }

  // -- playing ------------------------------------------------------------------------------
  play() { if (this.t >= this.#end() - 1e-3) this.t = this.#begin(); this.playing = true; this.rest = 0; this.#sync(); }
  pause() { this.playing = false; this.#sync(); }
  seek(t) { this.t = Math.min(this.seq.duration, Math.max(0, t)); }
  step(n) {
    this.pause();
    const c = this.clips[this.seq.at(this.t).clip];
    this.seek((Math.round(this.t * c.fps) + n) / c.fps);
  }
  #begin() { return this.range ? this.range[0] : 0; }
  #end() { return this.range ? this.range[1] : this.seq.duration; }

  #advance(dt) {
    if (!this.playing) return;
    this.clock += dt;
    if (this.rest > 0) { this.rest -= dt; if (this.rest <= 0) this.t = this.#begin(); return; }
    this.t += dt * this.rate;
    if (this.t >= this.#end()) {
      this.t = this.#end();
      if (this.loop) this.rest = this.range ? 0.35 : 0.5; else this.pause();
    }
  }

  // -- drawing ------------------------------------------------------------------------------
  #draw(dt) {
    const now = this.seq.at(this.t), clip = this.clips[now.clip], a = this.avatar;
    a.apply(clip, now.pose, this.clock, 1);
    a.group.updateMatrixWorld(true);
    const eyes = this.cameras.name === "eyes" && !this.cameras.free;
    if (eyes !== this.headless) {
      this.headless = eyes; a.hair.visible = !eyes;
      for (const m of a.meshes) {
        if (HEAD.has(m.name)) m.visible = !eyes;

      }
    }
    this.cameras.update(dt || 1, this.cameras.name === "hands" ? this.#hands(clip, now.frame) : null);
    this.stage.render();
    const o = this.overlay, sides = ["r", "l"].filter((s) => clip.used[s] && now.frame >= clip.used[s][0] - 4 && now.frame <= clip.used[s][1] + 4);
    o.clear();
    if (this.show.path) o.path(clip, now.frame, sides);
    if (this.show.joints) { o.joints(sides, clip.active); o.names(sides); }
    this.score.move(this.t);
    if (this.clips.length > 1) { const w = now.moving ? "" : this.data.signs[now.clip].label; if (w !== this.word) this.$(".word").textContent = this.word = w; }
    if (Math.abs(this.t - (this.told ?? -1)) > 0.2) { this.told = this.t; const s = this.$(".score"); s.setAttribute("aria-valuemax", this.seq.duration.toFixed(2)); s.setAttribute("aria-valuenow", this.t.toFixed(2)); s.setAttribute("aria-valuetext", `${this.t.toFixed(1)} of ${this.seq.duration.toFixed(1)} seconds`); }
  }

  // centre and size of the working hands, for the hand camera
  #hands(clip, frame) {
    const lo = new Vector3(9, 9, 9), hi = new Vector3(-9, -9, -9), p = new Vector3();
    const sides = ["r", "l"].filter((s) => clip.used[s] && frame >= clip.used[s][0] - 2 && frame <= clip.used[s][1] + 2);
    for (const s of sides.length ? sides : [this.dominant]) for (const j of ["hand", "index_03", "pinky_03", "middle_03", "thumb_03"]) {
      this.avatar.joint(`${j}_${s}`, p); lo.min(p); hi.max(p);
    }
    const c = lo.clone().add(hi).multiplyScalar(0.5), half = Math.max(0.13, (hi.x - lo.x) / 2 / Math.max(this.aspect, 0.5) + 0.05, (hi.y - lo.y) / 2 + 0.05);
    c.size = Math.min(half / Math.tan(11 * Math.PI / 180) + 0.1, 2.4);
    return c;
  }

  get flipped() { return this.cameras?.name === "eyes" && !this.cameras.free ? this.o.lefty : this.o.mirror !== this.o.lefty; }

  view(name, jump) {
    if (name === "side" && this.cameras.name === "side" && !jump && !this.cameras.free) this.away = this.away === "r" ? "l" : "r";
    else if (name === "side" || !this.away) this.away = this.dominant;
    this.cameras.go(name, this.aspect, this.away, jump);
    this.#sync();
  }

  #says() {
    const c = this.cameras, left = this.o.lefty ? "left" : "right", eyes = c?.name === "eyes" && !c.free;
    if (!c) return "";
    if (eyes) return "As the signer sees it. Hold your own hands like this.";
    if (this.o.mirror) return `Mirror practice: left and right are swapped. Copy it like a mirror, with your ${left} hand leading on the same side as in the picture.`;
    if (c.free) return "Drag to turn, scroll or pinch to zoom, double-click for the starting view.";
    return { front: `As you see a person who signs to you: the instructor's ${left} hand is on ${this.o.lefty ? "the right" : "the left"} of the picture.`,
      side: "From the side you can see how far the hands are from the body. Press Side again for the other side.",
      hands: "The camera follows the hands. Turn on Joints to see each finger.", face: "The face is part of the sign. Watch the eyebrows, mouth and head." }[c.name];
  }

  #sync() {
    const b = this.box, on = (q, v) => b.querySelectorAll(q).forEach((x) => x.setAttribute("aria-pressed", String(v(x))));
    on("[data-view]", (x) => this.cameras && !this.cameras.free && x.dataset.view === this.cameras.name);
    on("[data-rate]", (x) => +x.dataset.rate === this.rate);
    on("[data-hand]", (x) => (x.dataset.hand === "l") === Boolean(this.o.lefty));
    on("[data-step]", (x) => +x.dataset.step === this.at);
    for (const [k, v] of [["loop", this.loop], ["joints", this.show.joints], ["path", this.show.path], ["mirror", this.o.mirror]]) this.$(`[data-do=${k}]`).setAttribute("aria-pressed", String(Boolean(v)));
    const p = this.$("[data-do=play]"), icon = this.playing ? "pause" : "play";
    if (p.dataset.icon !== icon) { p.dataset.icon = icon; p.innerHTML = svg(ICON[icon]); p.setAttribute("aria-label", this.playing ? "Pause" : "Play"); }
    this.stageBox.classList.toggle("flip", this.flipped);
    this.stageBox.classList.toggle("flipped", this.o.mirror && !(this.cameras?.name === "eyes" && !this.cameras.free));
    if (this.overlay) { this.overlay.flip = this.flipped; this.overlay.lefty = this.o.lefty; }
    this.$(".fingers").classList.toggle("on", this.show.joints);
    const active = this.clips[0].active || [];
    b.querySelectorAll(".fingers span").forEach((x) => x.classList.toggle("off", this.clips.length === 1 && active.length > 0 && !active.includes(x.dataset.f)));
    const says = this.#says();
    if (this.said !== says) this.$(".says").textContent = this.said = says;
  }

  // -- input --------------------------------------------------------------------------------
  #click(b) {
    if (!b || !this.cameras) return;
    const d = b.dataset;
    if (d.view) { this.at = null; this.view(d.view); }
    if (d.rate) this.rate = +d.rate;
    if (d.hand) { this.o.lefty = d.hand === "l"; this.score.lefty = this.o.lefty; this.score.draw(); }
    if (d.step != null) this.#lesson(+d.step);
    if (d.do === "play") this.playing ? this.pause() : this.play();
    if (d.do === "again") { this.range = null; this.at = null; this.t = 0; this.play(); }
    if (d.do === "back") this.step(-1);
    if (d.do === "next") this.step(1);
    if (d.do === "loop") this.loop = !this.loop;
    if (d.do === "joints" || d.do === "path") this.show[d.do] = !this.show[d.do];
    if (d.do === "mirror") this.o.mirror = !this.o.mirror;
    this.#sync();
  }

  // a step of the explanation: the right camera, moment and marks for what it talks about
  #lesson(i) {
    if (this.at === i) { this.at = null; this.range = null; this.show = { joints: false, path: false }; this.view("front"); this.play(); return; }
    this.at = i;
    const c = this.clips[0], s = this.data.signs[0].steps[i], at = (f) => this.seq.timeOf(0, f);
    this.show = { joints: s.focus === "hands", path: s.focus === "path" };
    this.view({ hands: "hands", path: "front", place: "front", face: "face" }[s.focus] || "front");
    this.range = [at(s.a ?? c.on), at(s.b ?? c.off)];
    if (s.focus === "path" || s.focus === "face") { this.t = this.range[0]; this.rate = 0.5; this.play(); } else { this.pause(); this.seek(at(s.still ?? c.on)); }
  }

  #key(e) {
    if (e.target.closest("summary") || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (k === " " && e.target.tagName !== "BUTTON") this.playing ? this.pause() : this.play();
    else if (k === "ArrowLeft") this.step(-1);
    else if (k === "ArrowRight") this.step(1);
    else if (k === "Home") { this.pause(); this.seek(0); }
    else if (k === "End") { this.pause(); this.seek(this.seq.duration); }
    else return;
    e.preventDefault(); this.#sync();
  }

  #drag() {
    const s = this.stageBox, held = new Map();
    let gap = 0;
    s.addEventListener("pointerdown", (e) => { if (e.target.closest("button")) return; s.setPointerCapture(e.pointerId); held.set(e.pointerId, [e.clientX, e.clientY]); gap = 0; });
    s.addEventListener("pointermove", (e) => {
      const p = held.get(e.pointerId);
      if (!p) return;
      const dx = e.clientX - p[0], dy = e.clientY - p[1];
      held.set(e.pointerId, [e.clientX, e.clientY]);
      if (held.size === 1) { const was = this.cameras.free; this.cameras.turn((this.flipped ? -dx : dx) * 0.008, dy * 0.006); if (!was) this.#sync(); return; }
      const [a, b] = [...held.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (gap) this.cameras.scale(gap / d);
      gap = d;
    });
    for (const n of ["pointerup", "pointercancel"]) s.addEventListener(n, (e) => { held.delete(e.pointerId); gap = 0; });
    s.addEventListener("wheel", (e) => { e.preventDefault(); this.cameras.scale(Math.exp(e.deltaY * 0.0012)); }, { passive: false });
    s.addEventListener("dblclick", (e) => { if (!e.target.closest("button")) this.view("front"); });
  }
}

// Loads the character out of sight and lets go of it again. The browser keeps the files and the
// built shaders, so the first viewer the person opens is there at once.
async function warm(base = "/app/static/") {
  const began = performance.now(), stage = new Stage(document.createElement("canvas")), avatar = new Avatar();
  try {
    stage.resize(64, 64, 1);
    await avatar.load((f) => base + f, { send: (t) => stage.renderer.initTexture(t) });
    stage.scene.add(avatar.group);
    await Promise.all([stage.prepare(avatar.meshes), avatar.dressed]);
    stage.render();
    // Letting go while the graphics card still works would hold up the page on screen.
    const gl = stage.renderer.getContext(), done = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    while (gl.clientWaitSync(done, 0, 0) === gl.TIMEOUT_EXPIRED) await new Promise((go) => setTimeout(go, 16));
    console.log(`LOG instructor warmed up in ${Math.round(performance.now() - began)} ms`);
  } finally { stage.renderer.dispose(); stage.renderer.forceContextLoss(); }
}

window.SignInstructor = { mount: (root, data) => new Viewer(root, data), warm: () => warm().catch((e) => console.warn(e)) };
