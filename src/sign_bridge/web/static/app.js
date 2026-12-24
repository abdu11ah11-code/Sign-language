// SignBridge web app. The browser opens the camera and finds hand, body and lip
// points with MediaPipe Holistic; only those numbers go to the laptop, which runs
// the trained models and answers with the signs it recognized.

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

// ── landmark layout: must match sign_bridge/capture/holistic.py ──────────────
const POSE = [0, 2, 5, 9, 11, 12, 13, 14, 15, 16, 23, 24];
const LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
const RAW = (21 + 21 + POSE.length + LIPS.length) * 3; // 282
const HAND_LINKS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const ARM_LINKS = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];

const EXAMPLES = {
  asl: ["Hello, thank you", "My mom is thirsty, give her water", "Dad likes pizza",
        "Where is the dog?", "I am sleepy, time for bed", "See you tomorrow"],
  psl: [],
};

// ── settings (kept on this device) ───────────────────────────────────────────
const store = {
  get(k, d) { try { const v = localStorage.getItem("sb." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("sb." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};
const S = {
  lang: store.get("lang", "asl"),
  tab: "sign",
  textSize: store.get("textSize", 18),
  contrast: store.get("contrast", false),
  theme: store.get("theme", null),
  autoSpeak: store.get("autoSpeak", true),
  voice: store.get("voice", ""),
  showPoints: store.get("showPoints", true),
  fast: store.get("fast", false),
  slow: false, mirror: false,
};
const app = {
  status: null, ws: null, wsReady: false, holistic: null, stream: null, running: false, starting: false,
  facing: "user", last: null, words: [], history: [], lastSaid: null, sentenceBusy: false,
  stateTimer: 0, recorder: null, retry: 0, subtitleUntil: 0, lastUnsure: null,
};

// ── small helpers ────────────────────────────────────────────────────────────
function toast(text, ms = 3200) {
  const t = $("#toast"); t.textContent = text; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => { t.hidden = true; }, ms);
}
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
}
function icon(id) { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); const u = document.createElementNS("http://www.w3.org/2000/svg", "use"); u.setAttribute("href", "#" + id); s.append(u); return s; }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function loadScript(src) {
  return new Promise((res, rej) => {
    if ($(`script[src="${src}"]`)) return res();
    const s = el("script", { src, crossorigin: "anonymous" }); s.onload = res; s.onerror = () => rej(new Error("could not load " + src));
    document.head.append(s);
  });
}
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let body = null; try { body = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw new Error((body && body.error) || `${r.status} ${r.statusText}`);
  return body;
}
const langName = () => (S.lang === "psl" ? "PSL" : "ASL");

// ── appearance ───────────────────────────────────────────────────────────────
function applyLook() {
  const root = document.documentElement;
  root.style.setProperty("--base", S.textSize + "px");
  root.dataset.contrast = S.contrast ? "high" : "";
  if (S.theme) root.dataset.theme = S.theme; else delete root.dataset.theme;
  $("#text-size").value = S.textSize; $("#text-size-out").textContent = S.textSize;
  $("#contrast").checked = S.contrast;
  $("#theme-dark").checked = S.theme ? S.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  $("#auto-speak").checked = S.autoSpeak; $("#show-points").checked = S.showPoints; $("#fast-mode").checked = S.fast;
}

// ── tabs and language ────────────────────────────────────────────────────────
function showTab(tab) {
  S.tab = tab;
  $$("[data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $$(".view").forEach((v) => { v.hidden = v.dataset.view !== tab; });
  if (tab === "talk") renderLog();
  history.replaceState(null, "", tab === "sign" ? location.pathname : "#" + tab);
}

function setLang(lang) {
  if (lang === S.lang) return;
  S.lang = lang; store.set("lang", lang);
  $$("[data-lang]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.lang === lang)));
  $("#lang-badge").textContent = langName();
  clearSentence();
  setNow(null);
  if (app.running) connect();
  refreshStatus();
  if ($("#heard").dataset.text) translate($("#heard").dataset.text, false);
  renderSuggest();
}

// ── status from the laptop ───────────────────────────────────────────────────
async function refreshStatus() {
  try {
    app.status = await api(`/api/status?lang=${S.lang}`);
  } catch (e) {
    setStatus("error", "Laptop not reachable"); return;
  }
  const st = app.status;
  const m = st.models[S.lang];
  if (!st.local) {
    $("#privacy-note").textContent = "Prototype, not a certified interpreter. Your video stays in your browser: only hand, body and lip points are sent to the server. Voice recordings are sent to be written down and are not kept. The 3D signer's movements are adapted from Google's ASL Signs dataset (CC BY 4.0).";
  }
  $("#asl-info").textContent = st.models.asl.error ? "Not installed" : "250 signs";
  $("#psl-info").textContent = st.models.psl.error ? "Not installed" : "40 Urdu letters";
  $("#open-phone").hidden = !st.local;
  $("#ai-field").hidden = !st.local;
  $("#ai-state").textContent = st.ai
    ? "AI sentences are on: your signs are turned into a natural English sentence."
    : "No AI key yet, so the signs are shown as plain words. Add a key to get full sentences.";
  if (m.error && !app.running) {
    $("#empty-title").textContent = `${langName()} isn't installed on this laptop`;
    $("#empty-text").textContent = m.error;
  } else if (!app.running) {
    $("#empty-title").textContent = S.lang === "psl" ? "Fingerspell Urdu letters" : "Sign to your camera";
    $("#empty-text").textContent = S.lang === "psl"
      ? "Hold each letter shape steady for a moment. Lower your hand to finish a word."
      : "Stand back so your hands and shoulders are in view. Pause briefly between signs, and lower your hands to end a sentence.";
  }
  $("#signer-hint").textContent = st.signer
    ? `Type or speak a sentence. The 3D signer knows ${st.signerSigns} ${langName()} signs.`
    : `The 3D signer has no ${langName()} signs installed on this laptop yet.`;
}

// ── camera and tracking ──────────────────────────────────────────────────────
const video = el("video", { playsinline: true, muted: true, autoplay: true, class: "feed" });
video.muted = true;
Object.assign(video.style, { position: "fixed", width: "2px", height: "2px", opacity: "0", pointerEvents: "none", right: "0", bottom: "0" });
document.body.append(video);
const stageCanvas = $("#overlay");
const sctx = stageCanvas.getContext("2d");
const pip = $("#pip-canvas"); const pctx = pip.getContext("2d");
// The stage draws the camera picture on its canvas, with the tracked points on top.

function setStatus(state, text) {
  const s = $("#status"); s.dataset.state = state; $("#status-text").textContent = text;
  $("#pip-label").textContent = text;
}

async function startCamera() {
  if (app.running || app.starting) return;
  if (!window.isSecureContext) {
    showStageMessage("This link can't open the camera",
      "Phone browsers only allow the camera on a secure (https) link. On the laptop, start SignBridge with: sign-bridge-web --phone, then scan the new QR code.");
    return;
  }
  if (app.status && app.status.models[S.lang].error) { toast(app.status.models[S.lang].error); return; }
  app.starting = true; setCamButtons();
  setStatus("loading", "Opening camera…");
  try {
    app.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: app.facing, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
    });
  } catch (e) {
    app.starting = false; setCamButtons();
    const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
    showStageMessage(denied ? "Camera permission is off" : "No camera found",
      denied ? "Allow camera access for this site in your browser settings, then try again."
             : "Connect a camera, or close other apps that are using it, then try again.");
    setStatus("error", denied ? "Camera blocked" : "No camera");
    return;
  }
  video.srcObject = app.stream;
  await video.play().catch(() => {});
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  $("#flip").hidden = cams.length < 2;
  try {
    setStatus("loading", "Loading hand tracking…");
    await ensureHolistic();
  } catch (e) {
    stopCamera();
    showStageMessage("Hand tracking couldn't load", "This needs internet once to download MediaPipe (about 30 MB). Check the connection and try again.");
    setStatus("error", "Tracking not loaded");
    app.starting = false; setCamButtons(); return;
  }
  app.running = true; app.starting = false;
  $("#stage").dataset.live = "1"; $("#stage-empty").hidden = true;
  setCamButtons();
  connect();
  requestAnimationFrame(draw);
  track();
}

function stopCamera() {
  app.running = false;
  if (app.stream) app.stream.getTracks().forEach((t) => t.stop());
  app.stream = null; video.srcObject = null;
  if (app.ws) { try { app.ws.close(); } catch { /* closed */ } app.ws = null; }
  $("#stage").dataset.live = "0"; $("#stage-empty").hidden = false;
  $("#caption").classList.remove("on");
  sctx.clearRect(0, 0, stageCanvas.width, stageCanvas.height); pctx.clearRect(0, 0, pip.width, pip.height);
  setStatus("off", "Camera off"); setCamButtons();
}

function showStageMessage(title, text) {
  $("#empty-title").textContent = title; $("#empty-text").textContent = text;
  $("#stage-empty").hidden = false;
}

function setCamButtons() {
  const on = app.running;
  for (const b of [$("#toggle-cam"), $("#talk-cam")]) {
    b.dataset.on = on ? "1" : "0";
    b.disabled = app.starting;
    b.querySelector("use").setAttribute("href", on ? "#i-stop" : (b.id === "talk-cam" ? "#i-hand" : "#i-play"));
    b.querySelector("span").textContent = app.starting ? "Starting…" : on ? "Stop camera" : "Start camera";
  }
  $("#start-cam").disabled = app.starting;
  $(".dock-sign").hidden = !on && !app.starting;   // the stage has its own start button
}

async function ensureHolistic() {
  if (app.holistic) { app.holistic.setOptions(holisticOptions()); return; }
  await loadScript("/vendor/holistic/holistic.js");
  const h = new window.Holistic({ locateFile: (f) => `/vendor/holistic/${f}` });
  h.setOptions(holisticOptions());
  h.onResults(onResults);
  await h.initialize();
  app.holistic = h;
}
function holisticOptions() {
  // selfieMode flips the picture before tracking, exactly like the desktop app does,
  // so the models see the same thing from a phone as from the laptop webcam.
  return { modelComplexity: S.fast ? 0 : 1, smoothLandmarks: true, refineFaceLandmarks: false,
           minDetectionConfidence: 0.5, minTrackingConfidence: 0.5, selfieMode: true };
}

async function track() {
  let lastSent = 0;
  while (app.running) {
    if (video.readyState < 2 || document.hidden) { await sleep(60); continue; }
    const now = performance.now();
    const wait = 33 - (now - lastSent);           // at most ~30 frames a second
    if (wait > 0) await sleep(wait);
    lastSent = performance.now();
    try { await app.holistic.send({ image: video }); } catch (e) { await sleep(200); }
  }
}

function pack(res, t) {
  const buf = new Float32Array(2 + RAW);
  const put = (list, idx, at) => {
    if (!list) return;
    for (let j = 0; j < idx.length; j++) {
      const p = list[idx[j]]; if (!p) continue;
      buf[at + j * 3] = p.x; buf[at + j * 3 + 1] = p.y; buf[at + j * 3 + 2] = p.z || 0;
    }
  };
  const ALL21 = [...Array(21).keys()];
  put(res.leftHandLandmarks, ALL21, 2);
  put(res.rightHandLandmarks, ALL21, 2 + 63);
  put(res.poseLandmarks, POSE, 2 + 126);
  put(res.faceLandmarks, LIPS, 2 + 162);
  buf[0] = t;
  buf[1] = (res.leftHandLandmarks ? 1 : 0) | (res.rightHandLandmarks ? 2 : 0);
  return buf;
}

function onResults(res) {
  app.last = res;
  if (app.ws && app.wsReady && app.ws.readyState === 1 && app.ws.bufferedAmount < 256 * 1024) {
    app.ws.send(pack(res, performance.now() / 1000).buffer);
  }
  const hands = !!(res.leftHandLandmarks || res.rightHandLandmarks);
  if (!hands && app.wsReady) setStatus("watching", S.lang === "psl" ? "Show your hand" : "Show your hands");
}

function draw() {
  if (!app.running) return;
  requestAnimationFrame(draw);
  if (video.readyState < 2) return;
  const w = video.videoWidth, h = video.videoHeight;
  if (stageCanvas.width !== w) { stageCanvas.width = w; stageCanvas.height = h; }
  const front = app.facing === "user";
  paint(sctx, w, h, front);
  if (S.tab === "talk") {
    if (pip.width !== 320) { pip.width = 320; pip.height = Math.round(320 * h / w); }
    pctx.drawImage(stageCanvas, 0, 0, pip.width, pip.height);
  }
}

function paint(ctx, w, h, front) {
  ctx.save();
  if (front) { ctx.translate(w, 0); ctx.scale(-1, 1); }   // a selfie view, like a mirror
  ctx.drawImage(video, 0, 0, w, h);
  ctx.restore();
  const r = app.last;
  if (!S.showPoints || !r) return;
  // Landmarks come from the flipped (selfie) picture: they line up with the mirrored view.
  const X = (p) => (front ? p.x : 1 - p.x) * w, Y = (p) => p.y * h;
  const line = (pts, links, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    for (const [a, b] of links) { if (pts[a] && pts[b]) { ctx.moveTo(X(pts[a]), Y(pts[a])); ctx.lineTo(X(pts[b]), Y(pts[b])); } }
    ctx.stroke();
  };
  const dots = (pts, idx, color, size) => {
    ctx.fillStyle = color;
    for (const i of idx) { const p = pts[i]; if (!p) continue; ctx.beginPath(); ctx.arc(X(p), Y(p), size, 0, 6.283); ctx.fill(); }
  };
  const s = Math.max(1.5, w / 320);
  if (r.poseLandmarks) line(r.poseLandmarks, ARM_LINKS, "rgba(183,199,214,.8)", 2 * s);
  if (r.faceLandmarks) dots(r.faceLandmarks, LIPS, "rgba(255,210,63,.9)", 1.2 * s);
  for (const hand of [r.leftHandLandmarks, r.rightHandLandmarks]) {
    if (!hand) continue;
    line(hand, HAND_LINKS, "rgba(244,247,250,.85)", 1.6 * s);
    dots(hand, [...Array(21).keys()], "#F4F7FA", 2.2 * s);
  }
}

// ── connection to the laptop ─────────────────────────────────────────────────
function connect() {
  if (app.ws) { try { app.ws.onclose = null; app.ws.close(); } catch { /* closed */ } }
  app.wsReady = false;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?lang=${S.lang}`);
  ws.binaryType = "arraybuffer";
  app.ws = ws;
  setStatus("loading", `Loading ${langName()} recognizer…`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "ready") {
      app.wsReady = true; app.retry = 0;
      setStatus("watching", m.models > 1 ? `Ready · ${m.models} models` : "Ready");
    } else if (m.type === "error") {
      setStatus("error", "Recognizer unavailable"); toast(m.message, 6000);
    } else if (m.type === "state") onState(m);
  };
  ws.onclose = () => {
    app.wsReady = false;
    if (!app.running || app.ws !== ws) return;
    setStatus("error", "Reconnecting…");
    app.retry = Math.min(app.retry + 1, 6);
    setTimeout(() => { if (app.running && app.ws === ws) connect(); }, 500 * 2 ** app.retry);
  };
}

function send(cmd) { if (app.ws && app.ws.readyState === 1) app.ws.send(JSON.stringify({ cmd })); }

// ── what the recognizer says ─────────────────────────────────────────────────
function onState(m) {
  if (m.hands) setStatus(m.phase === "signing" ? "signing" : "watching", m.phase === "signing" ? "Signing…" : "Watching");
  if (m.event === "sign") {
    if (S.lang === "asl") addWord(m.locked);
    setNow(m.locked, m.confidence, false, m.top);
  } else if (m.unsure && m.top && m.top.length && (!app.lastUnsure || app.lastUnsure !== m.top[0][0])) {
    app.lastUnsure = m.top[0][0];
    setNow(null, m.confidence, true, m.top);
  }
  if (!m.unsure) app.lastUnsure = null;
  if (S.lang === "psl") renderPslWords(m);
  setCaption(m.phase === "signing" ? m.live : null);
  if (m.event === "sentence") finishSentence(m.sentence || "", m.tokens || []);
}

function setNow(sign, conf = 0, unsure = false, top = []) {
  const now = $("#now-sign"), alt = $("#now-alt"), meter = $("#meter");
  if (!sign && !unsure) {
    now.textContent = "Waiting for a sign"; now.classList.add("unsure", "idle");
    alt.textContent = S.lang === "psl" ? "Each letter appears here as you hold it." : "Your signs appear here as you make them.";
    $("#meter-fill").style.width = "0"; return;
  }
  now.classList.remove("idle"); now.classList.toggle("unsure", unsure);
  now.textContent = unsure ? "Not sure" : sign;
  $("#meter-fill").style.width = Math.round(100 * conf) + "%";
  meter.classList.toggle("low", unsure);
  const others = top.filter(([g]) => g !== sign).slice(0, unsure ? 3 : 2);
  alt.textContent = unsure
    ? (others.length ? `Maybe ${others.map(([g]) => g).join(", ")}. Try the sign again, a little slower.` : "Try the sign again, a little slower.")
    : `${Math.round(100 * conf)}% sure${others.length ? ` · next: ${others.map(([g]) => g).join(", ")}` : ""}`;
}

function setCaption(live) {
  const words = S.lang === "asl" ? app.words.slice(-4) : [];
  const cap = $("#caption");
  if (app.subtitleUntil > performance.now() && !words.length && !live) return;   // a finished sentence is showing
  cap.classList.remove("subtitle");
  $("#caption-words").textContent = words.join(" ");
  $("#caption-live").textContent = live ? live + "…" : "";
  cap.classList.toggle("on", !!(words.length || live));
}

function addWord(word) {
  app.words.push(word); app.subtitleUntil = 0;
  const li = el("li", { class: "new" }, word); $("#words").append(li);
  $("#caption-words").innerHTML = "";
  const shown = app.words.slice(-4);
  shown.forEach((w, i) => { const s = el("span", i === shown.length - 1 ? { class: "fresh" } : {}, w); $("#caption-words").append(s, i < shown.length - 1 ? " " : ""); });
  $("#caption").classList.add("on"); $("#caption").classList.remove("subtitle");
  $("#finish").disabled = false; $("#undo-word").disabled = false;
  if (app.lastSaid && !app.sentenceBusy) { $("#said").textContent = ""; $("#said-actions").hidden = true; $("#said-alts").innerHTML = ""; }
}

function renderPslWords(m) {
  const parts = `${m.pending || ""} ${m.word || ""}`.trim().split(/\s+/).filter(Boolean);
  const ol = $("#words"); ol.innerHTML = "";
  parts.forEach((p) => ol.append(el("li", {}, p)));
  $("#finish").disabled = !parts.length;
  $("#undo-word").disabled = true;
}

function undoWord() {
  if (!app.words.length) return;
  app.words.pop(); $("#words").lastElementChild?.remove();
  setCaption(null);
  $("#undo-word").disabled = !app.words.length; $("#finish").disabled = !app.words.length;
}

function clearSentence() {
  app.words = []; $("#words").innerHTML = ""; setCaption(null);
  $("#finish").disabled = true; $("#undo-word").disabled = true;
}

async function finishSentence(serverSentence, tokens) {
  const signs = S.lang === "asl" ? [...app.words] : (tokens.length ? tokens : serverSentence.split(/\s+/).filter(Boolean));
  if (!signs.length) return;
  clearSentence();
  app.sentenceBusy = true;
  const said = $("#said");
  said.classList.add("pending"); said.textContent = signs.join(" ") + " …";
  $("#said-actions").hidden = true; $("#said-alts").innerHTML = "";
  let result;
  try { result = await api("/api/compose", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ signs, lang: S.lang }) }); }
  catch { result = { sentences: [signs.join(" ")], source: "plain", error: "laptop not reachable" }; }
  app.sentenceBusy = false;
  const best = result.sentences[0] || signs.join(" ");
  showSaid(best, result.sentences.slice(1), result.source, result.error);
  showSubtitle(best);
  const entry = { who: "signer", text: best, signs, time: new Date() };
  app.history.push(entry); app.lastSaid = entry;
  if (S.tab === "talk") renderLog();
  if (S.autoSpeak) speak(best);
}

function showSubtitle(text) {
  // The finished sentence sits on the camera picture like a subtitle for a few seconds,
  // so a signer facing the phone can read it without scrolling.
  app.subtitleUntil = performance.now() + 6000;
  const cap = $("#caption");
  $("#caption-words").textContent = text; $("#caption-live").textContent = "";
  cap.classList.add("on", "subtitle");
  clearTimeout(showSubtitle.timer);
  showSubtitle.timer = setTimeout(() => { if (performance.now() >= app.subtitleUntil) { cap.classList.remove("subtitle"); setCaption(null); } }, 6100);
}

function showSaid(text, alts = [], source = "", error = "") {
  const said = $("#said"); said.classList.remove("pending"); said.innerHTML = "";
  said.append(el("mark", {}, text));
  $("#said-actions").hidden = false;
  $("#said-source").textContent = source === "plain"
    ? (error && error !== "no API key" ? `Plain words (${error})` : "Plain words") : "Written by AI from your signs";
  const box = $("#said-alts"); box.innerHTML = "";
  alts.forEach((a) => box.append(el("button", { type: "button", onclick: () => {
    if (app.lastSaid) app.lastSaid.text = a;
    showSaid(a, [text, ...alts.filter((x) => x !== a)], source); if (S.autoSpeak) speak(a);
  } }, `Or: ${a}`)));
}

// ── speaking out loud ────────────────────────────────────────────────────────
function voices() { return window.speechSynthesis ? speechSynthesis.getVoices() : []; }
function fillVoices() {
  const sel = $("#voice"); const list = voices().filter((v) => /^en|^ur/i.test(v.lang));
  sel.innerHTML = ""; sel.append(el("option", { value: "" }, "Default voice"));
  list.forEach((v) => sel.append(el("option", { value: v.name, selected: v.name === S.voice }, `${v.name} (${v.lang})`)));
}
function speak(text) {
  if (!window.speechSynthesis || !text) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  const v = voices().find((x) => x.name === S.voice); if (v) u.voice = v; else u.lang = "en-US";
  u.rate = 0.98; speechSynthesis.speak(u);
}

// ── words → signs ────────────────────────────────────────────────────────────
async function translate(text, log = true) {
  text = (text || "").trim(); if (!text) return;
  const heard = $("#heard"); heard.textContent = text; heard.dataset.text = text;
  if (log) { app.history.push({ who: "speaker", text, time: new Date() }); if (S.tab === "talk") renderLog(); }
  let plan;
  try { plan = await api(`/api/plan?lang=${S.lang}&text=${encodeURIComponent(text)}`); }
  catch (e) { toast("The laptop didn't answer. Is SignBridge still running?"); return; }
  const ol = $("#plan"); ol.innerHTML = "";
  plan.words.forEach((w) => ol.append(el("li", w.sign ? {} : { class: "missing", title: "No sign for this word yet" }, w.sign || w.word)));
  $("#plan-note").textContent = plan.missing.length
    ? `No sign yet for ${plan.missing.join(", ")}; those words are skipped.` : "";
  if (plan.playable) playSigner($("#signer"), text);
  else {
    $("#signer-stage").dataset.live = "0"; $("#signer-empty").hidden = false;
    $("#signer-hint").textContent = plan.known ? "None of these words has a sign yet. Try one of these:" : $("#signer-hint").textContent;
  }
}

function signerUrl(text, h) {
  return `/api/signer?lang=${S.lang}&slow=${S.slow ? 1 : 0}&mirror=${S.mirror ? 1 : 0}&h=${Math.round(h)}&text=${encodeURIComponent(text)}`;
}
function playSigner(frame, text) {
  const stage = frame.closest(".stage") || frame.parentElement;
  const h = Math.max(300, (stage.clientHeight || 480) - 10);
  frame.onload = () => { if (stage.dataset) stage.dataset.live = "1"; };
  frame.src = signerUrl(text, h);
  if (frame.id === "signer") $("#signer-empty").hidden = true;
}

function renderSuggest() {
  const box = $("#suggest"); box.innerHTML = "";
  (EXAMPLES[S.lang] || []).forEach((t) => box.append(el("button", { type: "button", onclick: () => { $("#speak-text").value = t; translate(t); } }, t)));
}

// ── microphone (Whisper on the laptop) ───────────────────────────────────────
function micButton(btn, onText) {
  const start = async () => {
    if (app.recorder) return stop();
    if (!window.isSecureContext) { toast("The microphone needs the secure (https) link."); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      await ctx.resume();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const chunks = [];
      proc.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      src.connect(proc); proc.connect(ctx.destination);
      app.recorder = { stream, ctx, proc, src, chunks, btn, started: performance.now() };
      btn.setAttribute("aria-pressed", "true"); btn.setAttribute("aria-label", "Stop and send");
      toast("Listening… tap the microphone again when you're done.", 2500);
    } catch (e) {
      toast(e && e.name === "NotAllowedError" ? "Microphone permission is off for this site." : "No microphone found.");
    }
  };
  const stop = async () => {
    const r = app.recorder; if (!r) return; app.recorder = null;
    btn.setAttribute("aria-pressed", "false"); btn.setAttribute("aria-label", "Speak");
    r.proc.disconnect(); r.src.disconnect(); r.stream.getTracks().forEach((t) => t.stop());
    const rate = r.ctx.sampleRate; await r.ctx.close();
    if (performance.now() - r.started < 500) { toast("Too short. Tap, speak, then tap again."); return; }
    btn.dataset.busy = "1";
    try {
      const wav = encodeWav(r.chunks, rate, 16000);
      const out = await transcribe(wav);
      if (out.text) onText(out.text); else toast("No speech heard. Try again a bit closer.");
    } catch (e) { toast(e.message || "Couldn't write down the speech.", 5000); }
    finally { btn.dataset.busy = "0"; }
  };
  btn.addEventListener("click", start);
}

let gradio = null;   // the hosted copy's GPU connection, opened on first use
async function transcribe(wav) {
  if (app.status && app.status.hosted) {
    try {
      // Hugging Face lends a GPU per visitor, which only its own client can ask for.
      gradio = gradio || import("https://cdn.jsdelivr.net/npm/@gradio/client@2/dist/index.min.js")
        .then(({ Client }) => Client.connect(location.origin));
      const client = await gradio;
      const bytes = new Uint8Array(await wav.arrayBuffer());
      let bin = ""; for (let i = 0; i < bytes.length; i += 32768) bin += String.fromCharCode(...bytes.subarray(i, i + 32768));
      const res = await client.predict("/transcribe", { wav_base64: btoa(bin) });
      return { text: res.data[0] };
    } catch (e) { gradio = null; console.warn("GPU transcription unavailable, using the CPU", e); }
  }
  return api("/api/transcribe", { method: "POST", headers: { "content-type": "audio/wav" }, body: wav });
}

function encodeWav(chunks, rate, target) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const pcm = new Float32Array(total); let o = 0; for (const c of chunks) { pcm.set(c, o); o += c.length; }
  const ratio = rate / target, n = Math.floor(total / ratio);
  const view = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (at, s) => { for (let i = 0; i < s.length; i++) view.setUint8(at + i, s.charCodeAt(i)); };
  str(0, "RIFF"); view.setUint32(4, 36 + n * 2, true); str(8, "WAVE"); str(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, target, true); view.setUint32(28, target * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  str(36, "data"); view.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * ratio), b = Math.min(total, Math.floor((i + 1) * ratio));
    let s = 0; for (let j = a; j < b; j++) s += pcm[j]; s /= Math.max(1, b - a);
    view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

// ── conversation ─────────────────────────────────────────────────────────────
function renderLog() {
  const log = $("#log"); log.innerHTML = "";
  for (const m of app.history) {
    const time = m.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const tools = el("div", { class: "msg-tools" });
    if (m.who === "signer") {
      tools.append(el("button", { class: "chip-btn", type: "button", onclick: () => speak(m.text) }, icon("i-speaker"), "Speak"));
    } else {
      tools.append(el("button", { class: "chip-btn", type: "button", onclick: () => openSheet(m.text) }, icon("i-hand"), "Watch it signed"));
    }
    log.append(el("li", { class: `msg ${m.who}` },
      el("span", { class: "msg-who" }, `${m.who === "signer" ? "Signed" : "Said"} · ${time}`),
      el("span", { class: "msg-text" }, m.text),
      m.signs && m.signs.join(" ").toLowerCase() !== m.text.toLowerCase().replace(/[.!?]$/, "")
        ? el("span", { class: "msg-signs" }, "Signs: " + m.signs.join(" ")) : null,
      tools));
  }
  log.lastElementChild?.scrollIntoView({ block: "nearest" });
}

function openSheet(text) {
  if (!app.status || !app.status.signer) { toast(`The 3D signer has no ${langName()} signs on this laptop.`); return; }
  $("#sheet-title").textContent = text;
  $("#sheet").hidden = false;
  const f = $("#sheet-signer");
  requestAnimationFrame(() => { f.src = signerUrl(text, f.clientHeight || 480); });
  $("#sheet-close").focus();
}
function closeSheet() { $("#sheet").hidden = true; $("#sheet-signer").src = "about:blank"; }

// ── phone link ───────────────────────────────────────────────────────────────
async function openPhone() {
  const dlg = $("#phone"); dlg.showModal();
  let s;
  try { s = await api("/api/share"); } catch { $("#phone-text").textContent = "Only available on the laptop."; return; }
  const link = s.phone;
  $("#phone-link").textContent = link || "No network address found. Connect the laptop to Wi-Fi.";
  const box = $("#qr"); box.innerHTML = "";
  if (link && window.qrcode) {
    const q = window.qrcode(0, "M"); q.addData(link); q.make();
    box.innerHTML = q.createSvgTag({ cellSize: 6, margin: 0, scalable: true });
  }
  $("#phone-note").textContent = s.secure
    ? "This is a secure link, so the phone camera will work. It stops working when you close SignBridge."
    : `This is a Wi-Fi link, so the phone must be on the same Wi-Fi. Most phone browsers only open the camera on a secure link: stop SignBridge and start it with "sign-bridge-web --phone" to get one.${s.tunnelError ? " (" + s.tunnelError + ")" : ""}`;
}

// ── wiring ───────────────────────────────────────────────────────────────────
function wire() {
  $$("[data-tab]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $$("[data-lang]").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.lang)));
  $("#toggle-cam").addEventListener("click", () => (app.running ? stopCamera() : startCamera()));
  $("#talk-cam").addEventListener("click", () => (app.running ? stopCamera() : startCamera()));
  $("#start-cam").addEventListener("click", startCamera);
  $("#flip").addEventListener("click", async () => {
    app.facing = app.facing === "user" ? "environment" : "user";
    if (app.running) { stopCamera(); await startCamera(); }
  });
  $("#finish").addEventListener("click", () => {
    if (S.lang === "asl" && app.words.length) { send("finish"); finishSentence("", []); }
    else send("finish");
  });
  $("#undo-word").addEventListener("click", undoWord);
  $("#speak-said").addEventListener("click", () => speak($("#said").textContent));
  $("#copy-said").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("#said").textContent); toast("Copied"); }
    catch { toast("Couldn't copy here. Select the sentence instead."); }
  });
  $("#speak-form").addEventListener("submit", (e) => { e.preventDefault(); translate($("#speak-text").value); $("#speak-text").blur(); });
  $("#talk-form").addEventListener("submit", (e) => {
    e.preventDefault(); const t = $("#talk-text").value.trim(); if (!t) return;
    $("#talk-text").value = ""; translate(t); openSheet(t);
  });
  micButton($("#mic"), (t) => { $("#speak-text").value = t; translate(t); });
  micButton($("#talk-mic"), (t) => { translate(t); openSheet(t); });
  $("#slow").addEventListener("change", (e) => { S.slow = e.target.checked; const t = $("#heard").dataset.text; if (t) playSigner($("#signer"), t); });
  $("#mirror").addEventListener("change", (e) => { S.mirror = e.target.checked; const t = $("#heard").dataset.text; if (t) playSigner($("#signer"), t); });
  $("#sheet-close").addEventListener("click", closeSheet);
  $("#sheet").addEventListener("click", (e) => { if (e.target.id === "sheet") closeSheet(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#sheet").hidden) closeSheet(); });

  for (const id of ["open-settings", "open-settings-m"]) $("#" + id).addEventListener("click", () => { fillVoices(); $("#settings").showModal(); });
  $("#open-phone").addEventListener("click", openPhone);
  $("#text-size").addEventListener("input", (e) => { S.textSize = +e.target.value; store.set("textSize", S.textSize); applyLook(); });
  $("#contrast").addEventListener("change", (e) => { S.contrast = e.target.checked; store.set("contrast", S.contrast); applyLook(); });
  $("#theme-dark").addEventListener("change", (e) => { S.theme = e.target.checked ? "dark" : "light"; store.set("theme", S.theme); applyLook(); });
  $("#auto-speak").addEventListener("change", (e) => { S.autoSpeak = e.target.checked; store.set("autoSpeak", S.autoSpeak); });
  $("#voice").addEventListener("change", (e) => { S.voice = e.target.value; store.set("voice", S.voice); speak("Hello"); });
  $("#show-points").addEventListener("change", (e) => { S.showPoints = e.target.checked; store.set("showPoints", S.showPoints); });
  $("#fast-mode").addEventListener("change", (e) => { S.fast = e.target.checked; store.set("fast", S.fast); if (app.holistic) app.holistic.setOptions(holisticOptions()); });
  $("#save-key").addEventListener("click", async () => {
    const key = $("#ai-key").value.trim(); if (!key) return;
    try { await api("/api/key", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ key }) });
          $("#ai-key").value = ""; toast("Key saved. Finished sentences are now written by AI."); refreshStatus(); }
    catch (e) { toast(e.message); }
  });
  if (window.speechSynthesis) speechSynthesis.onvoiceschanged = fillVoices;
  document.addEventListener("visibilitychange", () => { if (!document.hidden && app.running && (!app.ws || app.ws.readyState > 1)) connect(); });
}

function init() {
  $$("[data-lang]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.lang === S.lang)));
  $("#lang-badge").textContent = langName();
  $("#words").dataset.empty = "No signs yet.";
  $("#plan").dataset.empty = "";
  applyLook(); wire(); renderSuggest(); setNow(null); setCamButtons();
  showTab(["speak", "talk"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "sign");
  refreshStatus();
}
init();
