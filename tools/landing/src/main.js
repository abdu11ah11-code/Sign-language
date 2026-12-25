import { HandKit } from "./hand.js";
import { Stage } from "./stage.js";
import { Row, WOOL } from "./row.js";
import { Method } from "./method.js";
import { Crowd } from "./crowd.js";
import { Reach } from "./reach.js";

const $ = (q) => document.querySelector(q), base = document.documentElement.dataset.assets ?? "", HOME = "SIGNBRIDGE";
const spell = $("#name"), said = $("#said"), hint = $("#hint"), root = document.documentElement;

const pause = (ms) => new Promise((go) => setTimeout(go, ms)), painted = () => new Promise((go) => requestAnimationFrame(() => setTimeout(go)));

async function open() {
  const files = new HandKit().load((n) => base + n, { first: [...HOME] }), clock = () => performance.now() / 1000;
  await painted();                                                     // the words first
  const stage = new Stage($("#stage")), kit = await files;
  const most = Math.min(8, stage.r.capabilities.getMaxAnisotropy());
  kit.onlight = (t) => { t.anisotropy = most; stage.r.initTexture(t); };
  for (const t of [kit.map, kit.tone, kit.relief, kit.folds, kit.rough, ...Object.values(kit.wear).map((w) => w.light)]) kit.onlight(t);
  const row = new Row(stage, kit, $("#top"), { under: [$("#top h1"), $("#name")] });
  await stage.prepare(row);
  stage.resize(); row.word = HOME; row.place();
  row.spell(HOME, clock() + 0.05, { rise: true });
  stage.start(); root.dataset.ready = "yes";
  names(row, stage, clock);

  await kit.need("OPEN L V Y B ILY POINT".split(" "));
  const method = new Method(stage, kit, $("#method"), $("#method .hold"), document.querySelectorAll("#method .steps > li"));
  const groups = [{ pose: "OPEN", count: 90, wool: WOOL.yellow }, { pose: "FIST", count: 4, wool: WOOL.coral }, { pose: "REST", count: 6, wool: WOOL.milk, turn: 0.5 }];
  const crowd = new Crowd(stage, kit, $("#results"), $("#results .crowd"), groups, { wall: -0.27, deep: 0.128 });
  document.querySelectorAll("#results .key li").forEach((li, i) => {   // point at the key and its hands go up
    li.addEventListener("pointerenter", () => { crowd.called = groups[i]; }); li.addEventListener("pointerleave", () => { crowd.called = undefined; });
  });
  const reach = new Reach(stage, kit, $("#reach"), [...document.querySelectorAll("#reach .arms li")]);
  const wide = () => innerWidth > innerHeight, all = [WOOL.yellow, WOOL.teal, WOOL.milk, WOOL.pink, WOOL.navy];
  const cheer = new Crowd(stage, kit, $("#end"), $("#end .crowd"), [{ pose: "OPEN", count: wide() ? 23 : 11, wool: all }], { cols: () => (wide() ? 12 : 6), twist: 1, step: 1.02, deep: 0.085, shade: 0x7a0f0a, dark: 0.42, wall: -0.2 });
  stage.resize();
  window.landing = { stage, row, method, crowd, reach, cheer, kit };
  await pause(1700);                                                   // the hands are up
  done();
  for (const act of [method, crowd, reach, cheer]) { await stage.prepare(act); await pause(60); }
  for (const name of Object.keys(kit.shapes)) { await kit.need([name]); await pause(40); }      // the rest of the alphabet, before it is asked for
}
// The hands spell what is typed.
function names(row, stage, clock) {
  let wait;
  spell.addEventListener("input", () => {
    const word = spell.value.toUpperCase().replace(/[^A-Z]/g, "");
    row.kit.need([...(word || HOME)].slice(0, row.hands.length)).then(() => { if (spell.value.toUpperCase().replace(/[^A-Z]/g, "") === word) { row.spell(word || HOME, clock()); stage.dirty = 3; } });
    hint.textContent = spell.value.trim() && !word ? "The hands know the letters A to Z." : "";
    clearTimeout(wait); wait = setTimeout(() => { said.textContent = `The hands spell ${word || "signBRIDGE"}.`; }, 700);
  });
}
// Inside the app: the opening is over, the app may load its 3D instructor in the background now.
function done() { try { parent.document.documentElement.dataset.welcome = "open"; } catch { /* a page of its own */ } }
// Without 3D the page keeps its words and numbers, with plain shapes in place of the hands.
function flat(e) {
  console.warn("No 3D here:", e); root.classList.add("flat");
  const box = $("#results .crowd"), colours = [...document.querySelectorAll("#results .key li")].map((li) => li.style.getPropertyValue("--c"));
  box.replaceChildren(...Array.from({ length: 100 }, (_, i) => { const o = document.createElement("i"); o.style.setProperty("--c", colours[i < 90 ? 0 : i < 94 ? 1 : 2]); return o; }));
  $(".speller").hidden = true; root.dataset.ready = "flat"; done();
}
open().catch(flat);
