import { HandKit } from "./hand.js";
import { Stage } from "./stage.js";
import { Row, WOOL } from "./row.js";
import { Method } from "./method.js";
import { Crowd } from "./crowd.js";
import { Reach } from "./reach.js";

const $ = (q) => document.querySelector(q), base = document.documentElement.dataset.assets ?? "", HOME = "SIGNBRIDGE";
const spell = $("#name"), said = $("#said"), hint = $("#hint"), root = document.documentElement;

async function open() {
  const stage = new Stage($("#stage"));
  const kit = await new HandKit().load((n) => base + n, { anisotropy: Math.min(8, stage.r.capabilities.getMaxAnisotropy()) });
  const row = new Row(stage, kit, $("#top"), { under: [$("#top h1"), $("#name")] });
  const method = new Method(stage, kit, $("#method"), $("#method .hold"), document.querySelectorAll("#method .steps > li"));
  const groups = [{ pose: "OPEN", count: 90, wool: WOOL.yellow }, { pose: "FIST", count: 4, wool: WOOL.coral }, { pose: "REST", count: 6, wool: WOOL.milk, turn: 0.5 }];
  const crowd = new Crowd(stage, kit, $("#results"), $("#results .crowd"), groups, { wall: -0.27, deep: 0.128 });
  document.querySelectorAll("#results .key li").forEach((li, i) => {   // point at the key and its hands go up
    li.addEventListener("pointerenter", () => { crowd.called = groups[i]; }); li.addEventListener("pointerleave", () => { crowd.called = undefined; });
  });
  const reach = new Reach(stage, kit, $("#reach"), [...document.querySelectorAll("#reach .arms li")]);
  const wide = () => innerWidth > 700, all = [WOOL.yellow, WOOL.teal, WOOL.milk, WOOL.pink, WOOL.navy];
  const cheer = new Crowd(stage, kit, $("#end"), $("#end .crowd"), [{ pose: "OPEN", count: wide() ? 23 : 11, wool: all }], { cols: () => (wide() ? 12 : 6), twist: 1, step: 1.02, deep: 0.085, shade: 0x7a0f0a, dark: 0.42, wall: -0.2 });
  stage.resize(); row.word = HOME; row.place();
  const clock = () => performance.now() / 1000;
  row.spell(HOME, clock() + 0.15, { rise: true });
  let wait;
  spell.addEventListener("input", () => {
    const word = spell.value.toUpperCase().replace(/[^A-Z]/g, "");
    row.spell(word || HOME, clock()); stage.dirty = 3;
    hint.textContent = spell.value.trim() && !word ? "The hands know the letters A to Z." : "";
    clearTimeout(wait); wait = setTimeout(() => { said.textContent = `The hands spell ${word || "signBRIDGE"}.`; }, 700);
  });
  stage.start();
  window.landing = { stage, row, method, crowd, reach, cheer, kit };
  root.dataset.ready = "yes";
}
// Without 3D the page keeps its words and numbers, with plain shapes in place of the hands.
function flat(e) {
  console.warn("No 3D here:", e); root.classList.add("flat");
  const box = $("#results .crowd"), colours = [...document.querySelectorAll("#results .key li")].map((li) => li.style.getPropertyValue("--c"));
  box.replaceChildren(...Array.from({ length: 100 }, (_, i) => { const o = document.createElement("i"); o.style.setProperty("--c", colours[i < 90 ? 0 : i < 94 ? 1 : 2]); return o; }));
  $(".speller").hidden = true; root.dataset.ready = "flat";
}
open().catch(flat);
