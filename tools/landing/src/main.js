import { HandKit } from "./hand.js";
import { Stage } from "./stage.js";
import { Row } from "./row.js";

const $ = (q) => document.querySelector(q), base = document.documentElement.dataset.assets ?? "", HOME = "SIGNBRIDGE";
const spell = $("#name"), said = $("#said");

async function open() {
  const stage = new Stage($("#stage"));
  const kit = await new HandKit().load((n) => base + n, { anisotropy: Math.min(8, stage.r.capabilities.getMaxAnisotropy()) });
  const row = new Row(stage, kit, $("#top"));
  row.resize(); row.word = HOME; row.place();
  const clock = () => performance.now() / 1000;
  row.spell(HOME, clock() + 0.15, { rise: true });
  let wait;
  spell.addEventListener("input", () => {
    const word = spell.value.toUpperCase().replace(/[^A-Z]/g, "");
    row.spell(word || HOME, clock()); stage.dirty = 3;
    clearTimeout(wait); wait = setTimeout(() => { said.textContent = `The hands spell ${word || "signBRIDGE"}.`; }, 700);
  });
  stage.start();
  window.landing = { stage, row, kit };
  document.documentElement.dataset.ready = "yes";
}
open().catch((e) => { console.error(e); document.documentElement.dataset.ready = "flat"; });
