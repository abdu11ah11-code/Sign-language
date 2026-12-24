export const CSS = /* css */`
.si{--paper:#F7F5F0;--ink:#181611;--green:#1E5A45;--ochre:#A8731E;--line:#D9D3C4;--soft:#6E6857;
  font:14px/1.45 Inter,"Segoe UI",system-ui,sans-serif;color:var(--ink);background:var(--paper);
  display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr);height:100%;box-sizing:border-box}
.si *{box-sizing:border-box}
.si.wide.panel{grid-template-columns:minmax(0,1fr) 330px}
.si .main{display:flex;flex-direction:column;min-width:0;min-height:0}
.si .stage{position:relative;flex:1 1 0;min-height:260px;overflow:hidden;border:1px solid var(--ink);cursor:grab;touch-action:none;background:#efebe1}
.si .stage:active{cursor:grabbing}
.si .stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.si .stage .gl{opacity:0;transition:opacity .35s}.si .stage.ready .gl{opacity:1}
.si .stage.flip .gl{transform:scaleX(-1)}
.si .marks{pointer-events:none}
.si .wait{position:absolute;inset:0;display:grid;place-content:center;text-align:center;color:var(--soft);padding:24px}
.si .ready .wait{display:none}
.si .views{position:absolute;left:0;top:0;display:flex;max-width:100%;flex-wrap:wrap;background:var(--paper);border-right:1px solid var(--ink);border-bottom:1px solid var(--ink)}
.si button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;border-radius:0}
.si .views button{padding:7px 12px;font-weight:500;color:var(--soft);min-height:34px}
.si .views button[aria-pressed=true]{color:var(--ink);box-shadow:inset 0 -2px 0 var(--green)}
.si .views button:hover{color:var(--ink)}
.si button:focus-visible,.si .score:focus-visible,.si summary:focus-visible{outline:3px solid var(--ochre);outline-offset:1px}
.si .mirror-tag{position:absolute;right:0;top:0;background:var(--ochre);color:#fff;font-weight:600;padding:7px 12px;display:none}
.si .flipped .mirror-tag{display:block}
.si .word{position:absolute;left:14px;bottom:10px;font:500 26px/1.1 Fraunces,Georgia,serif;color:var(--ink);text-shadow:0 0 6px #f3efe6,0 0 12px #f3efe6;pointer-events:none}
.si .fingers{position:absolute;right:10px;bottom:10px;display:none;gap:4px 12px;flex-wrap:wrap;justify-content:flex-end;font-size:12px;font-weight:500;pointer-events:none;background:rgba(247,245,240,.88);padding:4px 8px;max-width:75%}
.si .fingers.on{display:flex}.si .fingers i{display:inline-block;width:14px;height:4px;margin-right:5px;vertical-align:middle}
.si .fingers span.off{opacity:.45}
.si .says{padding:7px 0 5px;color:var(--soft);font-size:13px;min-height:33px}
.si .score{position:relative;height:74px;cursor:ew-resize;touch-action:none;border-bottom:1px solid var(--ink)}
.si .score canvas{width:100%;height:100%;display:block}
.si .score .head{position:absolute;left:-1px;top:-5px;bottom:14px;width:2px;background:var(--ink);pointer-events:none}
.si .score .head::before{content:"";position:absolute;left:-4px;top:0;width:10px;height:10px;border-radius:50%;background:var(--ink)}
.si .bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;padding:9px 0 2px}
.si .set{display:flex;align-items:center}
.si .set button{min-width:36px;height:36px;padding:0 9px;display:inline-grid;place-content:center;font-weight:500;color:var(--soft)}
.si .set button:hover{color:var(--ink)}
.si .set button[aria-pressed=true]{color:var(--ink);box-shadow:inset 0 -2px 0 var(--green)}
.si .set svg{width:18px;height:18px;display:block;fill:currentColor}
.si .set .play{background:var(--ink);color:var(--paper);width:46px}
.si .set .play:hover{background:var(--green);color:var(--paper)}
.si .set .move{color:var(--ink)}
.si .side{border-left:1px solid var(--line);margin-left:18px;padding-left:18px;overflow:auto;min-height:0}
.si:not(.wide) .side{border-left:0;margin:10px 0 0;padding:10px 0 0;border-top:1px solid var(--line);overflow:visible}
.si:not(.wide){display:block;overflow:auto}
.si:not(.wide) .stage{flex:none;height:var(--stage,420px)}
.si:not(.panel) .side{display:none}
.si h2{font:500 30px/1.1 Fraunces,Georgia,serif;margin:0 0 2px;letter-spacing:-.01em}
.si .sub{color:var(--soft);margin:0 0 12px;font-size:13px}
.si .steps{margin:0;padding:0;list-style:none;border-top:1px solid var(--line)}
.si .steps li{border-bottom:1px solid var(--line)}
.si .steps button{display:block;width:100%;text-align:left;padding:10px 0 10px 12px;border-left:3px solid transparent}
.si .steps button:hover{background:#efebe1}
.si .steps button[aria-pressed=true]{border-left-color:var(--green);background:#efebe1}
.si .steps b{display:block;font-weight:600}
.si .steps span{color:var(--soft)}
.si .hand{display:flex;align-items:center;gap:4px;margin:12px 0 0;color:var(--soft)}
.si .hand button{padding:4px 8px;font-weight:500}
.si .hand button[aria-pressed=true]{color:var(--ink);box-shadow:inset 0 -2px 0 var(--green)}
.si details{margin:14px 0 0;font-size:13px}
.si summary{cursor:pointer;font-weight:600;padding:2px 0}
.si summary i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;border:2px solid var(--soft)}
.si .technically_validated summary i{border-color:var(--green);background:linear-gradient(90deg,var(--green) 50%,transparent 50%)}
.si .linguistically_verified summary i{border-color:var(--green);background:var(--green)}
.si .requires_correction summary i{border-color:#A33A1E;background:#A33A1E}
.si details p{margin:6px 0;color:var(--soft)}.si details ul{margin:6px 0;padding-left:18px;color:var(--soft)}
@media (max-width:520px){.si .mirror-tag{right:auto;left:0;top:34px}.si .views button{padding:7px 9px}.si .bar{gap:4px 8px}.si .set button{min-width:34px;padding:0 7px}}
@media (prefers-reduced-motion:reduce){.si *{transition:none!important}}
`;
