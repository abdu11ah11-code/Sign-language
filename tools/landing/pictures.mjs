// The page's still pictures, taken from the 3D itself with Chrome. Run from the project folder:
//
//   node tools/landing/pictures.mjs [instructor] [hands] [share]        (all three without a name)
//
//   instructor  static/landing/instructor.webp  the 3D instructor in the jumper, see portrait.js
//   hands       static/landing/hands.webp       the opening's hands with a clear background, for
//                                               computers that cannot draw 3D
//   share       docs/landing/share.jpg          the opening as the website's link preview
//
// "hands" and "share" are taken from docs/index.html, so build the page first (see README.md).
import fs from "fs";
import http from "http";
import { createRequire } from "module";
import path from "path";

const need = createRequire(path.resolve(".build/js/node_modules/-")), { chromium } = need("playwright-core"), esbuild = need("esbuild");
const STATIC = "src/sign_bridge/ui/static", DOCS = "docs", wanted = process.argv.slice(2), want = (n) => !wanted.length || wanted.includes(n);
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json", ".webp": "image/webp", ".glb": "model/gltf-binary" };

const portrait = want("instructor") && (await esbuild.build({ entryPoints: ["tools/landing/portrait.js"], bundle: true, format: "esm", target: "es2022", write: false, nodePaths: [".build/js/node_modules"], logLevel: "warning" })).outputFiles[0].contents;
const server = http.createServer((ask, give) => {
  const at = decodeURIComponent(ask.url.split("?")[0]), send = (type, body) => { give.writeHead(200, { "content-type": type }); give.end(body); };
  if (at === "/portrait.html") return send(TYPES[".html"], '<!doctype html><style>body{margin:0;overflow:hidden}</style><canvas></canvas><script type="module" src="portrait.js"></script>');
  if (at === "/portrait.js") return send(TYPES[".js"], portrait);
  const file = at.startsWith("/app/static/") ? path.join(STATIC, at.slice(12)) : path.join(DOCS, at === "/" ? "index.html" : at);
  fs.readFile(file, (err, body) => { if (err) { give.writeHead(404); give.end(); } else send(TYPES[path.extname(file)] ?? "application/octet-stream", body); });
});
await new Promise((go) => server.listen(0, "127.0.0.1", go));
const home = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] });
const open = async (url, width, height, deviceScaleFactor = 1) => {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor });
  await page.goto(url); await page.waitForFunction(() => document.documentElement.dataset.ready === "yes", null, { timeout: 60000 });
  return page;
};
const save = (file, body) => { fs.writeFileSync(file, body); console.log(file, Math.round(body.length / 1024), "KB"); };

if (want("instructor")) {
  const page = await open(`${home}portrait.html`, 1700, 900);
  const picture = await page.evaluate(async () => {                    // cut, made smaller in one good step, clear background kept
    const { stage } = window.portrait; stage.render();
    const cut = await createImageBitmap(stage.renderer.domElement, 780, 200, 1820, 1600, { resizeWidth: 1638, resizeHeight: 1440, resizeQuality: "high" });
    const c = new OffscreenCanvas(cut.width, cut.height); c.getContext("2d").drawImage(cut, 0, 0);
    let s = ""; for (const b of new Uint8Array(await (await c.convertToBlob({ type: "image/webp", quality: 0.88 })).arrayBuffer())) s += String.fromCharCode(b);
    return btoa(s);
  });
  save(`${STATIC}/landing/instructor.webp`, Buffer.from(picture, "base64"));
}
if (want("hands")) {
  const page = await open(home, 1536, 864, 1.25); await page.waitForTimeout(4000);
  await page.addStyleTag({ content: "html, body, .top { background: none !important } .top > *, .bar, .near, .edge { visibility: hidden !important }" });
  const png = await page.screenshot({ omitBackground: true, clip: { x: 0, y: 864 * 0.45, width: 1536, height: 864 * 0.55 } });
  const picture = await page.evaluate(async (b64) => {
    const i = await createImageBitmap(await (await fetch(`data:image/png;base64,${b64}`)).blob()), c = new OffscreenCanvas(i.width, i.height);
    c.getContext("2d").drawImage(i, 0, 0);
    let s = ""; for (const b of new Uint8Array(await (await c.convertToBlob({ type: "image/webp", quality: 0.8 })).arrayBuffer())) s += String.fromCharCode(b);
    return btoa(s);
  }, png.toString("base64"));
  save(`${STATIC}/landing/hands.webp`, Buffer.from(picture, "base64"));
}
if (want("share")) {
  const page = await open(home, 1200, 630);
  await page.addStyleTag({ content: ".bar nav, .side .go, .speller, .near, .top + .edge::before { display: none !important } .side .lead { font-size: 25px }" });
  await page.waitForTimeout(4000);
  save(`${DOCS}/landing/share.jpg`, await page.screenshot({ type: "jpeg", quality: 86 }));
}
await browser.close(); server.close();
