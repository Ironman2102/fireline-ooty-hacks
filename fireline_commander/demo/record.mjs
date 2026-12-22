// Records the demo from the live dashboard.  Start run_fireline.bat first, then:  node demo/record.mjs OUT_FOLDER
import {spawn, spawnSync} from "child_process"; import fs from "fs";
const out = process.argv[2], W = 1440, H = 900; fs.mkdirSync(out + "/f", {recursive: true});
const exe = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"].find(fs.existsSync);
const p = spawn(exe, ["--headless=new", "--remote-debugging-port=9334", "--user-data-dir=" + out + "/prof", `--window-size=${W},${H}`, "about:blank"]);
let t; for (let i = 0; i < 40 && !t; i++) { await new Promise(r => setTimeout(r, 250)); try { t = (await (await fetch("http://127.0.0.1:9334/json")).json()).find(x => x.type === "page") } catch {} }
const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r); let id = 0; const wait = {};
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) wait[d.id](d.result); else if (d.method === "Runtime.exceptionThrown") console.log("JS ERROR", d.params.exceptionDetails.exception?.description) };
const c = (method, params = {}) => new Promise(r => { wait[++id] = r; ws.send(JSON.stringify({id, method, params})) });
await c("Runtime.enable"); await c("Page.enable"); await c("Emulation.setDeviceMetricsOverride", {width: W, height: H, deviceScaleFactor: 1, mobile: false});
const run = async js => { const r = await c("Runtime.evaluate", {expression: `(async()=>{${js}})()`, awaitPromise: true, returnByValue: true}); if (r.exceptionDetails) console.log("FAILED", js.slice(0, 80), r.exceptionDetails.exception?.description) };
await c("Page.navigate", {url: "http://127.0.0.1:8245/"}); await new Promise(r => setTimeout(r, 3000));
await run(`const s=document.createElement("style");s.textContent="#cap{position:fixed;left:0;right:0;bottom:0;z-index:99;background:#0b0e0fee;color:#fff;font:600 22px/1.35 Segoe UI,sans-serif;padding:16px 40px;text-align:center}#cap:empty{display:none}";document.head.append(s);const d=document.createElement("div");d.id="cap";document.body.append(d)`);
const scenes = JSON.parse(fs.readFileSync(new URL("scenes.json", import.meta.url))), list = []; let n = 0;
for (const s of scenes) {
  if (s.before) await run(s.before);                       // slow work happens off camera
  await run(`document.getElementById("cap").textContent=${JSON.stringify(s.caption)};${s.js || ""}`);
  const t0 = Date.now(); let last = t0, step = 0;
  while (Date.now() - t0 < s.seconds * 1000) {
    if (s.every && step < s.times && Date.now() - t0 > (step + 1) * s.every * 1000) { await run(s.each); step++ }
    const r = await c("Page.captureScreenshot", {format: "jpeg", quality: 88}), f = `f/${String(n++).padStart(5, "0")}.jpg`; fs.writeFileSync(`${out}/${f}`, Buffer.from(r.data, "base64"));
    await new Promise(r => setTimeout(r, 60)); const now = Date.now(); list.push(`file '${f}'\nduration ${((now - last) / 1000).toFixed(3)}`); last = now;
  }
}
list.push(`file 'f/${String(n - 1).padStart(5, "0")}.jpg'`); fs.writeFileSync(out + "/list.txt", list.join("\n")); ws.close(); p.kill();
const r = spawnSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-i", "list.txt", "-vf", "fps=20,format=yuv420p", "-c:v", "libx264", "-crf", "21", "-movflags", "+faststart", "demo_draft.mp4"], {cwd: out, encoding: "utf8"});
console.log(r.stderr || "", n, "frames,", scenes.reduce((a, s) => a + s.seconds, 0), "seconds"); process.exit(r.status);
