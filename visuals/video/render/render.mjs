// Frame grabber: serves this folder, opens index.html in headless Chromium, steps t frame
// by frame (t = frame / fps) and pipes JPEGs into ffmpeg. Renders shot by shot (one clip
// per beat) so a stopped render resumes from the last finished clip.
//
//   node render.mjs still 25.0 out/still.png [w h]      one frame, to check the look
//   node render.mjs clips draft                         draft clips (640x360, 15 fps)
//   node render.mjs clips final                         final clips (1920x1080, 30 fps)
//   node render.mjs join draft <audio.wav> <out.mp4>     join clips + voiceover
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn, spawnSync } from "node:child_process";
import { chromium } from "playwright-core";

const ROOT = path.dirname(new URL(import.meta.url).pathname);
const CHROME = path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1248/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const PASS = { draft: { w: 640, h: 360, fps: 15 }, final: { w: 1920, h: 1080, fps: 30 } };
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json" };

function serve() {
  const srv = http.createServer((req, res) => {
    const p = path.join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname));
    if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(p)] || "application/octet-stream" });
    fs.createReadStream(p).pipe(res);
  });
  return new Promise((ok) => srv.listen(0, "127.0.0.1", () => ok(srv)));
}

async function openPage(w, h, label) {
  const srv = await serve();
  const browser = await chromium.launch({ executablePath: CHROME, args: ["--use-angle=metal", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"] });
  const page = await browser.newPage({ viewport: { width: w, height: h } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) errors.push(m.text()); });
  page.on("response", (r) => { if (r.status() >= 400 && !r.url().endsWith("/favicon.ico")) errors.push(`${r.status()} ${r.url()}`); });
  const url = `http://127.0.0.1:${srv.address().port}/index.html?w=${w}&h=${h}&label=${encodeURIComponent(label)}`;
  await page.goto(url);
  await page.waitForFunction(() => window.ready === true || false, null, { timeout: 30000 }).catch(() => {});
  if (errors.length) throw new Error("page errors:\n" + errors.join("\n"));
  return { page, close: async () => { await browser.close(); srv.close(); } };
}

const [cmd, a1, a2, a3] = process.argv.slice(2);
const timeline = JSON.parse(fs.readFileSync(path.join(ROOT, "timeline.json"), "utf8"));
const DRAFT_LABEL = "DRAFT · scratch voice · will be re-timed to your recording";

if (cmd === "still") {
  const w = +(process.argv[5] || 1280), h = +(process.argv[6] || 720);
  const { page, close } = await openPage(w, h, DRAFT_LABEL);
  for (const t of String(a1).split(",")) {
    await page.evaluate((tt) => window.renderAt(tt), +t);
    const out = a2.replace(".png", `_${t}.png`);
    await page.locator("#stage").screenshot({ path: out });
    console.log("wrote", out);
  }
  await close();
} else if (cmd === "clips") {
  const pass = PASS[a1];
  const dir = path.join(ROOT, "out", a1);
  fs.mkdirSync(dir, { recursive: true });
  // shot boundaries = beat starts; the first clip starts at 0, the last ends at the total
  const cuts = [0, ...timeline.beats.slice(1).map((b) => b.start), timeline.total];
  const { page, close } = await openPage(pass.w, pass.h, a1 === "draft" ? DRAFT_LABEL : "");
  const t0 = Date.now();
  for (let k = 0; k < cuts.length - 1; k++) {
    const out = path.join(dir, `shot${String(k + 1).padStart(2, "0")}.mp4`);
    if (fs.existsSync(out)) { console.log("skip (done)", path.basename(out)); continue; }
    const f0 = Math.round(cuts[k] * pass.fps), f1 = Math.round(cuts[k + 1] * pass.fps);
    const tmp = out + ".part.mp4";
    const ff = spawn("ffmpeg", ["-y", "-v", "error", "-f", "image2pipe", "-framerate", String(pass.fps), "-i", "-",
      "-c:v", "libx264", "-preset", "veryfast", "-crf", a1 === "draft" ? "23" : "18", "-pix_fmt", "yuv420p", tmp], { stdio: ["pipe", "inherit", "inherit"] });
    for (let f = f0; f < f1; f++) {
      await page.evaluate((tt) => window.renderAt(tt), f / pass.fps);
      const jpg = await page.locator("#stage").screenshot({ type: "jpeg", quality: 90 });
      if (!ff.stdin.write(jpg)) await new Promise((r) => ff.stdin.once("drain", r));
    }
    ff.stdin.end();
    await new Promise((r) => ff.on("close", r));
    fs.renameSync(tmp, out);
    console.log(`shot ${k + 1}: frames ${f0}–${f1}  (${((Date.now() - t0) / 1000).toFixed(0)} s so far)`);
  }
  await close();
} else if (cmd === "join") {
  const dir = path.join(ROOT, "out", a1);
  const list = fs.readdirSync(dir).filter((f) => /^shot\d+\.mp4$/.test(f)).sort();
  fs.writeFileSync(path.join(dir, "list.txt"), list.map((f) => `file '${f}'`).join("\n"));
  const r = spawnSync("ffmpeg", ["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", path.join(dir, "list.txt"), "-i", a2,
    "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a3], { stdio: "inherit" });
  process.exit(r.status);
}
