// Composes the shots, drives the camera rail and the 2D overlays, and exposes
// window.renderAt(t) for the frame grabber. Frame = f(t) only (deterministic).
import { THREE, makeWorld, makeLabels, makeWordTimer, revealColumn, ERA, clamp, smooth, ramp } from "./lib/common.js";
import { build as buildGpu } from "./shots/gpu.js";
import { build as buildHistory } from "./shots/history.js";
import { build as buildBench } from "./shots/bench.js";

const q = new URLSearchParams(location.search);
const W = +(q.get("w") || 640), H = +(q.get("h") || 360);
const stage = document.getElementById("stage");
stage.style.setProperty("--w", W + "px");
stage.style.setProperty("--h", H + "px");
stage.style.setProperty("--u", (H / 30) + "px");
document.getElementById("draft").textContent = q.get("label") || "";

const timeline = await (await fetch("./timeline.json")).json();
const { beats, wt, sentenceAt } = makeWordTimer(timeline);
const b = (n) => beats[n - 1];
const { renderer, scene, camera } = makeWorld(document.getElementById("c"), W, H);
const labels = makeLabels(document.getElementById("layer"), camera, W, H);
const beatFlashes = [];
const ctx = { THREE, scene, labels, wt, beats, ERA, revealColumn, ramp, smooth, clamp, onBeat: (t) => beatFlashes.push(t) };
const updates = [buildGpu(ctx), buildHistory(ctx), buildBench(ctx)];

// ---------------------------------------------------------------- 2D cards on their words
const u = H / 30;
labels.card(`<div class="big" style="font-size:${u * 2.6}px">1 beat per second</div><div class="big" style="font-size:${u * 1.4}px">→ about 54 years to count one second of this card</div>`,
  wt(7, "fifty-four"), b(7).end + 0.2, { left: "8%", right: "8%", top: "16%" });
labels.card(`<div class="job">1 · everyone moves together</div>`, wt(11, "together"), b(11).end + 0.5, { left: "8%", top: "18%" });
labels.card(`<div class="job">2 · nobody reads a half-finished answer</div>`, wt(11, "half-finished"), b(11).end + 0.5, { left: "8%", top: "34%" });
labels.card(`<div class="big" style="font-size:${u * 3.2}px">SYNCHRONIZATION</div>`, wt(11, "synchronization"), b(11).end + 0.5, { left: "0", right: "0", top: "68%" });
labels.card(`<div class="job" style="font-size:${u * 1.05}px"><table class="lanes">
    <tr><td>beat on time</td><td>→ grabs <b style="color:#7be3a8">8 ✓</b></td></tr>
    <tr><td>beat too early</td><td>→ grabs <b style="color:#ff8a7a">0 ✗</b></td></tr></table></div>`,
  wt(12, "fast"), b(12).end + 0.3, { left: "8%", top: "16%" });
labels.card(`<div class="big" style="font-size:${u * 2.4}px">The Beat Inside Every Chip</div>`, b(13).end + 0.2, timeline.total + 5, { left: "0", right: "0", top: "40%" });

// ---------------------------------------------------------------- camera rail
// [time, camera position, look-at]; moves ease in and out (speed ramp), holds drift slowly.
const G = ERA.gpu.x, BN = ERA.bench.x;
const K = [
  [0.0, [G + 4.2, 1.5, 5.6], [G, 0.4, 0]],
  [b(1).end, [G + 1.6, 2.0, 4.8], [G, 0.5, 0]],
  [b(2).start + 1.0, [52, 7.5, 17], [33, 0, 0]],
  [b(2).end, [48, 7.5, 17], [31, 0, 0]],
  [b(3).start + 1.1, [0.9, 1.7, 5.6], [0, 0.9, 0]],
  [b(3).end, [-0.6, 1.8, 5.2], [0, 0.9, 0]],
  [b(4).start + 1.1, [4.2, 1.9, 7.4], [4.2, 1.0, 0]],
  [b(4).end, [3.8, 1.9, 7.0], [4.2, 1.0, 0]],
  [b(5).start + 1.0, [24.5, 1.3, 3.8], [24, 0.5, 0]],
  [wt(5, "1971") - 0.2, [23.8, 1.3, 3.6], [24, 0.5, 0]],
  [wt(5, "1971") + 0.9, [36.5, 1.2, 3.4], [36, 0.25, 0]],
  [b(5).end, [35.6, 1.3, 3.2], [36, 0.25, 0]],
  [b(6).start + 1.0, [50.4, 1.6, 6.6], [50.4, 1.0, 0]],
  [b(6).end, [50.0, 1.7, 6.2], [50.4, 1.0, 0]],
  [b(7).start + 1.0, [G + 3.0, 1.7, 6.0], [G + 0.3, 0.5, 0.8]],
  [b(7).end, [G + 1.8, 1.8, 5.6], [G + 0.3, 0.5, 0.8]],
  [b(8).start + 1.0, [BN, 1.75, 7.2], [BN, 1.6, 0]],
  [b(10).end, [BN + 0.4, 1.75, 6.9], [BN, 1.6, 0]],
  [b(11).start + 1.1, [BN - 1.6, 3.0, 11.5], [BN - 2.6, 1.6, 0]],
  [b(11).end, [BN - 2.1, 3.0, 11.0], [BN - 2.6, 1.6, 0]],
  [b(12).start + 1.0, [G + 3.0, 1.5, 5.2], [G, 0.4, 0]],
  [b(12).end, [G + 1.6, 1.6, 4.8], [G, 0.4, 0]],
  [b(13).start + 0.8, [G - 2, 3.0, 9.5], [G - 6, 0.4, 0], "ride"],
  [b(13).end, [2, 2.2, 8.5], [0, 0.6, 0]],
  [timeline.total + 1, [1.5, 2.4, 9.5], [0, 0.6, 0]],
];
const lerp3 = (a, c, s) => a.map((v, i) => v + (c[i] - v) * s);
function cameraAt(t) {
  let i = 0;
  while (i < K.length - 2 && t > K[i + 1][0]) i++;
  const [t0, p0, l0] = K[i], [t1, p1, l1] = K[i + 1];
  // the ride back in beat 13 is one continuous dolly, not an eased move
  const linear = K[i][3] === "ride";
  const s = linear ? clamp((t - t0) / (t1 - t0)) : smooth((t - t0) / (t1 - t0));
  return [lerp3(p0, p1, s), lerp3(l0, l1, s)];
}

// ---------------------------------------------------------------- one frame
const dot = document.getElementById("dot"), cap = document.getElementById("cap");
window.renderAt = (t) => {
  const [p, l] = cameraAt(t);
  camera.position.set(...p);
  camera.lookAt(...l);
  camera.updateMatrixWorld();          // labels project with THIS frame's camera
  updates.forEach((f) => f(t));
  labels.update(t);
  // the clock light ticks (slowed way down so it can be seen) and flashes on the two grabs
  const flash = beatFlashes.some((f) => t >= f && t < f + 0.5);
  const tick = (t * 2) % 1 < 0.18;
  dot.style.background = flash ? "#ffffff" : tick ? "#9fbcff" : "#3c5ea8";
  dot.style.boxShadow = flash ? `0 0 ${u}px #fff` : tick ? `0 0 ${u * 0.6}px #9fbcff` : "none";
  cap.textContent = sentenceAt(t);
  renderer.render(scene, camera);
  return true;
};
window.ready = true;
