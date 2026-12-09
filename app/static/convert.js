// Conversion page: uploads the plan, follows the engine's progress, then opens the viewer.
import { get, put, clear } from "./handoff.js";
import { MODELS, planSvg, axoSvg } from "./buildings.js";
import * as Jobs from "./jobs.js";

const q = new URLSearchParams(location.search);
const API = (q.get("api") || window.PLANFORGE_API || "").replace(/\/$/, "");
const $ = (s) => document.querySelector(s);
const scene = $("#scene");

// ---- the slideshow: real buildings, photographs from Wikimedia Commons (loaded by the visitor's browser) ----
const commons = (f) => "https://commons.wikimedia.org/wiki/Special:FilePath/" + encodeURIComponent(f) + "?width=2200";

// Read the engine's /api/events stream (fetch, not EventSource, so the plan key stays in a header).
// Resolves "ended" when the stream closes, "gone" if the job is unknown; rejects if the stream cannot be used.
async function watchEvents(job, signal, onStatus) {
  const r = await fetch(`${API}/api/events/${job}`, { signal, headers: Jobs.auth(job, { Accept: "text/event-stream" }) });
  if (r.status === 404) return "gone";
  if (!r.ok || !r.body || !(r.headers.get("content-type") || "").includes("text/event-stream")) throw new Error("no stream");
  const rd = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await rd.read();
    if (done) return "ended";
    buf += value.replace(/\r\n/g, "\n");
    let k;
    while ((k = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, k); buf = buf.slice(k + 2);
      const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trimStart()).join("\n");
      if (data) onStatus(JSON.parse(data));
    }
  }
}
const BUILDINGS = [
  { f: "Fallingwater, also known as the Edgar J. Kaufmann, Sr., residence, Pennsylvania, by Carol M. Highsmith.jpg",
    name: "Fallingwater", model: "fallingwater", meta: "Frank Lloyd Wright, Pennsylvania, 1939", credit: "Photo: Carol M. Highsmith, Library of Congress, public domain" },
  { f: "Lotus Temple-Panoroma-Visit During WCI 2016- IMG 6471.jpg",
    name: "Lotus Temple", model: "lotus", meta: "Fariborz Sahba, New Delhi, 1986", credit: "Photo: Bijay Chaurasia, Wikimedia Commons, CC BY-SA" },
  { f: "Farnsworth House 2006.jpg",
    name: "Farnsworth House", model: "farnsworth", meta: "Ludwig Mies van der Rohe, Plano, Illinois, 1951", credit: "Photo: Carol M. Highsmith, Library of Congress, public domain" },
  { f: "Taj Mahal (Edited).jpeg",
    name: "Taj Mahal", model: "taj", meta: "Ustad Ahmad Lahauri (attributed), Agra, 1653", credit: "Photo: Yann, Wikimedia Commons, CC BY-SA" },
  { f: "Gamble House 2016-1.jpg",
    name: "Gamble House", model: "gamble", meta: "Greene and Greene, Pasadena, 1908", credit: "Photo: Jim Heaphy, Wikimedia Commons, CC BY-SA 3.0" },
];
const ready = [];           // slides whose photograph has loaded, in display order
let at = -1, timer = null;
const KB = [[-1.4, -.8], [1.2, -1], [-1, 1], [1.4, .6], [0, -1.2]];

function addSlide(b, i) {
  const im = new Image(); im.alt = ""; im.decoding = "async"; im.referrerPolicy = "no-referrer";
  im.onload = () => {
    const el = document.createElement("div"); el.className = "ph";
    el.style.setProperty("--kx", KB[i % KB.length][0] + "%"); el.style.setProperty("--ky", KB[i % KB.length][1] + "%");
    el.append(im); $("#photos").append(el);
    ready.push({ el, b });
    if (ready.length === 1) { show(0); timer = setInterval(() => show(at + 1), 7000); }
  };
  im.onerror = () => {};     // a photograph that cannot load is simply skipped
  im.src = commons(b.f);
}
function show(n) {
  if (!ready.length) return;
  const prev = ready[at];
  at = n % ready.length;
  const s = ready[at];
  if (prev && prev !== s) prev.el.classList.remove("on");
  // restart the slow zoom on the incoming photo
  const img = s.el.firstChild; if (img) { img.style.animation = "none"; void img.offsetWidth; img.style.animation = ""; }
  s.el.classList.add("on");
  const plate = $("#plate"); plate.classList.remove("swap"); void plate.offsetWidth;
  $("#meta").textContent = s.b.meta; $("#name").textContent = s.b.name; $("#credit").textContent = s.b.credit;
  plate.classList.add("swap");
  const e = MODELS[s.b.model](), sh = $("#sheetIn");
  sh.classList.remove("swap", "on-sheet"); void sh.offsetWidth;
  $("#dPlan").innerHTML = planSvg(e); $("#dAxo").innerHTML = axoSvg(e);
  sh.classList.add("swap", "on-sheet");
}
BUILDINGS.forEach(addSlide);
// no photograph could load (offline, blocked network): still show each building's name and drawings
setTimeout(() => {
  if (ready.length) return;
  scene.classList.add("nophoto");
  BUILDINGS.forEach((b) => { const el = document.createElement("div"); el.className = "ph"; el.append(document.createElement("i")); ready.push({ el, b: { ...b, credit: "" } }); });
  show(0); timer = setInterval(() => show(at + 1), 7000);
}, 4000);

// ---- progress ----
const STEPS = [...document.querySelectorAll("#steps li")];
let shown = 0, target = 0, raf = 0;
function paint() {
  shown += (target - shown) * 0.08;
  if (Math.abs(target - shown) < 0.0015) shown = target;
  $("#pct").textContent = Math.round(shown * 100);
  if (shown !== target) raf = requestAnimationFrame(paint); else raf = 0;
}
function progress(p, msg) {
  target = Math.max(target, Math.min(1, p || 0));          // never moves backwards
  $("#fill").style.width = Math.round(target * 100) + "%";
  if (msg) $("#msg").textContent = msg;
  const now = Math.min(STEPS.length - 1, Math.floor(target * STEPS.length));
  STEPS.forEach((li, k) => { li.classList.toggle("done", k < now || target >= 1); li.classList.toggle("now", k === now && target < 1); });
  if (!raf) raf = requestAnimationFrame(paint);
}

function back(params) {
  const p = new URLSearchParams(location.search);
  Object.entries(params).forEach(([k, v]) => (v === "" ? p.delete(k) : p.set(k, v)));
  location.replace("app.html?" + p.toString());
}
function fail(msg) {
  scene.classList.add("failed"); $("#fail").classList.remove("hidden"); $("#failMsg").textContent = "Could not convert: " + msg;
  const r = $("#retry"); r.onclick = (e) => { e.preventDefault(); back({ error: "1" }); };
  document.title = "PlanForge — conversion stopped";
}

// ---- run ----
const abort = new AbortController();
let leaving = false, job0 = () => null;
const watchJob = q.get("job");                  // opened from the Plans sidebar: watch a plan already in the queue
$("#cancel").onclick = async () => {
  abort.abort();
  if (watchJob) { leaving = true; return back({ job: "" }); }   // only stop watching; the plan keeps converting
  try { const r = await get(); if (r) await put({ file: r.file, opt: r.opt }); } catch (e) {}
  back({ error: "cancelled" });
};

(async () => {
  let rec;
  if (watchJob) {
    const j = Jobs.find(watchJob);
    rec = { job: watchJob, file: { name: j ? j.name : "Your plan" }, opt: j && j.opt, watching: true };
    $("#cancel").textContent = "Back to the workspace";
  } else { try { rec = await get(); } catch (e) { rec = null; } }
  if (!rec || !rec.file) return back({});                    // opened directly: nothing to convert
  $("#file").textContent = rec.file.name;
  try {
    let job = rec.job; job0 = () => job;
    if (!job) {
      progress(0.02, "Uploading");
      const fd = new FormData(); fd.append("file", rec.file); fd.append("options", JSON.stringify(rec.opt || {}));
      const r = await fetch(API + "/api/convert", { method: "POST", body: fd, signal: abort.signal });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      const got = await r.json(); job = got.job;
      Jobs.upsert(job, { name: rec.file.name, state: "queued", opt: rec.opt, key: got.key });   // key stays in this browser
      await put({ ...rec, job });                            // a reload resumes this job instead of starting another
    } else {                                       // watching a plan already in the queue: show where it is now
      const known = Jobs.find(job);
      progress(known && known.progress ? known.progress : 0.05, (known && known.msg) || "Reconnecting");
    }
    $("#later").classList.remove("hidden");
    $("#later").onclick = async () => {               // leave: the plan keeps converting; any PlanForge tab tells you when it's done
      await Jobs.askToNotify();
      if (!rec.watching) await clear().catch(() => {});
      leaving = true; abort.abort();
      location.replace("app.html" + (q.get("api") ? "?api=" + encodeURIComponent(q.get("api")) : "") + (q.get("api") ? "&" : "?") + "waiting=" + job);
    };
    let st, misses = 0, first = true, sseFails = 0;
    const show = (x) => { st = x; progress(st.progress, st.msg); Jobs.upsert(job, { state: st.state, progress: st.progress, msg: st.msg }); };
    // 1) server-sent events: the engine pushes every status change (Redis channel behind it). Reconnects when the
    //    stream ends early; after 3 failed streams in a row, falls back to 2) polling.
    while (sseFails < 3) {
      const t0 = Date.now();
      let r = await watchEvents(job, abort.signal, show).catch((e) => (abort.signal.aborted ? "aborted" : "failed"));
      if (r === "ended" && Date.now() - t0 < 5000 && !(st && (st.state === "done" || st.state === "error"))) r = "failed";   // closed at once: a proxy that does not stream
      if (r === "aborted") return;
      if (r === "gone") throw new Error("the engine restarted and lost this job. Please convert again.");
      if (st && (st.state === "done" || st.state === "error")) break;
      sseFails = r === "failed" ? sseFails + 1 : 0;
      if (r === "failed") await new Promise((res) => setTimeout(res, 2000));
    }
    for (;;) {
      if (st && (st.state === "done" || st.state === "error")) break;
      let r2;
      try { r2 = await fetch(`${API}/api/status/${job}?wait=${first ? 0 : 25}`, { signal: abort.signal, headers: Jobs.auth(job) }); } catch (e) { if (abort.signal.aborted) return; r2 = null; }
      if (!r2 || r2.status >= 500) {
        if (++misses > 12) throw new Error("lost contact with the engine (it may have restarted or run out of memory)");
        progress(st ? st.progress : 0.05, "Waiting for the engine");
        await new Promise((res) => setTimeout(res, 5000)); continue;
      }
      if (r2.status === 404) throw new Error("the engine restarted and lost this job. Please convert again.");
      misses = 0; first = false; st = await r2.json();
      progress(st.progress, st.msg);
      Jobs.upsert(job, { state: st.state, progress: st.progress, msg: st.msg });
      if (st.state === "done" || st.state === "error") break;
    }
    if (st.state === "error") throw new Error(st.msg);
    progress(1, "Opening your model");
    if (!rec.watching) await clear().catch(() => {});
    await new Promise((res) => setTimeout(res, 1400));
    back({ job, ...(rec.opt && rec.opt.furniture === "manual" ? { edit: "1" } : {}) });
  } catch (err) {
    if (abort.signal.aborted || leaving) return;
    if (!rec.watching) await put({ file: rec.file, opt: rec.opt }).catch(() => {});
    if (job0()) Jobs.upsert(job0(), { state: "error", msg: err.message || String(err) });   // keep the plan so the workspace can restore it
    fail(err.message || String(err));
  }
})();
