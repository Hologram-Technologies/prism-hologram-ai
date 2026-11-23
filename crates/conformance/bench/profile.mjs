// Row 16's bounding steps: where a warm decode turn's time goes on the
// published page's integer engine, measured, so a missed target names the
// step that bounds it. Nothing here ships; the page is not changed.
//
//   node profile.mjs <model repo> <device webgpu|cpu> <out.json> [--page <url>] [--tokens 32] [--headed]
//
// How: every module worker the page starts (the engine's worker, its GPU
// worker, its helpers) is started instead from a prelude that counts, in that
// thread, the time blocked in Atomics.wait (the decode worker waits there on
// the GPU worker or the helpers; the GPU worker and helpers wait there for
// work), the time from GPUBuffer.mapAsync to its answer (a readback waiting on
// the GPU), and the GPU submissions; then it imports the worker's own module
// unchanged. A thread's own time is its wall time less those waits. The run is
// one warm-up turn, then the counters are zeroed and one timed turn of
// --tokens tokens is read. GPU time itself is read only from timestamp
// queries, which need the device to ask for them; this script does not change
// the device the page asks for, so it records whether the adapter offers the
// feature and infers no GPU time.

import { writeFile, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";

const PUBLISHED = "https://hologram-technologies.github.io/prism-hologram-ai/app/";
const args = process.argv.slice(2);
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const [model, device, out] = args;
const pageUrl = option("--page", PUBLISHED);
const tokens = Number(option("--tokens", "32"));
if (!model || !["webgpu", "cpu"].includes(device) || !out) throw new Error("usage: node profile.mjs <model repo> <webgpu|cpu> <out.json>");
const { chromium } = await import(process.env.PRISM_PLAYWRIGHT ?? "playwright");

// The prelude each worker runs first. It is text, so a nested worker gets it too.
const PRELUDE = String.raw`
const SRC = __SRC__;
const stats = { name: self.name || "worker", waitMs: 0, waits: 0, mapMs: 0, maps: 0, submits: 0, since: performance.now() };
const wait = Atomics.wait;
Atomics.wait = function (...a) { const t = performance.now(); try { return wait.apply(Atomics, a); } finally { stats.waitMs += performance.now() - t; stats.waits++; } };
if (self.GPUBuffer) {
  const map = GPUBuffer.prototype.mapAsync;
  GPUBuffer.prototype.mapAsync = function (...a) { const t = performance.now(); return map.apply(this, a).finally(() => { stats.mapMs += performance.now() - t; stats.maps++; }); };
  const submit = GPUQueue.prototype.submit;
  GPUQueue.prototype.submit = function (...a) { stats.submits++; return submit.apply(this, a); };
}
const channel = new BroadcastChannel("bench-profile");
channel.onmessage = ({ data }) => {
  if (data === "reset") { Object.assign(stats, { waitMs: 0, waits: 0, mapMs: 0, maps: 0, submits: 0, since: performance.now() }); }
  if (data === "dump") channel.postMessage({ ...stats, wallMs: performance.now() - stats.since });
};
const Real = self.Worker;
if (Real) self.Worker = class extends Real { constructor(url, options = {}) { const body = SRC.replace("__SRC__", () => JSON.stringify(SRC)) + "\nawait import(" + JSON.stringify(new URL(url, self.location.href).href) + ");"; super(URL.createObjectURL(new Blob([body], { type: "text/javascript" })), { ...options, type: "module" }); } };
`;

const profile = await mkdtemp(join(tmpdir(), "profile-"));
const context = await chromium.launchPersistentContext(profile, { channel: "chrome", headless: !args.includes("--headed"), args: ["--enable-unsafe-webgpu"] });
let code = 0;
try {
  const first = await context.newPage();
  await first.goto(pageUrl, { waitUntil: "load" });
  await first.evaluate(() => navigator.serviceWorker?.ready.then(() => true));
  await first.close();
  const page = await context.newPage();
  page.on("console", (m) => { if (!m.text().includes("powerPreference")) console.error(`[page] ${m.text()}`); });
  // The page's own Worker, started from the prelude; the prelude carries its own text for nested workers.
  await page.addInitScript((text) => {
    const source = text.replace("__SRC__", () => JSON.stringify(text));
    const Real = window.Worker;
    window.Worker = class extends Real {
      constructor(url, options = {}) {
        const body = source + "\nawait import(" + JSON.stringify(new URL(url, location.href).href) + ");";
        super(URL.createObjectURL(new Blob([body], { type: "text/javascript" })), { ...options, type: "module" });
      }
    };
  }, PRELUDE);
  await page.goto(pageUrl, { waitUntil: "load" });
  const result = await page.evaluate(async ({ model, device, tokens }) => {
    const env = { crossOriginIsolated: globalThis.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency };
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null) : null;
    env.adapter = adapter?.info ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture } : null;
    env.timestampQuery = adapter ? adapter.features.has("timestamp-query") : null;
    const channel = new BroadcastChannel("bench-profile");
    const dump = async () => {
      const got = [];
      const on = ({ data }) => { if (data && typeof data === "object") got.push(data); };
      channel.addEventListener("message", on);
      channel.postMessage("dump");
      await new Promise((r) => setTimeout(r, 500));
      channel.removeEventListener("message", on);
      return got;
    };
    try {
      const { pipeline } = await import(new URL("engine/pipeline.mjs", location.href).href);
      const t0 = performance.now();
      const run = await pipeline("text-generation", model, { device, dtype: "q4f16" });
      const loadSeconds = (performance.now() - t0) / 1000;
      const text = "Write a short paragraph about why the sky is blue.";
      await run(text, { max_new_tokens: 8 });
      channel.postMessage("reset");
      await new Promise((r) => setTimeout(r, 200));
      const s = performance.now();
      const turn = await run(text, { max_new_tokens: tokens });
      const wallMs = performance.now() - s;
      const threads = await dump();
      await run.engine?.dispose?.();
      return { env, device: run.device, loadSeconds, wallMs, generated: turn.tokens.length, timeToFirstToken: turn.timeToFirstToken, tokensPerSecond: turn.tokensPerSecond, promptTokens: turn.promptTokens, threads };
    } catch (e) {
      return { env, error: String(e?.message ?? e) };
    }
  }, { model, device, tokens });
  const record = { protocol: "m2-profile/1", model, device, page: pageUrl, date: new Date().toISOString(), tokens, ...result };
  if (result.threads) {
    record.split = result.threads.map((t) => ({ thread: t.name, wallMs: Math.round(t.wallMs), waitMs: Math.round(t.waitMs), waits: t.waits, gpuReadbackMs: Math.round(t.mapMs), readbacks: t.maps, submits: t.submits, ownMs: Math.round(t.wallMs - t.waitMs - t.mapMs) }));
  }
  console.log(JSON.stringify({ model, device, error: record.error ?? null, wallMs: Math.round(record.wallMs ?? 0), generated: record.generated, ttft: record.timeToFirstToken, tps: record.tokensPerSecond, timestampQuery: record.env?.timestampQuery, split: record.split }));
  if (record.error) code = 1;
  await writeFile(out, JSON.stringify(record, null, 1) + "\n");
} finally {
  await context.close();
  await rm(profile, { recursive: true, force: true });
}
process.exit(code);
