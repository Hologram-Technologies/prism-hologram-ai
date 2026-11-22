// Row 6 of milestone 2: the load time a held precision saves, on the
// published page, as a visitor gets it.
//
//   node row6.mjs <model repo> <out.json> [--runs 3] [--device cpu|webgpu] [--first q4f16] [--second q4]
//                 [--page <url>] [--channel chrome|chromium] [--headed]
//
// Two cases, each run --runs times, each run in a fresh browser profile:
//   cold:  the second precision loaded with nothing held;
//   after: the first precision loaded, then the second in a new page, so only
//          the tensors the first does not share are downloaded (GP-31).
// The time is pipeline() from the call to ready; beside it, the bytes the page
// itself counted (its "kept" and "store" checks), so a run on a slow or
// variable link shows as such instead of being smoothed. The summary gives the
// median and the range of each case, and the saving between the medians.
// A first visit installs the service worker; every load is on the return
// visit, as in row15.mjs.

import { writeFile, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";

const PUBLISHED = "https://hologram-technologies.github.io/prism-hologram-ai/app/";
const args = process.argv.slice(2);
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const [model, out] = args;
if (!model || !out) throw new Error("usage: node row6.mjs <model repo> <out.json>");
const pageUrl = option("--page", PUBLISHED);
const channel = option("--channel", "chrome");
const runs = Number(option("--runs", "3"));
const device = option("--device", "cpu");
const first = option("--first", "q4f16");
const second = option("--second", "q4");
const { chromium } = await import(process.env.PRISM_PLAYWRIGHT ?? "playwright");
const flags = channel === "chromium" ? ["--enable-unsafe-swiftshader", "--enable-unsafe-webgpu"] : ["--enable-unsafe-webgpu"];

// The page's own counts, from the detail lines pipeline.mjs writes.
const counts = (items) => {
  const store = items.find((c) => c.step === "store")?.detail ?? "";
  const kept = items.find((c) => c.step === "kept")?.detail ?? "";
  const n = (re, s) => Number(re.exec(s)?.[1] ?? NaN);
  const tensorBytes = n(/downloaded \((\d+) bytes\)/, store);
  const restBytes = n(/(\d+) bytes of the rest downloaded/, store);
  return {
    tensorsRead: n(/^(\d+) tensors read here/, store),
    tensorsReadBytes: n(/read here \((\d+) bytes\)/, store),
    tensorsDownloaded: n(/(\d+) downloaded \(/, store),
    tensorBytes,
    restBytes,
    reads: n(/in (\d+) reads/, store),
    downloadedBytes: tensorBytes + restBytes,
    store,
    kept,
  };
};

// One load in a new page of the return visit.
const load = async (context, dtype, label) => {
  const page = await context.newPage();
  page.on("console", (m) => { if (!m.text().includes("powerPreference")) console.error(`[${label}] ${m.text()}`); });
  await page.goto(pageUrl, { waitUntil: "load" });
  if (!(await page.evaluate(() => globalThis.crossOriginIsolated))) throw new Error(`row6: ${pageUrl} is not cross-origin isolated on the return visit`);
  const r = await page.evaluate(async ({ model, device, dtype }) => {
    const { pipeline } = await import(new URL("engine/pipeline.mjs", location.href).href);
    const { checklist } = await import(new URL("engine/loader.mjs", location.href).href);
    const checks = checklist();
    const t0 = performance.now();
    try {
      const run = await pipeline("text-generation", model, { device, dtype, checks });
      const seconds = (performance.now() - t0) / 1000;
      const out = { seconds, device: run.device, dtype: run.dtype, label: run.identity?.label ?? null, items: checks.items };
      await run.engine?.dispose?.();
      return out;
    } catch (e) {
      return { error: String(e?.message ?? e), seconds: (performance.now() - t0) / 1000, items: checks.items };
    }
  }, { model, device, dtype });
  await page.close();
  const c = counts(r.items);
  const result = { dtype, seconds: r.seconds, device: r.device ?? null, label: r.label ?? null, error: r.error ?? null, ...c, mbPerSecond: c.downloadedBytes / 1048576 / r.seconds };
  console.error(`[${label}] ${dtype}: ${r.error ? `failed: ${r.error}` : `ready in ${r.seconds.toFixed(1)} s, ${c.downloadedBytes} bytes downloaded, ${c.tensorsRead} tensors read here`}`);
  return result;
};

// One run: a fresh profile, the worker installed, then the case's loads.
const fresh = async (loads, label) => {
  const profile = await mkdtemp(join(tmpdir(), "row6-"));
  const context = await chromium.launchPersistentContext(profile, { channel: channel === "chrome" ? "chrome" : undefined, headless: !args.includes("--headed"), args: flags });
  try {
    const p = await context.newPage();
    await p.goto(pageUrl, { waitUntil: "load" });
    await p.evaluate(() => navigator.serviceWorker?.ready.then(() => true));
    await p.close();
    const results = [];
    for (const dtype of loads) results.push(await load(context, dtype, label));
    return results;
  } finally {
    await context.close();
    await rm(profile, { recursive: true, force: true });
  }
};

const record = { protocol: "m2-row6/1", model, page: pageUrl, date: new Date().toISOString(), device, first, second, runs, cold: [], after: [] };
for (let i = 0; i < runs; i++) {
  const [cold] = await fresh([second], `cold ${i + 1}`);
  record.cold.push(cold);
  const [held, then] = await fresh([first, second], `after ${i + 1}`);
  record.after.push({ first: held, second: then });
}

const stats = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return { median: s[Math.floor(s.length / 2)], min: s[0], max: s[s.length - 1] };
};
const ok = (r) => !r.error;
const coldRuns = record.cold.filter(ok);
const afterRuns = record.after.map((a) => a.second).filter(ok);
const coldS = coldRuns.length ? stats(coldRuns.map((r) => r.seconds)) : null;
const afterS = afterRuns.length ? stats(afterRuns.map((r) => r.seconds)) : null;
record.summary = {
  errors: [...record.cold, ...record.after.flatMap((a) => [a.first, a.second])].filter((r) => r.error).map((r) => r.error),
  coldSeconds: coldS,
  afterSeconds: afterS,
  coldBytes: coldRuns.length ? stats(coldRuns.map((r) => r.downloadedBytes)) : null,
  afterBytes: afterRuns.length ? stats(afterRuns.map((r) => r.downloadedBytes)) : null,
  coldMBps: coldRuns.length ? stats(coldRuns.map((r) => r.mbPerSecond)) : null,
  afterMBps: afterRuns.length ? stats(afterRuns.map((r) => r.mbPerSecond)) : null,
  savedSecondsMedian: coldS && afterS ? coldS.median - afterS.median : null,
};
console.log(JSON.stringify(record.summary));
await writeFile(out, JSON.stringify(record, null, 1) + "\n");
process.exit(record.summary.errors.length ? 1 : 0);
