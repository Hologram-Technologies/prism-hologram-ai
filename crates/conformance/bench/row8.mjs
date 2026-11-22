// Row 8 of milestone 2: a small model on the integer engine with WebGPU off,
// on this machine and on a named phone, the same tokens and logits on both.
//
//   node row8.mjs <out.json> [--model onnx-community/Qwen3-0.6B-ONNX] [--tokens 32] [--cdp http://127.0.0.1:9222] [--page <url>] [--headed]
//
// Why each step is taken as it is:
//   device cpu, so the integer CPU engine runs and WebGPU does not;
//   rows 2 and 3's three prompts, greedy, --tokens each, the turn's receipt
//   giving the prompt's ids and the tokens;
//   then the engine reset and the same ids stepped one at a time, the logits
//   read at every position that chose a token, each checked to pick that
//   token by its largest value, and every logit's binary32 bits, in order,
//   named by one BLAKE3 per prompt (the page's own vendored BLAKE3), so two
//   machines are equal when their ids and their digests are;
//   on a phone (--cdp, adb forward tcp:9222 localabstract:chrome_devtools_remote)
//   the page is opened in the phone's Chrome, its origin's storage cleared first.

import { writeFile, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { PROMPTS } from "./equality-run.mjs";

const PUBLISHED = "https://hologram-technologies.github.io/prism-hologram-ai/app/";
const args = process.argv.slice(2);
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
// --compare a.json b.json: equal when every prompt's ids, tokens and logit digest are.
if (args[0] === "--compare") {
  const { readFile } = await import("node:fs/promises");
  const [a, b] = await Promise.all(args.slice(1, 3).map(async (f) => JSON.parse(await readFile(f, "utf8"))));
  const rows = a.runs.map((r, i) => ({ prompt: r.prompt, tokensEqual: JSON.stringify(r.tokens) === JSON.stringify(b.runs?.[i]?.tokens), logitsEqual: r.logitsBlake3 === b.runs?.[i]?.logitsBlake3 }));
  const equal = a.identity === b.identity && rows.every((r) => r.tokensEqual && r.logitsEqual);
  console.log(JSON.stringify({ equal, modelLabelEqual: a.identity === b.identity, machines: [a.env?.userAgent, b.env?.userAgent], rows }));
  process.exit(equal ? 0 : 1);
}
const out = args[0];
const model = option("--model", "onnx-community/Qwen3-0.6B-ONNX");
const tokens = Number(option("--tokens", "32"));
const cdp = option("--cdp");
const pageUrl = option("--page", PUBLISHED);
if (!out || out.startsWith("--")) throw new Error("usage: node row8.mjs <out.json> [--cdp <endpoint>]");
const { chromium } = await import(process.env.PRISM_PLAYWRIGHT ?? "playwright");

let context, profile = null;
if (cdp) {
  context = (await chromium.connectOverCDP(cdp)).contexts()[0];
} else {
  profile = await mkdtemp(join(tmpdir(), "row8-"));
  context = await chromium.launchPersistentContext(profile, { channel: "chrome", headless: !args.includes("--headed") });
}
let code = 0;
try {
  const page = await context.newPage();
  page.on("console", (m) => { if (!m.text().includes("powerPreference")) console.error(`[page] ${m.text()}`); });
  if (cdp) {
    const session = await context.newCDPSession(page);
    await session.send("Storage.clearDataForOrigin", { origin: new URL(pageUrl).origin, storageTypes: "all" });
  }
  // The service worker installs on the first visit; the reload is the
  // cross-origin isolated return visit, where the helpers share memory.
  await page.goto(pageUrl, { waitUntil: "load" });
  await page.evaluate(() => navigator.serviceWorker?.ready.then(() => true));
  await page.reload({ waitUntil: "load" });
  const result = await page.evaluate(async ({ model, prompts, tokens }) => {
    const env = { userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency, crossOriginIsolated: globalThis.crossOriginIsolated };
    try {
      const { pipeline } = await import(new URL("engine/pipeline.mjs", location.href).href);
      const { blake3Hex } = await import(new URL("../vendor/prism-code/src/blake3.mjs", location.href).href);
      const run = await pipeline("text-generation", model, { device: "cpu", dtype: "q4f16" });
      const engine = run.engine;
      const runs = [];
      for (const p of prompts) {
        const turn = await run(p.messages, { max_new_tokens: tokens });
        const ids = turn.receipt.input.ids;
        const said = turn.tokens;
        await engine.reset();
        for (let i = 0; i < ids.length - 1; i++) await engine.step(ids[i]);
        const parts = [];
        let argmaxEqual = 0;
        let next = ids[ids.length - 1];
        for (let j = 0; j < said.length; j++) {
          const { logits } = await engine.step(next, { logits: true });
          let best = 0;
          for (let k = 1; k < logits.length; k++) if (logits[k] > logits[best]) best = k;
          if (best === said[j]) argmaxEqual++;
          parts.push(new Uint8Array(logits.buffer.slice(logits.byteOffset, logits.byteOffset + logits.byteLength)));
          next = said[j];
        }
        const all = new Uint8Array(parts.reduce((n, x) => n + x.length, 0));
        parts.reduce((at, x) => (all.set(x, at), at + x.length), 0);
        runs.push({ prompt: p.name, promptIds: ids.length, tokens: said, receiptOutput: turn.receipt.output.label, logitsBlake3: await blake3Hex(all), logitsPerStep: parts[0]?.length / 4, argmaxEqual });
      }
      await engine.dispose?.();
      return { env, device: run.device, identity: run.identity?.label ?? null, runs };
    } catch (e) {
      return { env, error: String(e?.message ?? e) };
    }
  }, { model, prompts: PROMPTS, tokens });
  const record = { protocol: "m2-row8/1", model, page: pageUrl, machine: cdp ? "phone over CDP" : "this machine's Chrome", date: new Date().toISOString(), tokens, ...result };
  console.log(JSON.stringify({ error: record.error ?? null, device: record.device, runs: record.runs?.map((r) => ({ prompt: r.prompt, tokens: r.tokens.length, argmaxEqual: r.argmaxEqual, logits: r.logitsBlake3?.slice(0, 16) })) }));
  if (record.error || record.runs.some((r) => r.argmaxEqual !== r.tokens.length)) code = 1;
  await writeFile(out, JSON.stringify(record, null, 1) + "\n");
} finally {
  if (!cdp) await context.close();
  if (profile) await rm(profile, { recursive: true, force: true });
}
process.exit(code);
