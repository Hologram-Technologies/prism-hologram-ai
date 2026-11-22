// The forward pass's fixtures (EN-49 to EN-51): a generated model written as
// onnx-community's export of its family writes one, with the float
// reference's greedy tokens and logits after its prompt. Prints one JSON
// line; the graph is hex.
//
//   node crates/conformance/tests/gpu/forward-fixture.mjs <repository root> <family>
//
// qwen3: GP-19's fixture, fused, with query and key norms. qwen3-q4: the same
// as a q4 export, binary32 where q4f16 has halves. qwen2: Qwen2.5's
// decomposed export, with query, key and value biases. llama: Llama's fused
// export, with Llama 3 rotary scaling. step: qwen3-q4 at one layer of width 32; step-qwen2:
// qwen2 at the same size.

import { buildOnnxFixture } from "./fixture.mjs";
import { onnxFile } from "./onnx-write.mjs";
import { referenceModel, tinyQwen2 } from "./reference.mjs";

const family = process.argv[3] ?? "qwen3";
let model, graph, config, prompt;
if (family === "qwen3") {
  const fixture = buildOnnxFixture();
  model = fixture.model;
  graph = fixture.files.get(fixture.path);
  config = JSON.parse(fixture.files.get("config.json").toString("utf8"));
  prompt = fixture.prompt;
} else if (family === "qwen3-q4") {
  // EN-96: the same Qwen3 shape as onnx-community's q4 export writes it, with
  // binary32 scales, embedding and norms.
  model = tinyQwen2(16, "onnx", "f32", "dense", { qkNorm: true });
  ({ bytes: graph, config } = onnxFile(model, "qwen3"));
  prompt = model.prompt;
} else if (family === "step") {
  // KN-97: the smallest Qwen3 shape a q4 product takes, one layer, small
  // enough for Lean to evaluate a decode step on.
  const dims = { d: 32, n_heads: 2, n_kv_heads: 1, hd: 16, ff: 32, vocab: 8, n_layers: 1 };
  model = tinyQwen2(16, "onnx", "f32", "dense", { qkNorm: true, dims });
  ({ bytes: graph, config } = onnxFile(model, "qwen3"));
  prompt = model.prompt;
} else if (family === "step-qwen2") {
  // KN-97: the same, as Qwen2.5's decomposed export with biases and halves.
  const dims = { d: 32, n_heads: 2, n_kv_heads: 1, hd: 16, ff: 32, vocab: 8, n_layers: 1 };
  model = tinyQwen2(16, "onnx", "f16", "dense", { vectors: "f16", dims });
  ({ bytes: graph, config } = onnxFile(model, "qwen2", "decomposed"));
  prompt = model.prompt;
} else {
  const llama3 = { factor: 4, low: 1, high: 4, orig: 64 };
  model = tinyQwen2(16, "onnx", "f16", "dense", family === "llama" ? { vectors: "f16", llama3 } : { vectors: "f16" });
  ({ bytes: graph, config } = onnxFile(model, family, family === "qwen2" ? "decomposed" : "fused"));
  prompt = model.prompt;
}
const reference = referenceModel(model);
let last;
for (const id of prompt) last = reference.step(id);
const tokens = [];
const logits = [];
let margin = Infinity;
for (let i = 0; i < 16; i++) {
  const sorted = Array.from(last.logits).sort((a, b) => b - a);
  margin = Math.min(margin, sorted[0] - sorted[1]);
  tokens.push(last.token);
  logits.push(Array.from(last.logits));
  last = reference.step(last.token);
}
console.log(JSON.stringify({
  graph: Buffer.from(graph).toString("hex"),
  config,
  prompt,
  tokens,
  logits,
  margin,
}));
