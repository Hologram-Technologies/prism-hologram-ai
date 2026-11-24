# Exact matmul, Verdant's tensor core, and a faster exact product

A study of afflom's tensor stack (uor-matmul, Verdant Tensor, vTensor, Verdant Engine) and of its claim that a large part of a 3D engine reduces to verified semiring contractions over a codec-aware exact matmul, asked for one purpose: whether that mathematics makes this repository's integer inference fast. This note is the evidence and a proposal. Nothing here is registered, built or proved in this repository; Ilya decides what ships.

Read against `main` at `a67b077`; uor-matmul 0.1.0 (the version this repository already locks); verdant-tensor 2.20.0; verdant-engine `50bb182`; vTensor `b0ce3f6`; lexlean-matmul `d2ed5e6`; WASM-GEMM-GNAF `917306f`. Measurements are from 2026-11-24 on this Windows 11 machine, one thread, Rust 1.98 nightly, WebAssembly run in Node 22 (V8).

## Verdict

1. No algorithm in that stack computes a 4-bit matrix times a vector in fewer effective operations than a vectorised multiply-add. Measured in WebAssembly: uor-matmul's product 0.45 billion multiply-adds per second, a sum-per-code form 1.2, a plain SIMD loop 7.4. Its lookup tables cut operations at most 1.8 times for 4-bit weights and have no SIMD form for one vector; Strassen needs three large dimensions and a vector has one.
2. The stack's real contribution is a principle, and this repository has not used it yet: an exact integer sum has one value however it is grouped, so every fast factorisation of it is bit-identical. SIMD lanes, threads, GPU tiles and narrow accumulators need no tolerance and no reference run, only a bound.
3. Applied here, that principle is worth more than a new algorithm. This engine computes its unit sums through uor-matmul's scalar reference dot at 0.23 billion multiply-adds per second, then rounds each row through a 768-bit register read about 27 times. A complete exact product (packed nibbles, group scales, one correct rounding per row) written as two narrow contractions ran at 2.96 as a standalone kernel in WebAssembly on one thread. Prototyped in `crates/exact`, the same idea made the real `q4_product_with` 2.5 to 2.9 times faster as the engine is built and about 4 times with SIMD, bit-equal on every row.
4. The 3D-engine claim does not transfer as stated. In the code a minority of subsystems are contractions, most of them fall back to a scalar reference dot on WebAssembly, and the Lean theorems cover descriptor records and single evaluations, not that any kernel computes its product.
5. The one place a semiring other than (+, ×) helps is small: the greedy pick is a (max, +) contraction, and this repository already prints that kernel and does not use it.

## What the stack is

| Piece | What it is | State |
| --- | --- | --- |
| uor-matmul (core, codec, gemm, kernels) | A `no_std`, allocation-free Rust library for C = A·B over coded operands: "decode the code, accumulate exactly, encode once". Integer accumulators wide enough that overflow is unreachable; floats decoded to exact dyadic rationals, added as integers and rounded once. Two semirings: (+, ×) and (max, +). Kernels for AVX2, AVX-512 VNNI, NEON and WebAssembly SIMD (i8 only) | Tested by differential runs against its reference traversal. Its README states there are no proofs |
| Codecs | Identity, 16-entry grid, packed nibbles, codebooks (including an E8 lattice book), sign, 2-bit ternary, offset, run-length. One codec per matrix | No per-group scale: GGUF Q4_0 and MatMulNBits are not representable as one coded matrix |
| Verdant Tensor | Two layers in one crate: a game-engine layer of wrappers over uor-matmul, and a bit-level software IEEE binary32 re-implementation of GGML's CPU row kernels (Q8_0, Q4_0, K-quants, softmax, rotary, SiLU, top-k) | Each row dot is exact in integers within a block, then accumulated in emulated f32 to match GGML's word. No matrix-level quantised product, no attention, no forward pass |
| vTensor | A GGML device backend for llama.cpp built on Verdant Tensor | Native only, f32, 2 of 19 roadmap boxes ticked; it has not run a model |
| lexlean-matmul | The same method as a pure LexLean reference, a browser calculator up to 8 by 8 | 241 kernel-checked theorems about the model; its own text says they do not establish a refinement to the Rust |
| WASM-GEMM-GNAF | A Lean project to prove one WebAssembly GEMM binary optimal under an abstract cost | Not established: 24 of 60 required declarations, no binary |

## The 3D-engine claim, checked

Verdant Engine's README says every core engine pass reduces to Prism-scheduled semiring contractions over uor-matmul, verified as fifteen kernels. Read against the code:

| Subsystem | In the code |
| --- | --- |
| Audio mix and FIR, coded animation and geometry, all-pairs shortest paths, frustum and support bounds | Real contractions: (+, ×) over i16 or coded i32, or (max, +) over tropical i32 |
| Matrix and vertex transforms, constraint mass | uor-matmul's float product natively; a lossy Q16 or Q12 scalar dot on WebAssembly. The two targets give different results |
| Skinning, rasteriser, swept-AABB broadphase, the path variant that keeps next hops | Hand-written loops, no contraction |
| "Verified" | The kernel theorem is `decide` over a hand-written record (columns positive, accumulator bits sufficient, tile aligned). 408 of the engine's 413 theorems are `reflexivity` or `decide` on fixed inputs. vTensor says so itself: the theorem verifies the predicate's logic, not that an implementation satisfies it |
| Speed | No throughput number in either repository; no WebAssembly SIMD and no WebGPU execution of a contraction |

So the claim is a design direction with a real kernel under it, not an established result. What does transfer is the method both repositories share with this one: specify a kernel as an integer program, generate it, and test it against a pinned oracle with a planted defect.

## What the mathematics offers one matrix times one vector

A decode step is 197 products of a 4-bit matrix by one vector. The candidates, and what each can give:

| Technique | Where | Best case for 4-bit weights | Applies to one vector |
| --- | --- | --- | --- |
| Per-input lookup tables (Four Russians style): tabulate each pair of inputs against all 256 code pairs, then one load and add per pair of weights | uor-matmul `gemm_tabulated` | 1.8 times fewer operations at 4,096 outputs, break-even at 512; the build is 512 multiplies per input pair | Yes, but scalar: WebAssembly has no gather, and the table kernels exist only for 8 or 16 rows |
| The same for ternary, four trits per byte, tables built by adds | uor-matmul `Ternary<4>` | 3.2 times fewer operations | Yes; the one case where a table plausibly beats SIMD, for Bonsai |
| Sum the inputs per weight code, then 16 multiplies per group | not in the library; tried here | trades each multiply-add for an indexed add | Measured slower: 1.2 against 7.4 |
| Strassen and Winograd, exact over integers | uor-matmul `strassen` | 56 % at 4,096 cubed | No: all three dimensions must be large and even |
| Row and column collapse | uor-matmul `collapse` | large when rows repeat | No: one activation vector has nothing to collapse |
| Blocked exact product | uor-matmul `gemm` | 2.3 to 2.8 times a plain loop at 16 positions (measured below) | For prefill only |
| (max, +) | uor-matmul tropical, decision 48's kernel 10 | the greedy pick as one contraction | Yes, small |

Measured, an 8,960 by 1,536 matrix of 4-bit weights times 16-bit codes, sums per group of 32, in billions of multiply-adds per second:

| Variant | WebAssembly, no SIMD | WebAssembly, SIMD | Native, AVX2 |
| --- | ---: | ---: | ---: |
| Packed nibbles, one weight at a time | 1.26 | 0.97 | 1.67 |
| Weights unpacked to i8, plain loop | 2.69 | 7.44 | 43.1 |
| Sum per code, then 16 multiplies | 1.33 | 1.16 | 2.36 |
| uor-matmul, one call per group | 0.42 | 0.32 | 0.28 |
| uor-matmul, the whole matrix times the vector | 0.44 | 0.45 | 0.72 |
| uor-matmul, 16 positions at once | 2.72 | 3.13 | 9.79 |
| Plain loop, 16 positions at once | 1.33 | 1.10 | 4.86 |

Every variant gave the same integers. uor-matmul has no WebAssembly SIMD kernel for i16, which is why its rows do not move with SIMD.

## Where this engine's token goes, by construction

Read from `crates/exact`, `crates/cpu-decode`, `app/src/Engine` and `site/app/engine/integer-gpu.mjs`.

| Step | What the code does | Cost |
| --- | --- | --- |
| Unit sums | Per weight: extract the nibble, decode it through a 16-entry grid codec minus its zero point, widen to i16, then uor-matmul's `dot_ref`, the scalar reference | 10 to 15 scalar operations per weight; 0.23 billion multiply-adds per second in the 2026-11-19 profile, 58 % of the q4 time |
| Recombination | Per row: a heap vector of (i128, exponent) terms; one i128 when they fit, else a 768-bit register term by term | 25 % of the q4 time |
| The one rounding | `round_to_binary32` asks the register for its magnitude about 27 times, each a copy (and negate) of 12 limbs | inside that 25 % |
| Head | Per weight, decode a half to fixed point, then an i64 multiply-add | 25 % of a token |
| Attention | Per cached position and per dimension, decode two binary32 values and add into the 768-bit register | grows with context; the 500-token prompt took 961 s to its first token |
| On WebGPU, accumulate | One invocation per row; per unit, 12 storage loads and 12 stores into a 384-bit register | parallel over rows only |
| On WebGPU, finish | Two scans of 384 bits, one bit per iteration, each a storage load | about 768 loads per row |
| On WebGPU, the dense head | The full 384-bit register add, once per weight | |
| On WebGPU, between products | One submission and one `mapAsync` readback per product, 197 per token, back to the worker that holds the residual | |

The definition forces none of this. `q4ProductProduct` says a row is the round-to-nearest-even binary32 of an exact sum; it names no register width. The CPU already takes one i128 when the terms fit. What the definition forces is an exact value across groups whose exponents differ, and that range is small.

## The proposal: a product as two narrow contractions and one encode

The weight codec has two levels, which uor-matmul's one-codec matrix cannot hold but its sentence can: nibbles under a scale per group. So a row is

    y_i = RNE( Σ_g  m_ig · 2^(e_ig − p_g) · s_ig ),   s_ig = Σ_{j in g} (n_ij − 8) · c_j

and it factors into two exact contractions and one encode.

1. **Unit sums in i32 lanes.** |n − 8| ≤ 8 and |c| ≤ 32,767, so 32 terms stay below 2^23. `i32x4.dot_i16x8_s` computes eight products per instruction exactly. The nibbles are unpacked 16 bytes at a time; the weights stay 4-bit in memory.
2. **The row in one i64.** A term is a 23-bit sum times an 11-bit significand, 34 bits, and a row has at most 280 terms, 9 more bits. Shifted to the row's lowest exponent, the whole row fits a signed i64 whenever the exponents in it spread by at most 20 bits. A row that spreads further takes the wide form, the same value by another route.
3. **One rounding by count-leading-zeros**, on the i64, in constant time.

The bound is the proposal's one new fact, so it was measured. In the three real Q4_0 files of [VRAM_ASSESSMENT.md](VRAM_ASSESSMENT.md), 980,592 rows and 48 million group scales:

| Model | Rows | Exponent spread of the scales within a row: median | 99th percentile | Largest |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 456,064 | 1 | 3 | 10 |
| SmolLM2-135M | 153,792 | 1 | 3 | 5 |
| Llama 3.2 1B | 372,736 | 2 | 3 | 6 |

So the weights use at most 10 of the 20 bits, and the activation powers of one vector may spread by 10 before a row leaves the i64. How far real activation powers spread is not measured here; it needs the engine's own quantiser on a real run.

Measured, the complete product (packed nibbles, 11-bit signed scales with exponents up to 10 apart on one row in fifty, 16-bit codes, one power per group, one rounding per row), the narrow form against a form that places every term in an i128, billions of multiply-adds per second on one thread:

| Spread of the activation powers | i128 per term, WebAssembly SIMD | i32 and i64 lanes, WebAssembly SIMD | i32 and i64 lanes, no SIMD | Rows that took the wide form | Bit-equal |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 1.37 | 2.96 | 2.27 | 0 of 8,960 | yes |
| 6 | 1.55 | 2.95 | 2.27 | 0 | yes |
| 12 | 1.55 | 2.93 | 2.28 | 180 | yes |

Against the engine's measured 0.23, the narrow form is 13 times faster on one thread with the weights still packed, and the unpacked loop above (7.44) says another 2.5 times is there if the unpack is vectorised by hand. Even the i128 form is 6 times the engine, so most of the gap is the path through the reference dot and the wide register, not the width of the arithmetic. These are a standalone kernel's numbers, not the engine's; the scales and codes are synthetic, shaped by the measured spreads.

### What it would give, projected

| | Today, measured | Projected | Basis |
| --- | --- | --- | --- |
| q4 products, one thread, WebAssembly | 0.23 G multiply-adds per second | 3 to 7 | the two tables above |
| With the helpers already built (GP-52, up to 8) | | 4 to 8 times that, less messaging | the plan's own estimate for threads |
| Qwen2.5-1.5B on the CPU | 0.4 tokens per second | several tokens per second | about 1.5 G multiply-adds per token; attention and the head must follow or they bound it |
| WebGPU | 0.4 tokens per second | not projected | the float engine this repository removed ran the same model at 70.7 with the same bytes read per token; the integer kernels are bounded by the register, the scans and the readbacks named above, none of which the definition requires |

No figure in this table is measured on the engine.

### Prototype in `crates/exact`, measured

Built on branch `proto/narrow-q4-product` on 2026-11-24, in `crates/exact/src/lib.rs` only, with no dependency, build-flag or interface change. It is a prototype: no ID is registered and no LexLean theorem is written, so it is not mergeable under R3 as it stands.

What changed: `q4_unit_sums` and `q4_product_with` take a unit's bytes two weights at a time into `i32` sums, read each scale's whole number in an `i32`, add a row in one `i64` when `highest − lowest + carry ≤ 62`, and round it by one count of leading zeros. A row past the bound takes `place_terms` and the wide register as before. The product as it was is kept under `#[cfg(test)]` as the reference.

| Check | Result |
| --- | --- |
| Unit sums equal the reference (`uor-matmul`'s codec and `dot_ref`) | 800 products: every block in `Q4_BLOCKS`, zero points absent and packed, ragged widths, both groupings |
| Rows equal the reference | 3,600 products at three spreads: close powers (all narrow), far powers (rows leave the narrow form), the whole binary32 range (subnormals and infinity) |
| Narrow rounding equals `round_exact` | 184,000 values over powers −260 to 199, ties included |
| Narrow scale read equals `Q4Scales::at` | all 65,536 halves and 2,000,000 binary32 patterns |
| Planted defects | the bound loosened to 200, ties rounded away from even, and the high nibble read as the low: each fails the tests, and the tests pass again when it is removed |
| The repository's own tests | `engine_en_31` to `engine_en_39` and `kernel_kn_93` pass; `engine_en_30` fails before and after for a generated file absent here; the nine engine tests ran in 17 s against 65 s before |
| `cargo fmt --check`, `clippy -D warnings` on the crate | clean, on the pinned 1.97.1 |
| `engine.wasm` | 2,070,113 bytes against 2,068,474 before, in a local build: 1,639 more |

Speed, `q4_product_with` on main against the prototype, the same bits on every row, WebAssembly in Node 22, one thread, the best of five runs on a machine that was also doing other work (single runs varied by up to two times); half scales within two powers of each other, inputs within four:

| Shape (rows by columns) | As the engine is built, no SIMD: main | prototype | times | With `+simd128`: main | prototype | times |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,960 by 1,536 | 32.9 ms | 11.4 ms | 2.9 | 29.5 ms | 6.8 ms | 4.3 |
| 1,536 by 8,960 | 28.5 ms | 11.3 ms | 2.5 | 23.7 ms | 6.8 ms | 3.5 |
| 1,536 by 1,536 | 5.8 ms | 2.0 ms | 2.9 | 4.6 ms | 1.2 ms | 4.0 |
| 256 by 1,536 | 0.93 ms | 0.37 ms | 2.5 | 0.78 ms | 0.22 ms | 3.5 |

That is 1.2 billion multiply-adds per second without SIMD and 2.0 with it, against 0.4 to 0.5 for main in the same harness.

What this corrects in the section above: the standalone kernel's "13 times" was against the 0.23 of the 2026-11-19 profile. Measured in one harness, main's product runs at 0.4 to 0.5, and the prototype is 2.5 to 2.9 times faster as the engine is built and about 4 times with SIMD. The rest of the standalone figure needs SIMD switched on in the engine's build and a hand-vectorised unpack, neither of which this prototype does.

### A whole token, measured

The real model through the engine's own forward pass: `onnx-community/Qwen3-0.6B-ONNX` at `79346d3`, `onnx/model_q4f16.onnx` (569,789,750 bytes), read by `hologram-ai-onnx-preflight`'s stream and run by `hologram-ai-cpu-decode`'s `advance`, `step` and `greedy`, the code `engine.wasm` wraps. One small harness outside the repository, built twice on the pinned 1.97.1 for wasm32 with no SIMD: once against `main` at `a67b077`, once against the prototype. Node 22, one thread, no helpers, the "law" prompt of `bench/references/qwen3-0.6b.json` (33 ids) and 12 greedy tokens; two runs of each build in opposite orders, on a machine that was also doing other work.

| | Main | Prototype | Times |
| --- | ---: | ---: | ---: |
| A prompt id (28 layers, no head) | 1.73 and 2.07 s | 0.72 and 0.72 s | 2.4 to 2.9 |
| A generated token (28 layers and the head), median | 2.29 and 2.54 s | 1.37 and 1.43 s | 1.6 to 1.9 |
| The 12 token ids | 785, 1882, 553, 892, 264, 4031, 9044, 264, 2329, 304, 279, 3639 | the same | |

The ids are also the first 12 of the reference this repository records for that prompt, so the prototype's engine gives the committed tokens.

What this says:

- The gain on a product carries to the layers: a prompt id, which is the layers alone, is 2.4 to 2.9 times faster.
- A token gains less, 1.6 to 1.9 times, because the head is untouched. The difference between a token and a prompt id, 0.55 to 0.7 s on the prototype, is the head and the last norm: about half of a token now, where it was a quarter. The head is the next thing to make narrow, and the same argument applies to it: a half weight times a 16-bit code is an exact integer, and a row is one sum.
- This is one thread with no SIMD. The helpers (GP-52) and `+simd128` multiply on top and are not measured here.

### The head, the same way

The head is `dense_product_with` over the half-precision embedding, 151,936 rows of 1,024. As written, each weight is decoded by `half_fixed` behind a three-way branch, each row allocates its terms, and each row is rounded through the wide register. The second step of the prototype changes that for halves stored output-major, which is how an embedding table lies and how the head reads it:

- a group of 32 halves is read without a branch and summed with its codes in one `i64` (`half_group`); a half that is not finite is refused as before;
- a row's group sums are added in one `i128` at the row's lowest power when `highest − lowest + carry ≤ 126`, the bound `place_terms` already holds its own sum to, and rounded by the direct rounding, now over an `i128` (`round_whole`);
- a row past the bound, and every other format and layout, takes the code as it was.

| Check | Result |
| --- | --- |
| Rows equal the reference | 1,500 matrices at three spreads, half, binary32 and bfloat16, both layouts, both groupings |
| The branchless read equals `half_fixed` | all 65,536 halves, five codes each; the same halves refused |
| A half that is not finite | refused in whichever group it lies, as the reference refuses it |
| Direct rounding on totals up to 126 bits equals `round_exact` | 80,000 values over powers −280 to 119 |
| Planted defects | a hidden one given to subnormals, the sign dropped, a group's power off by one, a non-finite half let through: each fails the tests |
| The repository's own tests | `engine_en_31` to `engine_en_49`, `kernel_kn_80` to `kernel_kn_99` pass; `engine_en_30` as before |
| `engine.wasm`, local build | 2,072,401 bytes: 3,927 more than main's 2,068,474 |

The whole token again, measured as above, two runs of each build alternating:

| | Main | Prototype, products only | Prototype, products and head |
| --- | ---: | ---: | ---: |
| A prompt id (28 layers, no head) | 1.49 to 2.07 s | 0.72 s | 0.74 and 0.82 s |
| A generated token, median | 2.23 to 2.54 s | 1.37 and 1.43 s | 1.05 and 1.14 s |
| Against main | | 1.6 to 1.9 times | 2.0 to 2.1 times |
| The 12 token ids | the reference's | the same | the same |

A token is now about 0.75 s of layers and 0.3 s of head, where main spends about 1.5 s and 0.7 s. What is left in the layers is no longer only products: attention, the norms, rotary positions and the quantiser run on the wide register per element and were not touched.

### What was left, profiled, and the rounding

The prototype's forward pass sampled every 250 µs by Node's CPU profiler on the same model and prompt (33 prompt ids and 8 tokens, so the layers weigh more than the head), built with function names:

| Where the time was | After products and head | After the rounding and the attention sum |
| --- | ---: | ---: |
| q4 products | 55.8 % | 72.6 % |
| The wide register's rounding (`round_to_binary32`, `full_magnitude`), reached per element from the norms, bias and residual adds, rotation and gating | 18.1 % | under 1 % |
| Attention (`attend_head`) | 11.6 % | 7.5 % |
| The head (`dense_product_with`) | 9.6 % | 12.1 % |
| The quantiser | 3.0 % | 3.5 % |
| Allocation | 3.6 % | 3.8 % |
| All sampled time, the same work | 60.4 s | 30.2 s |

The two runs were not on an equally loaded machine, so the shares are the finding and the totals are indicative.

The first column says the per-element stages had become the second cost: each rounds one value through the register, and the register's rounding formed the magnitude again for every bit it read, about 27 times a value. `uor-matmul`'s own documentation names the remedy, forming the magnitude once. Three changes, none to a stage's definition:

- `round_to_binary32` forms the magnitude once and takes the significand as one window of it. A finite result's leading one is at most bit 447, inside the twelve limbs, so the magnitude read once is the whole magnitude.
- `round_exact` rounds its `i128` directly (`round_whole`) with no register at all.
- Attention's two sums use `Sum`, an exact sum held in one `i128` at the lowest power seen, which moves to the register at the first term that does not fit.

Rotation and the residual add were left exactly as they are: `kernel_kn_88` and `kernel_kn_89` pin their source lines so that a change to them fails before any row is compared, and they gain from the faster rounding without being touched.

| Check | Result |
| --- | --- |
| The register's rounding equals the rounding as first written | 75,600 registers of one to four terms over powers −300 to 329, both signs, ties included. This test caught a defect in the first rewrite: a value below the smallest subnormal has no bit at or above the last significand bit |
| `Sum` equals the register | 12,000 sums of 1 to 40 terms at three spreads, with terms that cancel and terms that move the sum to the register |
| `round_exact` equals the rounding as first written | 66,000 values up to 127 bits |
| Planted defects | the sum's bound loosened, its shifts swapped, the held total dropped on the move to the register, the window one bit short, the sticky bit ignored: each fails the tests. The test references were then pointed at the rounding as first written, so they do not lean on the function under test |
| The repository's own tests | all 89 of `--test kernel`; `engine_en_31` to `engine_en_49` |
| `engine.wasm`, local build | 2,073,604 bytes: 5,130 more than main's |

The whole token, as before, two runs of each build alternating:

| | Main | Prototype, all of the above |
| --- | ---: | ---: |
| A prompt id (28 layers, no head) | 1.50 and 2.19 s | 0.56 and 0.56 s |
| A generated token, median | 2.21 and 2.26 s | 1.02 and 1.04 s |
| The 12 token ids | the reference's | the same |

A prompt id is 2.7 to 3.9 times faster and a token 2.1 to 2.2 times.

What bounds a token now is plain: 85 % of it is the inner loops of the two exact products, running as scalar WebAssembly at about 1.2 billion multiply-adds per second. Nothing wide is left in them. The next multipliers are the ones measured earlier and not yet applied: SIMD in the engine's build (2.0 with the flag alone, 7.4 for a hand-vectorised loop on unpacked weights), the helper threads that already exist, and WebGPU with the same narrow forms.

### SIMD, tried

What turning on `+simd128` in the build does to a real token, with no source change: the same harness built both ways from the prototype, two runs each, alternating, on a machine noisier than in the runs above (the no-SIMD build measured 0.80 and 0.94 s a prompt id here, against 0.56 s earlier).

| | Prototype, no SIMD | Prototype, `+simd128` |
| --- | ---: | ---: |
| A prompt id (layers only) | 0.80 and 0.94 s | 0.47 and 0.56 s |
| A generated token, median | 1.45 and 1.63 s | 1.18 and 1.31 s |
| The 12 token ids | the reference's | the same |

So the flag alone is about 1.7 times on the layers and 1.2 to 1.25 times on a token, the head gaining little: its `i64` products have no SIMD multiply in WebAssembly.

Three reshapings of the q4 inner loop were then tried to give the compiler's vectoriser more to work with, each passing every equality test, and none moved the product's rate past the 2.0 billion multiply-adds per second the flag already gives:

| Tried | Product rate with SIMD | Kept |
| --- | ---: | --- |
| The zero point taken out of the loop: Σ(n − z)·c = Σ n·c − z·Σ c, with Σ c found once per unit | 1.8 to 1.9 | no |
| Each unit's input power and weight block found once per matrix, not by a division per unit per row | 2.0 | no |
| A row's nibbles unpacked into two planes in one pass, then plain dot products | 2.0, and slower without SIMD (0.94 against 1.2) | no |

A fourth, reading a scale without normalising it, could not be told from noise. All four were reverted; the branch holds none of them.

What this says: the compiler's vectoriser does not turn a 16-byte unit into the handful of `i32x4.dot_i16x8_s` instructions it could be, and no arrangement of safe scalar source changed that. The 7.4 measured earlier came from a loop over weights already unpacked to bytes with no per-unit work around it. Reaching it needs the kernel written with WebAssembly's SIMD operations by name, which `crates/exact` cannot hold as it stands (`#![forbid(unsafe_code)]`, and no equality test runs under WebAssembly), or generated, as row 13 plans. That is question 3 below, and it is where this prototype stops.

### What Lean proves of it, and what it cannot yet

Run on 2026-11-24 with the toolchain this repository pins: `lexlean 0.3.0` and Lean 4.32.1 in the SDK image of `prismpm.lock`, on a copy of `app/` inside the container.

**Proved, for every input** (`app/src/Proofs/StageQ4Cut.lex.tex`, 19 theorems, `lexlean verify` answering `verified 11 modules`, `lexlean fmt --check` and `lexlean lock --check` clean):

| Theorem | What it says |
| --- | --- |
| `q4_sum_pos_cut`, `q4_sum_neg_cut` | For every matrix, input, row, start `k` and lengths `early` and `later`: the stage's own `q4ProductSumPos` (and `Neg`) over `early + later` terms from `k` is its sum over the first `early` plus its sum over `later` terms from `k + early`. By induction, at no fixture |
| `narrow_word_holds`, `whole_word_holds` | A total below 2^63 is itself modulo 2^64, and one below 2^127 is itself modulo 2^128: a word that is wide enough holds the sum unchanged |

The cut theorems are the statement the plan promises and `app/src/Proofs` did not hold: a row's exact sum is the same however its range is cut. Applied repeatedly they give the sum by units of 32, by tiles, or by the row slices the helpers take (EN-92, which is tested and not proved). A planted defect, the later part started one term late, is rejected by Lean with the goal left unsolved.

How it is proved matters for whoever extends it. In this LexLean a `simplify` proof is `simp only` over the names it lists and nothing else, so a recursion that steps its start by `k + 1` and a claim that speaks of `k + early` do not meet without help. Two intermediate sums defined by recursion on `early` (the early terms then the later sum, and the later sum reached by stepping past the early part) carry the argument in three inductions, each using one small rewriting lemma proved by `linear_arithmetic`. The rule that turns `k + (a + 1)` into `(k + 1) + a` loops, because Lean reads `k + 1` as `k + (0 + 1)`; the proof uses the opposite direction and keeps it out of the induction that unfolds the sum.

**Not provable with this prover, measured:**

| Tried | Lean's answer |
| --- | --- |
| `(a + b) · c = a · c + b · c` by `simplify`, by `linear_arithmetic`, and by induction on `c` | unsolved: `LexLeanRuntime.multiply` of two variables is opaque to `simp only`, and `omega` treats each product as an unrelated atom |
| `(a · b) · c = a · (b · c)` | unsolved, the same way |

This is the limit KN-72 recorded. It decides what remains tested:

- A unit's scale taken out of its sum, Σ c·(n − z)·s = (Σ c·(n − z))·s. This is what lets the engine add a unit's 32 products before multiplying by the scale once.
- The common power of two taken out before the rounding, RNE(m · 2^a at power k) = RNE(m at power k + a). This is what lets a row be added at its lowest power and rounded from a short word.

Both are true and both are what the prototype's equality tests exercise, but neither can be a theorem here until LexLean can reason about a product of two variables, or the stage is restated so that the factor is applied by a definition Lean can unfold, as `Engine.Word::mulB` does for the scale product.

Not done: the module is not registered. It has no ID in `model/ids.toml`, no scenario and no pinned test, and `site/app.json` does not name its theorems as EN-14 requires; `just vv` was not run. The 89 kernel tests pass with the module present.

Not measured: the page itself, since a changed engine is refused by decision 80 until the kernel seals its address, and resealing needs the SDK image; WebGPU; more than one thread; a longer context, where attention grows. The per-stage profile could not be taken: `profile.mjs` against the published page stalled twice in headless Chrome after the model had downloaded.

### What must be proved, and what is only tested

| Claim | How |
| --- | --- |
| The narrow row equals the plain row whenever the spread bound holds: Σ of terms shifted to a common exponent, in a 64-bit word, is the exact sum | A LexLean theorem over all inputs. It is the "blocked and tiled forms equal the plain form" statement the plan promises and `app/src/Proofs` does not yet hold |
| The unit sum fits its lane | Already the bound of KN-57 |
| The rounding from an i64 equals `binary32Round` of the same value | A theorem; decision 42 already states the rule |
| A row outside the bound takes the wide form | Tested, with a planted row that spreads by 21 |
| Fast path equal to the definition, bit for bit, on real models | The equality harness that exists (rows 2 and 3) |

A proof here is cheaper than it looks because the claim is about integers: no rounding enters until the single encode. That was the expectation when this table was written. What the prover then accepted and refused is under "What Lean proves of it, and what it cannot yet": the regrouping is proved, and the two steps that take a factor out of a sum are not provable with this LexLean.

### Order of work

Each step registered, given a scenario and a failing test first (R3), and kept only if its measurement moves and the tokens do not.

1. Unit sums through a SIMD kernel in `crates/exact` in place of `dot_ref`. No dependency changes; uor-matmul stays for the types it supplies. Check `engine.wasm` against EN-26, which has little room left.
2. The i64 row and the constant-time rounding, with the wide form kept behind the bound.
3. The same two forms as printed WGSL kernels: accumulate in two words, finish by `countLeadingZeros`, and the bound checked per row.
4. The residual kept on the GPU between products (kernels 7, 9 and 10 are printed and unused), so a token is one readback, not 197.
5. Attention, which needs a decision first (below).
6. Prefill in blocks through uor-matmul's blocked product, where it measured 2.3 to 2.8 times a plain loop.

## What else transfers

- **The greedy pick as (max, +).** Kernel 10 exists; using it removes the head's readback of 151,936 logits.
- **Tables for ternary.** For Bonsai's ternary-per-128 weights, four trits per byte against a 256-entry table built by adds is the one configuration where a lookup may beat SIMD multiply-add. It is worth one measurement before the ternary stage is written.
- **Deterministic elementary functions as tables.** Verdant's exponential, sigmoid and sine programs are integer programs, the same on every device. They are an interpreter, too slow per element, but they are a ready way to generate addressed tables offline.
- **The claim discipline.** uor-matmul separates results on arbitrary data from results that win because the data has a small alphabet, and labels every figure. This repository's ledger does the same.

## What does not transfer

- The codec model as it stands: one codec per matrix, one bound shared by both operands, so it cannot see that a 4-bit by 16-bit product needs 19 bits.
- Verdant Tensor's LLM-shaped kernels: they are f32 by design, to equal GGML's words, with int8 activations.
- vTensor as a shortcut: native, f32, incomplete.
- "Verified" as a property this repository could cite: the proofs there do not reach the kernels.

## Not measured

The engine itself with any of this; real activation power spreads; WebGPU; the head and attention reformulated; more than one thread; a browser other than V8; a phone. The per-stage profile the ledger asks for was started twice on 2026-11-24 against the published page and stalled both times after the download.

## Questions only Ilya can answer

1. May a stage have a fast form that is selected by a bound on its inputs, with the wide form as its fallback, provided Lean proves the two equal? That is the whole proposal.
2. Attention's scores and outputs are sums of products of two binary32 values, which is what makes them need a wide register per element. May attention take its keys, queries and values on 16-bit codes with one power per group, as the products take their inputs, so that it too becomes a narrow exact contraction? That changes the stage's definition and its greedy agreement with the float model, which would have to be measured again.
3. Is the WebAssembly SIMD path to be written by hand in Rust and tested equal, or does it wait for the generated kernels of row 13?
