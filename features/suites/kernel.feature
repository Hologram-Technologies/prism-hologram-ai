Feature: kernel

  The Hologram AI kernel, in app/: every decision the application makes about
  what it may load and run. A request names one decision in its first byte and
  carries that decision's numbers; the answer is the verdict. The engine and the
  page obey the verdict and never decide for themselves.

  @KN-05 @build
  Scenario: A buffer is admitted exactly when its expected and observed labels are equal and its declared and observed lengths are equal
    Given the admission model in app/src/Kernel/Admission.lex.tex and its proofs in app/src/Proofs/Admission.lex.tex
    When the Lean kernel checks admitted_decides during lexlean verify in the gate
    Then admitted is true exactly when all four label words and the two lengths are equal
    And the verdict the application returns for decision 5 is decided by that same admitted

  @KN-06 @build
  Scenario: A tensor byte range is accepted exactly when it starts at or after the previous tensor end and ends within the file
    Given the range model in app/src/Kernel/Range.lex.tex and its proofs in app/src/Proofs/Range.lex.tex
    When the Lean kernel checks within_decides, accepted_decides and all_accepted_ordered during lexlean verify in the gate
    Then accepted is true exactly when the previous end is at most the offset and the offset plus the length is at most the file length
    And a list of ranges is all accepted exactly when each starts at or after the end of the one before it and ends within the file
    And the verdict the application returns for decision 6 is decided by that same accepted

  @KN-08 @build
  Scenario: The decode bucket is at least what is needed, never above the maximum, and never below the current bucket
    Given the bucket model in app/src/Kernel/Bucket.lex.tex and its proofs in app/src/Proofs/Bucket.lex.tex
    When the Lean kernel checks fits_decides and grow_bounds during lexlean verify in the gate
    Then for every need and current bucket within the maximum the new bucket covers the need, stays within the maximum and is not below the current bucket
    And a need or a current bucket past the maximum is refused by name
    And the bucket the application returns for decision 8 is the one grow gives

  @KN-09 @build
  Scenario: A turn token budget never exceeds the context that remains and never exceeds the request
    Given the generation model in app/src/Kernel/Generation.lex.tex and its proofs in app/src/Proofs/Generation.lex.tex
    When the Lean kernel checks has_room_decides, budget_within_context and budget_within_request during lexlean verify in the gate
    Then with room left the budget fits the context that remains and is at least one token
    And the budget never exceeds a request that was made
    And a context with no room left is refused by name
    And the budget the application returns for decision 9 is the one budget gives

  @KN-02 @build
  Scenario: A model is supported or derived exactly when no required key is missing, no unsupported feature is flagged and the manifest fits, and only then may weights download
    Given the preflight model in app/src/Kernel/Preflight.lex.tex and its proofs in app/src/Proofs/Preflight.lex.tex
    When the Lean kernel checks supported_decides, derived_decides and authorised_decides during lexlean verify in the gate
    Then the verdict is supported exactly when the model is runnable and its family is recognised
    And the verdict is derived exactly when the model is runnable and its family is not recognised
    And weights are authorised exactly when the model is runnable
    And each rejection names its reason, a missing key first

  @KN-04 @build
  Scenario: The quantisation tier chosen fits in memory whenever any tier does, and more memory never lowers it
    Given the tier model in app/src/Kernel/Tier.lex.tex and its proofs in app/src/Proofs/Tier.lex.tex
    When the Lean kernel checks half_up_bounds, tier_fits and tier_monotone during lexlean verify in the gate
    Then int8 in memory is chosen exactly when the parameters fit the budget at one byte each
    And int4 in memory is chosen only when half the parameters, rounded up, fit
    And a tier in memory is chosen whenever one fits
    And a larger budget never gives a lower tier in the order paged, int4 in memory, int8 in memory

  @KN-11 @build
  Scenario: A requested dimension is bound exactly when it lies within its bounds, to a size at least the request and never above the upper bound
    Given the shape model in app/src/Kernel/Shape.lex.tex and its proofs in app/src/Proofs/Shape.lex.tex
    When the Lean kernel checks in_bounds_decides and bind_bounds during lexlean verify in the gate
    Then a request is bound exactly when it lies between the lower and upper bounds
    And the size it is bound to is at least the request and at most the upper bound, for every step
    And a request outside the bounds is refused by name

  @KN-07 @build
  Scenario: A proposed trim is accepted exactly when what remains fits the context and restoring the newest dropped pair would not
    Given the trim model in app/src/Kernel/Trim.lex.tex and its proofs in app/src/Proofs/Trim.lex.tex
    When the Lean kernel checks trimmed_decides and trim_fits_decides during lexlean verify in the gate
    Then a proposed trim is accepted exactly when what remains fits the context
    And, when anything was dropped, restoring the newest dropped pair would pass the context
    And each refusal names the condition that failed
    And the verdict the application returns for decision 7 is decided by that same trimmed

  @KN-03 @build
  Scenario: A proposed stage plan is accepted exactly when its stage fits the memory budget, is the largest that does, and its stages cover every layer once
    Given the plan model in app/src/Kernel/Plan.lex.tex and its proofs in app/src/Proofs/Plan.lex.tex
    When the Lean kernel checks planned_decides and can_run_decides during lexlean verify in the gate
    Then a proposed plan is accepted exactly when the context and one stage fit the budget
    And one more layer would not fit, unless the stage is the whole model
    And the stages cover every layer with none empty
    And a model whose single layer does not fit beside the context is refused by name

  @KN-01 @build
  Scenario: Each working state is entered from exactly one state by exactly one event, failed is left only by reset, and every other step is refused
    Given the journey model in app/src/Kernel/Journey.lex.tex and its proofs in app/src/Proofs/Journey.lex.tex
    When the Lean kernel checks the eight enters theorems and failed_only_resets during lexlean verify in the gate
    Then preflight, download, compile, materialize and generating are each entered from exactly one state by exactly one event
    And ready is entered only from materialize when the labels are verified, or back from generating
    And failed is entered only by a failure while work is under way, and left only by reset
    And every other step is refused

  @KN-10 @build
  Scenario: A graph is importable exactly when its opset lies within the implemented window and no operator is unimplemented, and a wider window never makes an importable graph unimportable
    Given the fixture KN-10 needs
    When the suite exercises KN-10
    Then A graph is importable exactly when its opset lies within the implemented window and no operator is unimplemented, and a wider window never makes an importable graph unimportable

  @KN-12 @build
  Scenario: WebGPU is chosen exactly when the adapter is present and the model largest buffer fits its binding limit, and a wider limit never takes WebGPU away
    Given the backend model in app/src/Kernel/Backend.lex.tex and its proofs in app/src/Proofs/Backend.lex.tex
    When the Lean kernel checks gpu_usable_decides and limit_monotone during lexlean verify in the gate
    Then gpuUsable is true exactly when the adapter is present and the largest buffer is at most the binding limit
    And raising the binding limit never turns WebGPU into the CPU path
    And the answer to decision 12 is webgpu or cpu by that same gpuUsable
    And the compiled guest answers cpu when the largest buffer is over the binding limit, and invalid request for a short request, as the claims it replays list

  @KN-13 @build
  Scenario: A weight block length is the one its format and shape imply, and a shape whose columns do not divide into the format groups is refused
    Given the block model in app/src/Kernel/Blocks.lex.tex and its proofs in app/src/Proofs/Blocks.lex.tex
    When the Lean kernel checks shaped_decides and group_bounds during lexlean verify in the gate
    Then a shape is accepted exactly when rows and columns are at least one and the columns divide into the format groups
    And the answer to decision 13 is the block length rows times groups times bytes per group, or bad shape
    And the compiled guest answers bad shape when the columns do not divide into groups, and invalid request for an unknown format or a short request, as the claims it replays list

  @KN-14 @build
  Scenario: A claimed greedy pick is accepted exactly when its index is the first position holding the maximum score and the claimed score is that maximum
    Given the pick model in app/src/Kernel/Pick.lex.tex and its proofs in app/src/Proofs/Pick.lex.tex
    When the Lean kernel checks standing_decides and holds_decides, the second by induction over the positions, during lexlean verify in the gate
    Then a claim is accepted exactly when every earlier score is below the claimed score, the score at the index equals it, and no later score is above it
    And the answer to decision 14 checks all n scores from position 0
    And the compiled guest answers not first maximum when an earlier score ties the best, and invalid request for a short request, as the claims it replays list

  @KN-15 @build
  Scenario: A token is kept unpenalised exactly when no position inside the recent window holds it
    Given the penalty model in app/src/Kernel/Penalty.lex.tex and its proofs in app/src/Proofs/Penalty.lex.tex
    When the Lean kernel checks clear_decides and clear_from_decides, the second by induction over the history, during lexlean verify in the gate
    Then the token is kept exactly when no position at or after the window start holds it
    And the window starts window tokens before the end of the history, or at its start when the history is shorter
    And the compiled guest answers penalise when the token is in the window, and invalid request for a short request, as the claims it replays list

  @KN-16 @build
  Scenario: A speculative commit count is accepted exactly when every draft before the last committed position equals its verified pick and the draft at that position, if any, differs
    Given the speculation model in app/src/Kernel/Speculate.lex.tex and its proofs in app/src/Proofs/Speculate.lex.tex
    When the Lean kernel checks agrees_decides and agrees_from_decides, the second by induction over the drafts, during lexlean verify in the gate
    Then a count is accepted exactly when it lies in 1 to k plus 1, every draft before the last committed position equals its verified pick, and the draft at that position, if any, differs
    And the compiled guest answers wrong count when the count stops at a draft that agrees, and invalid request for a short request, as the claims it replays list

  @KN-17 @build
  Scenario: Unpacking a packed weight group returns the code packed at each place, for each format, and each code maps to its stated level
    Given the packing model in app/src/Kernel/Quant.lex.tex and its proofs in app/src/Proofs/Quant.lex.tex
    When the Lean kernel checks the round trip theorems for nibbles, pairs, triples and bits during lexlean verify in the gate
    Then unpacking any place of a packed group gives back the code packed at that place, for every code below its base
    And the answer to decision 17 is that code minus the format offset, written with its sign
    And the compiled guest answers invalid code for the unused 2-bit code, and invalid request for a short request, as the claims it replays list

  @KN-18 @build
  Scenario: An operator is supported exactly when its name is on the closed list of the export style asked about, and no name is supported under an unknown style
    Given the operator name model in app/src/Kernel/Opnames.lex.tex and its proofs in app/src/Proofs/Opnames.lex.tex
    When the Lean kernel checks opname_is_decides during lexlean verify in the gate
    Then a name is a listed name exactly when the four words of its 32 bytes equal that name's four words
    And the decomposed style lists the 27 names read from Qwen2.5-1.5B's 4-bit export and the fused style the 18 read from Llama 3.2 1B, Qwen3-0.6B and SmolLM2-360M, each written in the model as the four words of its bytes
    And the answer to decision 18 is supported or unsupported operator by that same opnameListed, and a style other than 0 or 1 is no question
    And the guest the app recipe builds answers unsupported operator for LayerNormalization, which is on neither list, and for Add asked of a fused graph, and supported for MatMulNBits, as the claims it replays list

  @KN-19 @build
  Scenario: A model configuration is recognised exactly when its type is a listed family and its shape is one the engine runs
    Given the family model in app/src/Kernel/Family.lex.tex and its proofs in app/src/Proofs/Family.lex.tex
    When the Lean kernel checks family_listed_decides, family_shaped_decides, family_supported_decides and family_unknown_decides during lexlean verify in the gate
    Then a type is listed exactly when it is qwen2, qwen3 or llama, read as the eight bytes of its name
    And a shape is one the engine runs exactly when the key-value heads are at least one and divide the heads, the head size is even and at least two, and layers, width and vocabulary are at least one
    And the answer to decision 19 is supported exactly when the type is listed, the activation is silu and the shape is one the engine runs
    And the guest the app recipe builds answers rejected: unknown family for gemma2 and for mixtral, a mixture of experts, and rejected: unsupported shape for llama with gelu, as the claims it replays list
    And a type or activation longer than eight bytes, such as qwen3_moe or gelu_pytorch_tanh, has no word to ask with, so it is never taken for a listed one

  @KN-20 @build
  Scenario: A MatMulNBits weight and scale length is the one its rows, columns and block size imply, and its blocks are the fewest that cover a row
    Given the MatMulNBits length model in app/src/Kernel/Nbits.lex.tex and its proofs in app/src/Proofs/Nbits.lex.tex
    When the Lean kernel checks nbits_shaped_decides, nbits_block_bounds, nbits_blocks_fewest_16, nbits_blocks_fewest_32, nbits_blocks_fewest_64, nbits_blocks_fewest_128 and nbits_blocks_fewest_256 during lexlean verify in the gate
    Then a shape is accepted exactly when rows and columns are between one and 16,777,215 and the block size is 16, 32, 64, 128 or 256, and the blocks of a row are the fewest that cover its columns
    And the answer to decision 20 is rows times blocks times the bytes of one block, which are half the block size for the 4-bit codes, 4 for f32 scales and 2 for f16 scales, or bad shape
    And the compiled guest answers bad shape for a block size it does not take, and invalid request for a short request, as the claims it replays list

  @KN-21 @build
  Scenario: The precision chosen is the first offered one in the stated order that fits the budget, and none is chosen exactly when no offered one fits
    Given the precision model in app/src/Kernel/Precision.lex.tex and its proofs in app/src/Proofs/Precision.lex.tex
    When the Lean kernel checks precision_fits_decides, precision_first, precision_second, precision_third, precision_none and precision_budget_monotone during lexlean verify in the gate
    Then a precision fits exactly when it is offered and its size is at most the budget
    And q4f16 is chosen exactly when it fits, q4 exactly when q4f16 does not and q4 does, fp16 exactly when neither does and fp16 does, and none exactly when none fits
    And a wider budget never moves the choice to a later precision
    And the answer to decision 21 is the precision of that same precisionCode
    And the guest the app recipe builds answers none fits for a record that offers none of q4f16, q4 and fp16, as one with only q8, int8 or bnb4 files does, as the claims it replays list

  @KN-22 @build
  Scenario: The device is WebGPU exactly when the adapter can hold the model, the CPU exactly when it cannot and the model is within the CPU ceiling, and otherwise the model is refused
    Given the device model in app/src/Kernel/Device.lex.tex and its proofs in app/src/Proofs/Device.lex.tex
    When the Lean kernel checks device_webgpu_decides, device_cpu_decides and device_refused_decides during lexlean verify in the gate
    Then WebGPU is answered exactly when gpuUsable holds
    And the CPU is answered exactly when gpuUsable does not hold and the model is at most the CPU ceiling
    And the model is refused exactly when gpuUsable does not hold and the model is above the CPU ceiling
    And the answer to decision 22 is webgpu, cpu or refused: too large for cpu by that same deviceCode
    And the compiled guest answers refused: too large for cpu for a model over the CPU ceiling with no adapter, and invalid request for a short request, as the claims it replays list

  @KN-23 @build
  Scenario: A span in a model stored as several files is accepted exactly when its file is one the model declares, it follows the previous span, and it ends inside that file
    Given the file span model in app/src/Kernel/Chunks.lex.tex and its proofs in app/src/Proofs/Chunks.lex.tex
    When the Lean kernel checks chunk_declared_decides, chunk_inside_decides and chunk_spans_disjoint during lexlean verify in the gate
    Then a file is declared exactly when the model declares at most 100 data files and the file's index is at most that count
    And a span is inside exactly when it starts at or after the previous span's end and ends within the file, and two spans accepted in order do not overlap
    And the answer to decision 23 is undeclared file, or accept or reject by that same chunkInside
    And the compiled guest answers reject for a span past the end of the file, undeclared file for a file beyond those declared, and invalid request for a short request, as the claims it replays list

  @KN-24 @build
  Scenario: The file named for a task, precision and part is the one the export convention gives, and a part beyond the declared count is refused
    Given the source model in app/src/Kernel/Source.lex.tex and its proofs in app/src/Proofs/Source.lex.tex
    When the Lean kernel checks source_named_decides, source_undeclared_decides and source_task_decides during lexlean verify in the gate
    Then a file is named exactly when the task is text generation, the precision is one of the four listed, at most 100 data files are declared and the part is at most that count
    And a part beyond the declared count is answered undeclared file
    And the answer to decision 24 is the graph file onnx/model, the precision's suffix and .onnx for part 0, that name with _data for part 1, and with _data_ and the part less one after it
    And the compiled guest answers undeclared file, too many files, unsupported precision, unsupported task, and invalid request for a short request, as the claims it replays list

  @KN-25 @build
  Scenario: Generation stops exactly when the token is one of the stop ids of the model or the budget is spent, and a stop id is reported before the budget
    Given the stop model in app/src/Kernel/Stop.lex.tex and its proofs in app/src/Proofs/Stop.lex.tex
    When the Lean kernel checks stop_differs_decides, stop_none_from_decides and stop_spent_decides during lexlean verify in the gate
    Then no stop id is met exactly when every listed id differs from the token, by induction over the list
    And the budget is spent exactly when the tokens generated are at least the budget
    And the answer to decision 25 is stop: end token when a listed id is the token, otherwise stop: budget when the budget is spent, otherwise continue
    And the compiled guest answers stop: end token, stop: budget, and invalid request for more stop ids than a request carries, as the claims it replays list

  @KN-26 @build
  Scenario: A cached block is evicted exactly when it is not pinned and space is still short, and does not fit is answered exactly when no candidate remains and space is still short
    Given the eviction model in app/src/Kernel/Evict.lex.tex and its proofs in app/src/Proofs/Evict.lex.tex
    When the Lean kernel checks evict_short_decides, evict_decides, evict_does_not_fit_decides and evict_enough_decides during lexlean verify in the gate
    Then evict is answered exactly when the block is not pinned, a candidate remains and the space free and freed is short of what is needed
    And does not fit is answered exactly when no candidate remains and space is still short, and enough exactly when it is not short
    And the answer to decision 26 is enough, evict, keep or does not fit by that same evictCode
    And the compiled guest answers keep for a pinned block, does not fit when no candidate is left, and invalid request for a short request, as the claims it replays list

  @KN-27 @build
  Scenario: A computed prefix is reused exactly when its address equals the one asked for and it is shorter than the prompt
    Given the reuse model in app/src/Kernel/Reuse.lex.tex and its proofs in app/src/Proofs/Reuse.lex.tex
    When the Lean kernel checks reuse_shorter_decides and reusable_decides during lexlean verify in the gate
    Then a held prefix is reusable exactly when its label equals the label asked for, it holds at least one position and it is shorter than the prompt
    And the answer to decision 27 is reuse or recompute by that same reusable, over the labels at bytes 1 and 33
    And the compiled guest answers recompute for a different label or a prefix as long as the prompt, and invalid request for a short request, as the claims it replays list

  @KN-28 @build
  Scenario: A model is ready exactly when the addresses admitted are the ones its manifest lists, every listed tensor is admitted, and it lists at least one
    Given the manifest model in app/src/Kernel/Manifest.lex.tex and its proofs in app/src/Proofs/Manifest.lex.tex
    When the Lean kernel checks manifest_complete_decides during lexlean verify in the gate
    Then a manifest is complete exactly when it lists at least one tensor and the tensors admitted are as many as it lists
    And the answer to decision 28 is refused when the label of the addresses admitted differs from the one the manifest gives, by the sameLabel of decision 5, and otherwise ready or incomplete by that same manifestComplete
    And the compiled guest answers incomplete when a tensor is not yet admitted, refused for a different label, and invalid request for a short request, as the claims it replays list

  @KN-29 @build
  Scenario: An exact sum is accepted exactly when the activation, weight and group bits together are no wider than the accumulator, and a wider accumulator or a shorter group never loses it
    Given the exact model in app/src/Kernel/Exact.lex.tex and its proofs in app/src/Proofs/Exact.lex.tex
    When the Lean kernel checks exact_fits_decides, exact_fits_wider and exact_fits_shorter during lexlean verify in the gate
    Then an accumulator is exact exactly when the activation and weight bits are at least one and the activation, weight and group bits sum to no more than the accumulator bits
    And the answer to decision 29 is exact or may overflow by that same exactFits, over the bit widths at bytes 1 to 4
    And the compiled guest answers may overflow when the bits exceed the accumulator, and invalid request for a short request, as the claims it replays list

  @KN-30 @build
  Scenario: A run is reproducible everywhere exactly when its products and every other stage are exact, on the same hardware exactly when it is not and its float reductions keep a fixed order, and otherwise not at all
    Given the determinism model in app/src/Kernel/Determinism.lex.tex and its proofs in app/src/Proofs/Determinism.lex.tex
    When the Lean kernel checks class_everywhere_decides, class_same_hardware_decides, class_none_decides and comparable_decides during lexlean verify in the gate
    Then the class is everywhere exactly when products and every other stage are exact, same hardware exactly when it is not and the float reductions keep a fixed order, and none otherwise
    And the answer to decision 30 is everywhere, same hardware or none by that same classCode, and a run is comparable exactly when its class is everywhere or it is same hardware on the same adapter
    And the compiled guest answers none for a run neither exact nor fixed in order, and invalid request for a short request, as the claims it replays list

  @KN-31 @build
  Scenario: A receipt is confirmed exactly when its model is ready, the run is comparable and the replayed output has the label it claims, a mismatch exactly when only the output differs, and otherwise not comparable
    Given the receipt model in app/src/Kernel/Receipt.lex.tex and its proofs in app/src/Proofs/Receipt.lex.tex
    When the Lean kernel checks receipt_confirmed_decides, receipt_mismatch_decides and receipt_not_comparable_decides during lexlean verify in the gate
    Then a receipt is confirmed exactly when decision 28 found its model ready, the run is comparable by decision 30 and the output label equals its replay by the sameLabel of decision 5
    And the answer to decision 31 is confirmed, mismatch or not comparable by that same receiptCode, over the labels at bytes 1 and 33
    And the compiled guest answers mismatch for a different replayed output, not comparable for a model not ready, and invalid request for a short request, as the claims it replays list

  @KN-32 @build
  Scenario: A probe of a past answer replays exactly when its layer, position and component lie within the run and the run is comparable, approximately when they lie within it and the run is not, and is otherwise out of range
    Given the probe model in app/src/Kernel/Probe.lex.tex and its proofs in app/src/Proofs/Probe.lex.tex
    When the Lean kernel checks probe_exact_decides, probe_approximate_decides and probe_out_of_range_decides during lexlean verify in the gate
    Then a probe replays exactly when its layer, position and component are each below their counts and the run is comparable by decision 30
    And the answer to decision 32 is exact replay, approximate replay or out of range by that same probeCode
    And the compiled guest answers approximate replay for a run comparable on no hardware, out of range for a layer past the last, and invalid request for a short request, as the claims it replays list

  @KN-33 @build
  Scenario: A computed prefix is shared exactly when decision 27 reuses it and it was computed on this device or in a run that is comparable
    Given the share model in app/src/Kernel/Share.lex.tex and its proofs in app/src/Proofs/Share.lex.tex
    When the Lean kernel checks shareable_decides during lexlean verify in the gate
    Then a held prefix is shared exactly when decision 27 finds it reusable and it was computed on this device or the run is comparable by decision 30
    And the answer to decision 33 is reuse or recompute by that same shareable, over the labels at bytes 1 and 33
    And the compiled guest answers recompute for a borrowed prefix from a run that is not comparable, and invalid request for a short request, as the claims it replays list

  @KN-34 @build
  Scenario: One 32-wide block of signed 4-bit weight codes times int8 activations is confirmed exact exactly when the claimed sum, offset by 32768, equals the sum the kernel recomputes from the block, and differs otherwise
    Given the block check model in app/src/Kernel/Block.lex.tex and its proofs in app/src/Proofs/Block.lex.tex
    When the Lean kernel checks accepts_decides, parts_cover_every_product and the four sign theorems during lexlean verify in the gate
    Then every product of the block falls in exactly one of the positive and negative parts, by the signs of its weight code and its activation
    And the answer to decision 34 is exact when the claim at byte 49 plus the negative part equals the positive part plus 32768, differs otherwise, and invalid request for any length but 53

  @KN-35 @build
  Scenario: A content label is admitted as an address exactly when its first seven bytes are blake3:, and any other axis, sha256: among them, is refused as not blake3
    Given the address model in app/src/Kernel/Address.lex.tex and its proofs in app/src/Proofs/Address.lex.tex
    When the Lean kernel checks address_blake3_decides and address_sha256_refused during lexlean verify in the gate
    Then a label's seven-byte prefix is admitted exactly when it is blake3:
    And the answer to decision 35 is blake3 for that prefix, not blake3 for sha256: or any other, and invalid request for any length but 8
    And the compiled guest answers not blake3 for another address prefix, and invalid request for a short request, as the claims it replays list

  @KN-36 @build
  Scenario: A run may start exactly when its products and every other stage are exact, which is decision 30's class everywhere, and a run with a floating-point stage is refused whatever the order of its reductions
    Given the integer-run model in app/src/Kernel/Integer.lex.tex, decision 30's class in app/src/Kernel/Determinism.lex.tex, and the proofs in app/src/Proofs/Integer.lex.tex
    When the Lean kernel checks integer_run_decides, integer_run_is_everywhere and integer_run_refuses_fixed_order_floats during lexlean verify in the gate
    Then a run is admitted exactly when its products and every other stage are exact, which is decision 30's class everywhere for any order of reductions
    And the answer to decision 36 is integer for such a run, refused: not integer for a run with a floating-point stage, and invalid request for any length but 3 or a field above 1
    And the compiled guest answers refused: not integer when the rest is not exact, and invalid request for a short request, as the claims it replays list

  @KN-37 @build
  Scenario: One group's sum times its IEEE half scale is confirmed exact exactly when the claimed sign and magnitude, in units of 2^-24, equal the product the kernel recomputes from the half's exponent and fraction, a zero product is never negative, and a scale that is an infinity or a NaN is answered not finite
    Given a request of the tag 37, a group sum plus 32768 in four bytes, an IEEE half in two, a sign byte and a magnitude in eight
    When the kernel reads the half as its fraction when its exponent field is zero and as 1024 plus its fraction times 2 to the field less one otherwise, and multiplies the sum's magnitude by it
    Then the answer is exact exactly when the magnitude is that product and the sign is 1 just when the product is nonzero and the two signs differ
    And a zero product is never negative, a half whose exponent field is 31 is answered not finite, and a request of another length is answered invalid request
    And the theorems of Proofs.Scale state each of these and are pinned with their axioms

  @KN-38 @build
  Scenario: A stored q4 byte, IEEE half, bfloat16 or binary32 is read into integer fields, its two nibbles or its sign, exponent and fraction, that encode back to exactly the stored bits, and fields within their widths read back unchanged
    Given the codec model in app/src/Kernel/Codec.lex.tex and its proofs in app/src/Proofs/Codec.lex.tex
    When the Lean kernel checks codec_round_trip, codec_fields_fit and the four codec_reads_back theorems during lexlean verify in the gate
    Then every stored value narrower than its format encodes back from its fields to exactly the stored bits
    And every field lies within its width, and fields within their widths read back unchanged from their encoding
    And the answer to decision 38 is the fields in decimal, and invalid request for an unknown format or a value wider than it
    And the compiled guest answers invalid request, its only refusal, for a stored value too wide for its format and for a short request, as the claims it replays list

  @KN-39 @build
  Scenario: A step that narrows a value, exp, reciprocal square root, sine and cosine, SiLU, GELU or requantising, is accepted exactly when its input is at most 16 bits so its table is finite, its output is 1 to 32 bits, and its certified error is within its declared bound
    Given the narrowing model in app/src/Kernel/Narrow.lex.tex and its proofs in app/src/Proofs/Narrow.lex.tex
    When the Lean kernel checks narrow_accepted_decides during lexlean verify in the gate
    Then a narrowing is accepted exactly when its step is known, its input is 1 to 16 bits, its output 1 to 32 bits, and its certified error at most its declared bound
    And the answer to decision 39 is accept or refuse, and invalid request for an unknown step or any length but 12
    And the compiled guest answers refuse when the certified bound exceeds the bound, and invalid request for a short request, as the claims it replays list

  @KN-40 @build
  Scenario: One link of a row's exact recombination is confirmed exactly when the partial before it plus its up to six terms, each a unit sum times a scale mantissa times a power of two, signed, equals the claimed partial after it; a link whose numbers could pass 64 bits is too wide, and two confirmed links compose, so a chain of them confirms the plain sum
    Given the row model in app/src/Kernel/Rows.lex.tex and its proofs in app/src/Proofs/Rows.lex.tex
    When the Lean kernel checks rows_accepts_decides, rows_part_splits, rows_part_one_side, rows_links_compose and rows_one_claim during lexlean verify in the gate
    Then a link is exact exactly when its positive parts plus the claim's negative part equal its negative parts plus the claim's positive part
    And two exact links compose into one, so a chain of links confirms the plain sum of every term in it
    And the answer to decision 40 is exact, differs, too wide when a partial reaches 2^62 or a term could reach 2^58, and invalid request for a sign above 1 or any length but 79
    And the compiled guest answers differs for a wrong sum, too wide for a value past its range, and invalid request for a short request, as the claims it replays list

  @KN-41 @build
  Scenario: Up to five inputs of one group are confirmed put on sixteen-bit codes exactly when the group's power of two is the largest that keeps its largest input within 32767, and each code is its input at that power rounded to the nearest, ties to even, so within half a step of it; an input far below the step is code zero
    Given the requantising model in app/src/Kernel/Requant.lex.tex and its proofs in app/src/Proofs/Requant.lex.tex
    When the Lean kernel checks rq_down_witness, rq_down_half_step, rq_down_tie_even, rq_down_one_code, rq_up_exact, rq_largest_down_decides and rq_largest_up_decides
    Then a code below the step is within half a step of its input, a tie gives an even code, and at most one code is accepted for an input and its quotient
    And a power is accepted for the group only when its largest input is within 32767 at it and past 32767 at the next power
    And the answer to decision 41 is exact, differs, not the largest power, and invalid request for a direction or odd bit above 1 or any length but 62
    And the compiled guest answers differs for a wrong code, not the largest power for a wrong scale, and invalid request for a short request, as the claims it replays list

  @KN-42 @build
  Scenario: A claimed binary32 is confirmed exact exactly when it is the bits the kernel rounds magnitude times 2 to the exponent to: the nearest, ties to even, from the leading bit, 24 bits or fewer below the normal range, infinity past the largest finite value, and zero for a zero magnitude
    Given a request of the tag 42, a sign byte, a magnitude in eight bytes, an exponent plus 32768 in two and claimed binary32 bits in four
    When the kernel finds the magnitude's leading bit, keeps 24 bits from it or fewer below 2^-126, and reads the guard bit and whether any bit below it is set
    Then the answer is exact exactly when the claim is those bits rounded to the nearest, ties to even, infinity past the largest finite value, and zero for a zero magnitude
    And no power of two the kernel forms reaches 2^64, so a shift of 64 or more is its own case
    And the theorems of Proofs.Round state these and are pinned with their axioms

  @KN-43 @build
  Scenario: A claimed integer square root of a value below 2^62 is confirmed exactly when its square is at most the value and the next square is above it, so a norm divides by the value's one floor root
    Given the root model in app/src/Kernel/Root.lex.tex and its proofs in app/src/Proofs/Root.lex.tex
    When the Lean kernel checks root_ok_decides during lexlean verify in the gate
    Then a root is accepted exactly when its square is at most the value and the value is below the square of the root plus one, so the accepted root is the floor square root
    And the answer to decision 43 is exact or differs, and invalid request for any length but 13, a value of 2^62 or more or a root of 2^31 or more, so no number it computes passes 64 bits
    And the compiled guest answers differs for a wrong root, and invalid request for a short request, as the claims it replays list

  @KN-44 @build
  Scenario: A claimed quotient of a value below 2^62 by a divisor below 2^31, rounded half to even to a code of at most 32767, is confirmed exactly when it passes KN-41's rounding rule with the divisor as the step, so a norm and a softmax divide by one rule
    Given the division model in app/src/Kernel/Divide.lex.tex and its proofs in app/src/Proofs/Divide.lex.tex
    When the Lean kernel checks divide_is_requant_rule during lexlean verify in the gate
    Then a quotient is accepted exactly when KN-41's rqDownOk accepts it with the divisor as the step and the quotient witness times the divisor as the product
    And so its code is within half a divisor of the value, a tie gives the even code, and one witness has at most one code
    And the answer to decision 44 is exact or differs, and invalid request for any length but 20, a value of 2^62 or more, a divisor of 0 or 2^31 or more, a half witness of 2^30 or more or an odd bit above 1, so no number it computes passes 64 bits
    And the compiled guest answers differs for a quotient not rounded half to even, and invalid request for a short request, as the claims it replays list

  @KN-45 @build
  Scenario: The engine session is a pure step over open, admit a page, prompt chunk, generate and close, ready to be the guest's root in the session world: a page not named by BLAKE3 fails the session, the session is ready only when the page admitted is the manifest's last, prompt chunks compose, a generate request with a floating-point stage fails the session, the position never passes the capacity, and an ended session stays ended
    Given the engine session in app/src/Engine/Session.lex.tex, built on decisions 35 and 36, and its proofs in app/src/Proofs/Session.lex.tex
    When the Lean kernel checks the six session theorems during lexlean verify in the gate
    Then admitting a page whose address is not blake3: fails the session, and admitting any page but the manifest's last leaves it not ready
    And two prompt chunks move the position as one chunk of their combined length, and the position stays within the capacity
    And a generate request whose products or other stages are not exact fails the session, and an ended or failed session does not change

  @KN-46 @build
  Scenario: A model's chat template is one the engine defines exactly when the BLAKE3 of its text is Qwen2.5-1.5B-Instruct's, Qwen3-0.6B's or Llama 3.2 1B Instruct's, as their exports carry them at the hub's pinned revisions; decision 45 answers qwen2.5, qwen3 or llama3.2 for those three and refuses any other template by name, before anything is rendered with it
    Given the template model in app/src/Kernel/Template.lex.tex and its proofs in app/src/Proofs/Template.lex.tex
    When the Lean kernel checks template_qwen25_decides, template_qwen3_decides, template_llama32_decides and template_code_bounded during lexlean verify in the gate
    Then a template is named a family exactly when the four 8-byte words of its BLAKE3 are that family's, and no other code is given
    And the app recipe replays decision 45 in the guest for the three templates, a template of the gate's own and a request of the wrong length
    And the engine page asks decision 45 for the template its model's tokenizer_config.json carries, and stops by name on any other

  @KN-47 @build
  Scenario: The kernel renders a conversation of up to eight system, user and assistant turns as Qwen2.5's, Qwen3's or Llama 3.2's chat template renders it, by its own definition (decision 46): Qwen2.5's default system line, Qwen3's empty thinking block when thinking is off and its trailing assistant turn, Llama 3.2's date line and Python's whitespace trim; a Qwen3 assistant turn carrying </think> reasoning, a role past assistant and a request of the wrong length are refused by name
    Given the chat model in app/src/Kernel/Chat.lex.tex and its proofs in app/src/Proofs/Chat.lex.tex
    When the Lean kernel checks the whitespace, role and family theorems during lexlean verify in the gate
    Then the trim strips exactly Python's whitespace below 33, only the three roles and the three families are rendered
    And the app recipe replays decision 46 in the guest for every recorded case that fits one request, each answered with the text transformers renders

  @KN-50 @build
  Scenario: A claimed binary32 or whole number for a config number written in decimal is confirmed exactly when it is the one the text names: the nearest binary32, ties to even, subnormals included, reached by long division on 64-bit words and Kernel.Round, or the whole number exactly; text that is not a decimal, past the range or not whole is refused by name
    Given a request of the tag 49, a mode byte (0 for binary32, 1 for a whole number), a claim in eight bytes and a decimal's text in at most forty
    When the kernel reads the digits, the fraction and the exponent, feeds the mantissa's bits through four long divisions by at most 10^18 each, chained bit by bit, until 53 quotient bits stand, and rounds them with any remainder as the bit below by Kernel.Round
    Then the answer is exact exactly when the claim is the nearest binary32, ties to even, subnormals included, or the whole number the text names
    And text that is not a decimal is answered not a decimal, a value past 2^63 or more than 72 places below the point out of range, and a fraction asked for as a whole number not whole
    And no number the kernel forms reaches 2^64, and the theorems of Proofs.Config state the long division's steps and are pinned with their axioms

  @KN-51 @build
  Scenario: A cache entry, an f16, is confirmed to agree with a reference rotary value in units of 2^-30 exactly when the f16 read exactly as an integer times a power of two lies within the tolerance of it, compared in integers; an infinity or a NaN is answered not finite
    Given a request of the tag 50, an f16 in two bytes, a reference's sign and magnitude in units of 2^-30, and a tolerance, each at most 2^30
    When the kernel reads the f16 exactly through Kernel.Scale and compares it with the reference in integers
    Then the answer is agrees exactly when the two lie within the tolerance, and disagrees otherwise
    And an infinity or a NaN is answered not finite, and the theorems of Proofs.Rotary state the distance and are pinned with their axioms

  @KN-52 @build
  Scenario: An operator of an encoder graph is supported exactly when its name is on the encoder style's closed list, read from Xenova's q4f16 and q4 exports of all-MiniLM-L6-v2 and distilbert-base-uncased-finetuned-sst-2-english
    Given the operator model in app/src/Kernel/Opnames.lex.tex and its proofs in app/src/Proofs/Opnames.lex.tex
    When the kernel's tests read opnameEncoder and opnameListed, and the Lean kernel checks opname_is_decides during lexlean verify in the gate
    Then style 2 asks the encoder list of 25 names, each the bytes of a name the four graphs use, and no style past 2 lists any name
    And the compiled guest answers supported for Erf and Gemm in an encoder graph, unsupported operator for Erf in a decomposed graph and for GroupQueryAttention in an encoder graph, and invalid request for style 3, as the claims it replays list

  @KN-53 @build
  Scenario: Decision 24 names the files of feature extraction and text classification as it names those of text generation, and refuses any other task
    Given the source model in app/src/Kernel/Source.lex.tex and its proofs in app/src/Proofs/Source.lex.tex
    When the Lean kernel checks source_named_decides and source_task_decides during lexlean verify in the gate
    Then tasks 0, 1 and 2 are named alike and a task of 3 or more is answered unsupported task
    And the compiled guest answers onnx/model_q4f16.onnx for feature extraction and onnx/model_q4.onnx for text classification, as the claims it replays list

  @KN-55 @build
  Scenario: The greedy token is defined in LexLean, not Rust or JavaScript: it is the index of the largest logit, each logit a binary32 bit pattern ordered by sign and magnitude so that both zeros tie, and Lean proves for every list of logits that its key is the largest key, that no logit's key is above it, and that it is an index of the list
    Given the greedy stage in app/src/Engine/Stage/Greedy.lex.tex and its proofs in app/src/Proofs/StageGreedy.lex.tex
    When the Lean kernel checks greedy_key_is_max, exceed_zero_decides, none_above_greedy and greedy_in_range during lexlean verify in the gate
    Then the key of the token bestIn picks from logits 0 to last is maxKey of those logits
    And the summed excess of those logits over a bound is zero exactly when maxKey is at most the bound, so no logit's key is above the picked token's
    And the picked token is at most last, an index of the logits

  @KN-70 @build
  Scenario: A transformers.js pipeline call is answered the engine device it runs on, auto, webgpu or cpu, exactly when its task, device, dtype and generation options are ones the engine honours: webgpu and gpu name WebGPU, wasm and cpu name the integer CPU engine, q4f16, q4 and auto are the dtypes, decoding is greedy; any other task, device or dtype, sampling, beam search or a repetition penalty is refused by name
    Given a request of the tag 70 carrying a task, a device, a dtype, whether to sample, a beam count and whether the repetition penalty is one, each in one byte, as transformers.js names them
    When the kernel reads each code through Kernel.Call
    Then the answer is auto, webgpu or cpu exactly when the task is one of the three, the device one of auto, webgpu, gpu, wasm and cpu, the dtype one of auto, q4f16 and q4, decoding greedy with one beam and no penalty
    And webgpu and gpu answer webgpu, wasm and cpu answer cpu, and any other task, device or dtype, sampling, beam search or a repetition penalty is refused by name
    And the theorems of Proofs.Call state it and are pinned with their axioms

  @KN-49 @build
  Scenario: Decision 48 answers a GPU kernel's WGSL text in pieces of 256 bytes, printed in the guest from the kernel's byte code, and only for kernels whose text Lean checks equal to the model printer's: q4 group sums at zero point 8 for rows of 128, 256, 1024, 1536, 2048, 3072, 8192 or 8960 codes, the exponent table kernel, and the q4 product's activation quantiser, row accumulator and row rounding; any other kernel, width, zero point or request length answers invalid request
    Given the byte-code printer in app/src/Engine/Code.lex.tex, decision 48 in app/src/Kernel/Render.lex.tex and its proofs in app/src/Proofs/GpuCode.lex.tex
    When the Lean kernel checks the twelve printed-text theorems during lexlean verify in the gate
    Then the guest's text for each listed kernel is byte for byte the text renderKernel prints from the kernel's tree in app/src/Engine/Gpu.lex.tex
    And the app recipe replays every piece of the 128-code q4 kernel, of the exponent kernel and of the three q4 product kernels through the compiled guest, the empty piece past each end, and the refused requests

  @KN-60 @build
  Scenario: A file streams into the guest in chunks of any size, from 0 to 6444 bytes (a request of 8 KiB), and the guest hashes it itself: decision 54 folds one chunk into a BLAKE3 state carried in the request as lowercase hex and answers the next state, or the file's BLAKE3 on the last chunk; the state after two chunks is the state after them joined, for every state and every two lists of bytes, and the guest reads its chunk as that fold; the digest is BLAKE3's on the official vectors; a request whose length is not its count's, whose flags pass 3 or whose carried state is not lowercase hex answers invalid request
    Given BLAKE3's compression in app/src/Engine/Blake3.lex.tex, the hasher as one step per byte in app/src/Engine/Stream.lex.tex, decision 54 in app/src/Kernel/Stream.lex.tex and its proofs in app/src/Proofs/Stream.lex.tex
    When the Lean kernel checks stream_cut, stream_reads_its_chunk and the official vectors of 0, 1, 64, 65 and 1025 bytes during lexlean verify in the gate
    Then feeding two chunks one after the other gives the state that feeding them joined gives, and the guest's loop over a chunk is that fold
    And the app recipe replays through the compiled guest the empty and one-byte official hashes, 1025 bytes in one call and in two calls of 1000 and 25 with the state carried, each equal to the official hash, and three refused requests

  @KN-56 @build
  Scenario: The base-two exponent of softmax is defined in LexLean, not Rust: exp2Neg reads one of 256 entries, each certified as the integer nearest 2^(30 - j/256) by (2T - 1)^256 < 2^(7936 - j) < (2T + 1)^256, and shifts it right by d/256 rounding half to even; Lean checks the certificate for all 256 entries and, for every d below 8704, that the output is within half a step of the entry over 2^(d/256), a tie even
    Given the stage in app/src/Engine/Stage/Exp2.lex.tex and its proofs in app/src/Proofs/StageExp2.lex.tex, StageExp2Mid.lex.tex and StageExp2High.lex.tex
    When the Lean kernel evaluates table_certified and rounded_at_shift_0 to rounded_at_shift_33 during lexlean verify in the gate
    Then each of the 256 entries T at fraction j satisfies (2T - 1)^256 < 2^(7936 - j) < (2T + 1)^256
    And for every shift s from 0 to 33 and every fraction, twice the distance between the output times 2^s and the entry is at most 2^s, and an exact tie gives an even output

  @KN-72 @build
  Scenario: Every product and limb sum an integer stage reasons about is a LexLean function with proved laws, since lexlean 0.3.0 can prove nothing about prim multiply of two variables: mulB, shift-and-add over a list of steps, splits into its low and high halves, is additive and scales in its multiplicand, and the 64-bit product of two words built from four 16-bit partial products equals mulB over 32 steps as two 32-bit limbs, each below 2^32, each partial at most 65535^2; add-with-carry over little-endian 32-bit limbs gives the sum of the two values and the carry in, the carry out at the weight of the limbs, and limbs below 2^32; that mulB equals the native multiply in exported code is trusted, not proved
    Given the word functions in app/src/Engine/Word.lex.tex and their proofs in app/src/Proofs/Word.lex.tex
    When the Lean kernel checks the 57 word theorems during lexlean verify in the gate
    Then mul_splits, mul_left_additive, mul_left_scale and low_reads_low hold for every list of steps and every operand
    And product_from_halves and product_as_limbs hold for every two numbers, and low_limb_is_word, high_limb_is_word and the half-product bounds bound the limbs
    And limbs_add_with_carry, carry_weight_is_final_carry and added_limbs_are_words hold for every two lists of limbs and every carry

  @KN-57 @build
  Scenario: The q4 group sum is defined in LexLean, not Rust: output k of Engine.Stage.Q4Sum::q4SumRun is the 32-term sum of each signed 4-bit weight code less 8 times the signed 16-bit activation code, written as a two's complement word; Lean proves, for every input, that the word plus the negative terms equals the positive terms plus 2^32 when the sum is negative, that the word is below 2^31 exactly when the sum is not negative, and that each side is at most 2^24, over the shipped stage, and that its one product, the native multiply, equals Engine.Word::mulB for every multiplier up to 8
    Given the stage in app/src/Engine/Stage/Q4Sum.lex.tex and its proofs in app/src/Proofs/StageQ4Sum.lex.tex, which are about the stage itself
    When lexlean verify checks Proofs.StageQ4Sum in the gate
    Then group_sum_value and group_sum_sign hold for every activation list, weight list, unit count and output index
    And pos_sum_32 and neg_sum_32 bound each side by 2^24
    And times_exact proves the stage's native times equals Engine.Word::mulB over four bits for every multiplier up to 8

  @KN-58 @build
  Scenario: The product of a group sum and its IEEE half scale is defined in LexLean, not Rust: Engine.Stage.HalfScale::halfScaleRun writes, per group, a sign word, the product of the sum's magnitude and the half's significand as two little-endian limbs, and the offset max(exponent, 1) - 1 at which that product stands in units of 2^-24, multiplying by Engine.Word::mulB; Lean proves, for every input, that the product is below 2^35 and its high limb below 8 whenever the sum's magnitude is at most 2^24, that the offset is at most 30, that the product shifted by its offset is below 2^64, and that a zero product is never negative
    Given the stage in app/src/Engine/Stage/HalfScale.lex.tex and its proofs in app/src/Proofs/StageHalfScale.lex.tex, which are about the stage itself
    When lexlean verify checks Proofs.StageHalfScale in the gate
    Then product_bound holds for every group sum word and every half: the product is below 2^35 unless the sum's magnitude is above 2^24
    And product_high_below_eight and offset_bound bound the high limb by 8 and the offset by 30
    And size_bound bounds the product shifted by its offset by 2^64 under the same condition
    And scaled_zero_is_not_negative holds for every input

  @KN-80 @build
  Scenario: Decision 80 answers sealed exactly when a 32-byte BLAKE3 address, read as eight 4-byte words, is the engine address the model seals, not the sealed engine for any other address, one flipped byte among them, and invalid request for any length but 33
    Given the seal model in app/src/Kernel/Seal.lex.tex, whose eight words are the engine address `just engine` checks, and its proofs in app/src/Proofs/Seal.lex.tex
    When the Lean kernel checks seal_decides and seal_refuses_another_first_word during lexlean verify in the gate
    Then an address is sealed exactly when each of its eight big-endian 4-byte words is the model's word at that place
    And the answer to decision 80 is sealed for the sealed address, not the sealed engine for any other, and invalid request for any length but 33
    And the compiled guest answers sealed for the sealed address, not the sealed engine for it with one bit of its first byte flipped, and invalid request for a short request, as the claims it replays list

  @KN-71 @build
  Scenario: Tokens leave the guest one per step: decision 71 folds a step's logits, binary32 bit patterns streamed in chunks of up to 2037, into a greedy pick carried in the request as hex, and on the last chunk answers the picked token and the next position, or context full when the position is at capacity; feeding two chunks one after the other gives the pick that feeding them joined gives, the guest reads its chunk as that fold, the picked logit's key is the largest key the fold has seen (KN-55's order), and on fixed lists the pick is KN-55's greedy token; a request whose length is not its count's, whose flags pass 3, whose carried state is not lowercase hex, or a last chunk with no logits seen, answers invalid request
    Given the pick in app/src/Engine/Step.lex.tex over KN-55's key in app/src/Engine/Stage/Greedy.lex.tex, decision 71 in app/src/Kernel/Step.lex.tex and its proofs in app/src/Proofs/Step.lex.tex
    When the Lean kernel checks step_cut, step_reads_its_chunk, picked_key_is_max, fresh_takes_first and five pick_is_greedy fixtures during lexlean verify in the gate
    Then two chunks fed one after the other give the pick the two joined give, and the guest's loop over a chunk is that fold
    And the picked logit's key is the largest key seen, and on the fixtures the pick is KN-55's greedy token, the first of equal keys included
    And the app recipe replays through the compiled guest a step in one call and in two calls, a tie, the capacity limit and five refused requests

  @KN-59 @build
  Scenario: The row register is defined in LexLean, not Rust: Engine.Stage.RowSum::rowSumRun places each group's product from KN-58 at bit offset + 168 - e, where e is the group's signed activation power, in a 384-bit two's complement register of twelve words whose bit 0 weighs 2^-192, adding it or, for a negative group, its complement plus one, column by column with one carry; Lean proves, for every input, that each row's twelve output words have the value Engine.Stage.Accumulate::rowTotal, the sum of the row's signed terms modulo 2^384, that run emits exactly those words row after row, that each column sum over n groups is at most n(2^32 - 1), and that adding a term, or its complement with carry one, into a register of words gives the register plus the term, or plus 2^384 minus it
    Given the stage in app/src/Engine/Stage/RowSum.lex.tex and its proofs in app/src/Proofs/StageRowSum.lex.tex, which are about the stage itself
    When lexlean verify checks Proofs.StageRowSum in the gate
    Then row_is_signed_total holds for every input: a row's twelve words have the value rowTotal
    And run_row and run_starts_at_row_zero show run emits exactly those twelve words for each row in turn
    And column_bound and negatives_bound hold for every input, so a row's running total stays below 2^64 for fewer than 2^31 groups
    And add_exact, complement_twelve and subtract_exact hold for every register and term

  @KN-81 @build
  Scenario: Softmax over a row of scores is defined in LexLean, not Rust: Engine.Stage.Softmax::softmaxRun reads each score as a signed 64-bit value in two little-endian words, weights it by exp2Neg (KN-56) of the largest score less its own, and writes each weight times 2^30 over the exact sum of the weights, rounded half to even; Lean proves, for every row, that no score is above the largest, that each weight is exp2Neg's, and that a non-empty row's sum is at least 2^30, and evaluates the stage equal to crates/exact's softmax_exp2 on nine rows, which the kernel test replays against the Rust
    Given the stage in app/src/Engine/Stage/Softmax.lex.tex and its proofs in app/src/Proofs/StageSoftmax.lex.tex, which are about the stage itself
    When lexlean verify checks Proofs.StageSoftmax in the gate
    Then no_key_above_top holds for every row: the truncated excess of every score over the largest sums to 0
    And weight_is_exp2 holds for every distance, and total_at_least bounds a non-empty row's sum of weights by 2^30 from below
    And softmax_row_0 to softmax_row_7 evaluate the stage on nine rows, and kernel_kn_81 replays each row through crates/exact's softmax_exp2 and finds the same words

  @KN-82 @build
  Scenario: An encoder call in transformers.js's terms is answered run exactly when it asks for what the module's encoder gives: feature-extraction with mean pooling and normalizing, text-classification with neither; any other pooling, an unnormalized embedding or another task is refused by name
    Given a request of the tag 82 carrying an encoder task, a pooling and whether to normalize, each in one byte, as transformers.js names them
    When the kernel reads each code through Kernel.Encode
    Then the answer is run for feature-extraction with mean pooling and normalizing, and for text-classification with neither
    And any other pooling is refused as pooling, an unnormalized embedding as normalize, and another task as unsupported task
    And the theorems of Proofs.Encode state it and are pinned with their axioms

  @KN-73 @build
  Scenario: The q4 MatMulNBits product runs on WebGPU in integers only, as three kernels defined in LexLean: the quantiser gives each group of 32 activations hologram_ai_exact's 16-bit codes and its power of two, the accumulator adds each group sum times its half scale into a 384-bit two's-complement register at its exact bit position, and the rounding kernel rounds the register once to binary32, half to even, with subnormals and infinity; Lean runs the three kernels on a hologram_ai_exact fixture and gets its codes, its power and its rows
    Given the kernels q4Quantise, q4Accumulate and q4Finish in app/src/Engine/Gpu.lex.tex and their runs in app/src/Proofs/GpuQ4Chain.lex.tex
    When the Lean kernel runs them through Engine.GpuRun during lexlean verify in the gate
    Then the quantiser's codes and power are hologram_ai_exact's for the fixture's 32 activations
    And the accumulator then the rounding kernel give hologram_ai_exact's binary32 for the fixture's first two rows, one negative and one positive

  @KN-95 @build
  Scenario: The output head's dense product runs on WebGPU in integers only, as a fourth kernel defined in LexLean beside the q4 product's: denseAccumulate adds each input's 16-bit code times its half weight into the row's 384-bit two's-complement register at its group's power, up to 2048 inputs, skipping groups past the row's width; decision 48 prints it as kernel 6, Lean checks the guest prints it exactly as renderKernel does, and Lean runs it with the quantiser and the rounding kernel on a hologram_ai_exact fixture of two rows of 32 half weights, zero, subnormal and largest finite among them, and gets dense_product_with's rows
    Given app/src/Engine/Gpu.lex.tex's denseAccumulate and the guest's byte code of it in app/src/Engine/Code.lex.tex
    When Lean checks dense_accumulate_code_prints_tree and dense_row_matches_exact, and the app recipe replays decision 48's claims for kernel 6 through the compiled guest
    Then the guest prints renderKernel's text of the tree, and the kernels' rows are hologram_ai_exact's
    And the printed text names no f32 or f16

  @KN-62 @build
  Scenario: One attention head is defined in LexLean, not Rust: Engine.Stage.Attention::attend sums each cached key's binary32 products with the query exactly and rounds once by Engine.Stage.Binary32::binary32Round, takes each score's softmax exponent, runs KN-81's softmax, and sums the weights times each cached value exactly and rounds once, reading grouped-query key and value heads; Lean proves every score and output is a word and a head gives head_dim words, and evaluates heads and roundings that the kernel test replays through cpu-decode's attend_head and crates/exact's round_to_binary32
    Given the stage in app/src/Engine/Stage/Attention.lex.tex, its rounding in app/src/Engine/Stage/Binary32.lex.tex, and their proofs in app/src/Proofs/StageAttention.lex.tex and app/src/Proofs/StageBinary32.lex.tex
    When lexlean verify checks Proofs.StageAttention and Proofs.StageBinary32 in the gate
    Then attention_score_is_word and attention_out_is_word hold for every input, and attention_head_count gives head_dim words for every head
    And binary32_round_is_word holds for every value the rounding takes
    And attention_head_row_0 to attention_head_row_3 and binary32_row_0 to binary32_row_11 evaluate the stage, and kernel_kn_62 replays each through cpu-decode's attend_head and crates/exact's round_to_binary32 and finds the same words

  @KN-63 @build
  Scenario: A row's register is rounded to binary32 in LexLean, not Rust: Engine.Stage.RowFinish::rowFinishRun reads each row's twelve words from KN-59 as a 384-bit two's-complement value whose bit 0 weighs 2^-192 and rounds it once by Engine.Stage.Binary32::binary32Round, ties to even; Lean proves every output is a word and run gives one word a row, and evaluates rows that the kernel test replays through crates/exact's round_to_binary32
    Given the stage in app/src/Engine/Stage/RowFinish.lex.tex and its proofs in app/src/Proofs/StageRowFinish.lex.tex
    When lexlean verify checks Proofs.StageRowFinish in the gate
    Then row_finish_is_word holds for every register, and row_finish_count gives one word a row
    And row_finish_row_0 to row_finish_row_7 evaluate the stage, and kernel_kn_63 replays each register through crates/exact's round_to_binary32 and finds the same word

  @KN-83 @build
  Scenario: SiLU is defined in LexLean, not Rust: Engine.Stage.Silu::siluRun reads each value as a signed 64-bit integer in units of 2^-16 in two little-endian words, takes its exponent |x| log2(e) in units of 2^-8 rounded half to even, its weight by exp2Neg (KN-56), and writes x 2^30 / (2^30 + w), or x w / (2^30 + w) below zero, rounded half to even; Lean proves run gives two words a value, and evaluates rows that the kernel test replays through crates/exact's silu
    Given the stage in app/src/Engine/Stage/Silu.lex.tex and its proofs in app/src/Proofs/StageSilu.lex.tex
    When lexlean verify checks Proofs.StageSilu in the gate
    Then silu_count gives two words a value for every input
    And silu_row_0 evaluates the stage on twelve values, and kernel_kn_83 replays each through crates/exact's silu and finds the same words

  @KN-90 @build
  Scenario: The feed-forward's fixed-point entry and gated product are defined in LexLean, not Rust: Engine.Stage.Gated::gatedEntry puts a binary32 gate value on units of 2^-16, rounded half to even, as cpu-decode's shift_even, and gatedWord multiplies its SiLU (KN-83) by the up value exactly and rounds once by KN-62's Binary32::round, as cpu-decode's round_exact step; Lean proves every product is a word and one output a pair, and evaluates entries and products that the kernel test replays through cpu-decode's arithmetic on crates/exact's silu and round_exact
    Given the stage in app/src/Engine/Stage/Gated.lex.tex and its proofs in app/src/Proofs/StageGated.lex.tex
    When lexlean verify checks Proofs.StageGated in the gate
    Then gated_is_word holds for every pair of values, and gated_entry_count and gated_count give one output an input
    And gated_entry_row_0 and gated_row_0 evaluate the stage on eight values, and kernel_kn_90 replays them through cpu-decode's arithmetic and finds the same words

  @KN-86 @build
  Scenario: The rotary sine table, angle and quarter-wave reading are defined in LexLean, not Rust: Engine.Stage.Rotary::sineEntry generates entry r, the integer nearest 2^30 sin(pi r / 32768), from pi by Machin's formula and the sine's Taylor series in integers over 2^120; sineTurn and cosineTurn read it by quadrant at the angle rounded half to even to 2^-16 of a turn; ropeAngle is position times frequency modulo a turn, rounded half to even to 2^-32 of a turn; Lean evaluates entries, sines, cosines and angles that the kernel test replays through crates/exact's sine_quarter, sine_turn, cosine_turn and rope_angle
    Given the stage in app/src/Engine/Stage/Rotary.lex.tex and its proofs in app/src/Proofs/StageRotary.lex.tex
    When lexlean verify checks Proofs.StageRotary in the gate
    Then rotary_entries_row_0, rotary_sines_row_0, rotary_cosines_row_0 and rotary_angles_row_0 evaluate the stage
    And kernel_kn_86 replays each through crates/exact's sine_quarter, sine_turn, cosine_turn and rope_angle and finds the same words

  @KN-87 @build
  Scenario: The rotary frequencies are defined in LexLean, not Rust: Engine.Stage.RopeFrequency::plain is theta^(-2i / head_dim) / (2 pi) in units of 2^-64 of a turn per position, generated in integers over 2^62 with logarithms by squaring, powers by square roots and pi by Machin's formula, and llama3 scales it as Llama 3 does, kept above high / original turns, divided by factor below low / original, blended between, each division rounded half to even; Lean evaluates frequencies that the kernel test replays through crates/exact's rope_frequencies
    Given the stage in app/src/Engine/Stage/RopeFrequency.lex.tex and its proofs in app/src/Proofs/StageRopeFrequency.lex.tex
    When lexlean verify checks Proofs.StageRopeFrequency in the gate
    Then rope_plain_row_0 and rope_llama3_row_0 evaluate the stage
    And kernel_kn_87 replays each frequency through crates/exact's rope_frequencies and finds the same value

  @KN-85 @build
  Scenario: RMS norm is defined in LexLean, not Rust: Engine.Stage.RmsNorm::rmsNormRun reads values and weights as signed 64-bit integers in units of 2^-16, takes r, the largest integer with count r^2 at most (the sum of squares plus count epsilon) 2^32, by the digit-by-digit integer root (KN-43), and writes each value times its weight times 2^16 over r, rounded half to even (KN-44), refusing a row whose root is 0; Lean proves run gives two words a value, and evaluates roots and rows that the kernel test replays through crates/exact's integer_root and rms_norm
    Given the stage in app/src/Engine/Stage/RmsNorm.lex.tex and its proofs in app/src/Proofs/StageRmsNorm.lex.tex
    When lexlean verify checks Proofs.StageRmsNorm in the gate
    Then rms_count gives two words a value for every row
    And rms_root_row_0 and rms_row_0 to rms_row_5 evaluate the stage, and kernel_kn_85 replays them through crates/exact's integer_root and rms_norm and finds the same words

  @KN-61 @build
  Scenario: Requantising inputs to sixteen bits is defined in LexLean, not Rust: Engine.Stage.Requant::codes gives each binary32 input its 16-bit code under its group of 32's largest power of two that keeps every code within 32767, rounded half to even, and powers gives each group that power; Lean proves every code is a signed 16-bit word and every power a u32 word, and evaluates groups that the kernel test replays through crates/exact's quantise_with at the scheme cpu-decode runs
    Given the stage in app/src/Engine/Stage/Requant.lex.tex and its proofs in app/src/Proofs/StageRequant.lex.tex
    When lexlean verify checks Proofs.StageRequant in the gate
    Then requant_codes_are_signed_16 holds for every input and requant_power_is_word for every group
    And requant_codes_row_0 to _3 and requant_powers_row_0 to _3 evaluate the stage on four groups, and kernel_kn_61 replays each through crates/exact's quantise_with and finds the same codes and powers

  @KN-88 @build
  Scenario: Rotating a head's pairs is defined in LexLean, not Rust: Engine.Stage.Rotate::firstsFrom and secondsFrom give pair i of a head, at its frequency's angle (KN-86), as x cos - y sin and y cos + x sin, each summed exactly at 2^-179 and rounded once by KN-62's Binary32::round; Lean proves every output is a word and each half has one output a pair, and evaluates heads that the kernel test replays through cpu-decode's rotate arithmetic on crates/exact's rope_angle, cosine_turn, sine_turn and round_to_binary32
    Given the stage in app/src/Engine/Stage/Rotate.lex.tex and its proofs in app/src/Proofs/StageRotate.lex.tex
    When lexlean verify checks Proofs.StageRotate in the gate
    Then rotate_first_is_word and rotate_second_is_word hold for every input, and rotate_firsts_count and rotate_seconds_count give one output a pair
    And rotate_firsts_row_0 to _3 and rotate_seconds_row_0 to _3 evaluate the stage, and kernel_kn_88 replays them through cpu-decode's rotate arithmetic and finds the same words

  @KN-89 @build
  Scenario: The residual and bias additions are defined in LexLean, not Rust: Engine.Stage.Residual::addWord is two binary32 values summed exactly at 2^-149 and rounded once by KN-62's Binary32::round, as cpu-decode's add; Lean proves every sum is a word and the addition commutes, for every input, and evaluates sums that the kernel test replays through cpu-decode's add arithmetic on crates/exact's Row and round_to_binary32
    Given the stage in app/src/Engine/Stage/Residual.lex.tex and its proofs in app/src/Proofs/StageResidual.lex.tex
    When lexlean verify checks Proofs.StageResidual in the gate
    Then residual_add_is_word and residual_add_commutes hold for every pair of values, and residual_count gives one sum a pair
    And residual_row_0 evaluates nine sums, and kernel_kn_89 replays them through cpu-decode's add arithmetic and finds the same words

  @KN-91 @build
  Scenario: Reading a token's embedding row is defined in LexLean, not Rust: Engine.Stage.Embedding::halfRow, brainRow and singleRow read row id of an f16, bfloat16 or binary32 table, two 16-bit values or one 32-bit value to a little-endian word, and give the binary32 of the same value exactly, -0 as +0, as cpu-decode's step reads its embedding through Dense::at and round_exact; Lean proves every half read is a word and a row has hidden values, and evaluates rows that the kernel test replays through crates/exact's Dense::at and round_exact
    Given the stage in app/src/Engine/Stage/Embedding.lex.tex and its proofs in app/src/Proofs/StageEmbedding.lex.tex
    When lexlean verify checks Proofs.StageEmbedding in the gate
    Then embedding_half_is_word holds for every half, and embedding_half_count, embedding_brain_count and embedding_single_count give a row its hidden values
    And embedding_row_0 to embedding_row_3 evaluate the stage on f16, bfloat16 and binary32 tables, and kernel_kn_91 replays them through crates/exact's Dense::at and round_exact and finds the same words

  @KN-92 @build
  Scenario: The logits head is defined in LexLean, not Rust: Engine.Stage.Head::head puts the input on KN-61's sixteen-bit codes and group powers, multiplies each row of f16 or binary32 weights by them exactly, each group at its own power, and rounds each logit once by KN-62's Binary32::round, as cpu-decode's head through crates/exact's dense_product_with; Lean proves every logit is a word and the head gives one logit a row, and evaluates heads that the kernel test replays through dense_product_with
    Given the stage in app/src/Engine/Stage/Head.lex.tex and its proofs in app/src/Proofs/StageHead.lex.tex
    When lexlean verify checks Proofs.StageHead in the gate
    Then head_logit_is_word holds for every input, and head_count gives one logit a row
    And head_row_0 to head_row_2 evaluate the stage on f16 and binary32 weights, and kernel_kn_92 replays them through crates/exact's dense_product_with and finds the same words

  @KN-93 @build
  Scenario: A q4 product is defined in LexLean, not Rust: Engine.Stage.Q4Product::q4ProductProduct puts the input on KN-61's sixteen-bit codes and group powers, multiplies each code by its four-bit weight less the block's zero point (eight, or packed) and by the block's f16 or binary32 scale, exactly, each group at its own power, and rounds each row once by KN-62's Binary32::round, as cpu-decode's products through crates/exact's q4_product_with; Lean proves every row is a word and the product gives one output a row, and evaluates products that the kernel test replays through q4_product_with
    Given the stage in app/src/Engine/Stage/Q4Product.lex.tex and its proofs in app/src/Proofs/StageQ4Product.lex.tex
    When lexlean verify checks Proofs.StageQ4Product in the gate
    Then q4_row_is_word holds for every input, and q4_count gives one output a row
    And q4_row_0 to q4_row_2 evaluate the stage on f16 and binary32 scales with stored and default zero points, and kernel_kn_93 replays them through crates/exact's q4_product_with and finds the same words

  @KN-96 @build
  Scenario: A layer's norm is defined in LexLean, not Rust: Engine.Stage.Norm::normRow puts each binary32 value on units of 2^-16 by KN-90's entry, takes KN-85's RMS norm with unit weights, and multiplies each result by its f16 or binary32 norm weight exactly and rounds once by KN-62's Binary32::round, refusing a row whose root is 0, as cpu-decode's norm does; Lean proves every output is a word and a row gives one word a value, and evaluates rows that the kernel test replays through crates/exact's rms_norm and round_exact
    Given the stage in app/src/Engine/Stage/Norm.lex.tex and its proofs in app/src/Proofs/StageNorm.lex.tex
    When lexlean verify checks Proofs.StageNorm in the gate
    Then norm_word_is_word bounds every output by 4286578688, so each is a binary32 word, and norm_count gives one word a value
    And norm_row_0 to norm_row_2 evaluate the stage, and kernel_kn_96 replays them through crates/exact's rms_norm and round_exact and finds cpu-decode's words

  @KN-97 @build
  Scenario: The decode step is defined in LexLean over the stages, not Rust: Engine.Stage.Decode::stepFed embeds a token by KN-91, runs each layer of Engine.Stage.Layer (KN-96's norm, KN-93's q4 products, KN-89's biases, KN-96's query and key norms where Qwen3 has them, KN-88's rotation, KN-62's attention over the layer's growing key and value cache, KN-89's residuals and KN-90's gated feed-forward), and sessionStep carries it on KN-45's counters, a prompt chunk feeding its tokens and a generate request feeding KN-55's greedy token of KN-92's tied head after the final norm; Lean proves a step advances the position by one and a chunk by its length, and on two one-layer fixtures of width 32 with two query heads over one key head, Qwen3's fused export with query and key norms and Qwen2.5's decomposed export with biases and halves, evaluates the logits after a two-token prompt, which kernel_kn_97 replays equal through cpu-decode's step; equality on the real models rests on the per-stage gates and row 15's CPU and GPU gate, not on this evaluation
    Given the step in app/src/Engine/Stage/Decode.lex.tex and app/src/Engine/Stage/Layer.lex.tex and its proofs in app/src/Proofs/StageDecode.lex.tex
    When lexlean verify checks Proofs.StageDecode in the gate
    Then step_advances_one and feed_position hold for every model and state
    And decode_row_0 and decode_row_1 evaluate the step on qwen3Model and qwen2Model, which kernel_kn_97 rebuilds from forward-fixture.mjs's step and step-qwen2 graphs as cpu-decode reads them, and cpu-decode's step gives the same logits

  @KN-98 @build
  Scenario: A prompt streams into the decode step in chunks of any size: Lean proves, for every model, every state and every split of the tokens, that Engine.Stage.Decode::decodeFeed of one chunk then the next gives the state feed of the two joined gives, every layer's keys and values, the last row and the position the same (feed_cut), by induction and never at a fixture
    Given Engine.Stage.Decode::decodeFeed and feed_cut in app/src/Proofs/StageDecode.lex.tex
    When lexlean verify checks Proofs.StageDecode in the gate
    Then feed_cut states feed m (feed m fed early) later equals feed m fed (joined early later) with m, early, fed and later all free
    And kernel_kn_98 requires that statement, proved by induction on early, not by evaluation

  @KN-99 @build
  Scenario: A model's pages stream into the decode step in chunks of any size and are admitted inside it: Engine.Stage.DecodeSession::guestStep feeds each page chunk into KN-60's BLAKE3 stream while the session admits, and admits a page only when the streamed digest is the one the request names, its phase then exactly KN-45's sessionPhase; for every model and state, two page chunks hash as the two joined (by KN-60's stream_cut), a chunk keeps an admitting session admitting, a page whose digest differs or whose address is not BLAKE3 fails the session, and the session is ready only with every page of the manifest; and a 64-byte page in chunks of 30 and 34 is admitted under BLAKE3's published digest and refused under it with one bit changed
    Given the step in app/src/Engine/Stage/DecodeSession.lex.tex and its proofs in app/src/Proofs/StageDecodeSession.lex.tex
    When lexlean verify checks Proofs.StageDecodeSession in the gate
    Then page_chunks_compose, page_chunk_keeps_admitting, guest_refuses_unnamed_pages, guest_refuses_other_hashes, guest_ready_only_with_every_page and guest_admits_as_the_session hold for every model and state
    And page_row_0 admits the 64-byte page under the digest kernel_kn_99 reads from KN-60's official vector, and page_row_1 fails the session under that digest with one bit changed

  @KN-100 @build
  Scenario: The residual stream's add runs on WebGPU in integers only, as a kernel defined in LexLean: residualAdd adds two binary32 words exactly and rounds the sum once to nearest even, zero as +0, past the largest finite as infinity, as Engine.Stage.Residual's addWord does; decision 48 prints it as kernel 7, Lean checks the guest prints it exactly as renderKernel does, and Lean runs it over eight fixture pairs (a plain sum, a cancellation to +0, a tie to even, subnormals, an overflow, a sign change, -0 plus 0 and a one-ulp cancellation) and gets Engine.Stage.Residual's addFrom of them, evaluated at those fixtures and not for every input
    Given app/src/Engine/Gpu.lex.tex's residualAdd and the guest's byte code of it in app/src/Engine/Code.lex.tex
    When Lean checks residual_add_code_prints_tree, residual_add_matches_stage and residual_add_fixture_words, and the app recipe replays decision 48's claims for kernel 7 through the compiled guest
    Then the guest prints renderKernel's text of the tree, and the kernel's words over the fixture pairs are Engine.Stage.Residual's addFrom of them
    And the printed text names no f32 or f16

  @KN-101 @build
  Scenario: The q4 group sums kernel is printed once for every shape: decision 48's kind 8 prints q4GroupSumsShaped, kind 1's tree with units and the row's codes read from a fifth buffer rather than written into the text, and Lean checks that the guest prints it exactly as renderKernel does, so the printer is proved for every units and width; the page reads it once and passes each product's shape in that buffer; Lean runs it at the fixture machine with shapes 2 by 64, 0 by 0 and 2 by 0 and gets kind 1's words for each, evaluated at those shapes and not for every input; kind 1's answers are unchanged
    Given app/src/Engine/Gpu.lex.tex's q4GroupSumsShaped and the guest's byte code of it in app/src/Engine/Code.lex.tex
    When Lean checks q4_shaped_code_prints_tree and the q4_shaped_is_literal theorems, and the app recipe replays decision 48's claims for kind 8 through the compiled guest
    Then the guest prints renderKernel's text of the tree, one text with no shape in it, and the kernel at each fixture shape gives kind 1's words
    And kind 8 is refused with units or a width, and the page asks for kind 8 once and binds the shape as a fifth buffer

  @KN-102 @build
  Scenario: An embedding row's gather runs on WebGPU in integers only, as a kernel defined in LexLean: embeddingGather reads half token times hidden plus k of the table, two halves a word, and writes it exactly as binary32, a subnormal half normalised, exponent 31 read as an ordinary exponent and a zero as +0, as Engine.Stage.Embedding's halfRow does; decision 48 prints it as kernel 9, with the token and the row's width read from a shape buffer, Lean checks the guest prints it exactly as renderKernel does, and Lean runs it over two rows of a sixteen-half table (zeros, subnormals, the smallest and largest normals, infinity and a NaN pattern, both signs) and gets Engine.Stage.Embedding's halfRow of each, evaluated at those rows and not for every input
    Given app/src/Engine/Gpu.lex.tex's embeddingGather and the guest's byte code of it in app/src/Engine/Code.lex.tex
    When Lean checks embedding_gather_code_prints_tree and embedding_gather_matches_stage_0, embedding_gather_matches_stage_1, and the app recipe replays decision 48's claims for kernel 9 through the compiled guest
    Then the guest prints renderKernel's text of the tree, and the kernel's words for both fixture rows are Engine.Stage.Embedding's halfRow of the table
    And the printed text names no f32 or f16

  @KN-103 @build
  Scenario: The greedy pick runs on WebGPU in integers only, as a kernel defined in LexLean: one pass of greedyStep gives, for each block of 64 candidates, the candidate whose logit has the largest key, the earliest on a tie, in KN-55's order of binary32 bits, reading the logits' indices directly on the first pass and the previous pass's picks after it; decision 48 prints it as kernel 10, with the count and the pass read from a shape buffer, Lean checks the guest prints it exactly as renderKernel does, and Lean runs two passes over 100 fixture logits (a tie of the largest across two blocks, -0 and +0, a large negative) and gets Engine.Stage.Greedy's greedy token, evaluated at those logits and not for every input
    Given app/src/Engine/Gpu.lex.tex's greedyStep and the guest's byte code of it in app/src/Engine/Code.lex.tex
    When Lean checks greedy_step_code_prints_tree and greedy_passes_match_stage, greedy_first_pass_words, and the app recipe replays decision 48's claims for kernel 10 through the compiled guest
    Then the guest prints renderKernel's text of the tree, and two passes over the fixture logits pick Engine.Stage.Greedy's greedy token
    And the printed text names no f32 or f16

  @KN-110 @build
  Scenario: The ternary-per-128 product is defined in LexLean, not Rust: Engine.Stage.Ternary::ternaryDecode reads weight g's bit from Bonsai's nonzero and sign planes (bit g mod 32 of word g / 32, least significant first) as the code nonzero (1 + sign) + (1 - nonzero) for the weight code minus one, and ternaryProduct puts the input on KN-61's sixteen-bit codes and group powers, multiplies each code by its weight and its group of 128's binary32 scale, exactly, each group of 32 at its own power, and rounds each row once by KN-62's Binary32::round; Lean proves every code is at most 2, every row is a word and the product gives one output a row, and evaluates decodes and products that the kernel test replays through crates/exact's ternary_product_with
    Given the stage in app/src/Engine/Stage/Ternary.lex.tex and its proofs in app/src/Proofs/StageTernary.lex.tex
    When lexlean verify checks Proofs.StageTernary in the gate
    Then ternary_decode_within bounds every code by 2, ternary_row_is_word holds for every input, and ternary_count gives one output a row
    And ternary_row_0 and ternary_row_1 evaluate the product on two rows of 128 and one row of 256 with a zero group and a negative scale, and kernel_kn_110 replays them through crates/exact's ternary_product_with and ternary_decode_row_0 through the planes' ternary codes and finds the same words

  @KN-111 @build
  Scenario: YaRN's rotary scaling is defined in LexLean, not Rust: Engine.Stage.Yarn::yarn takes KN-87's plain frequency of pair i, keeps it for i up to low, divides it by factor from high, and between blends it as f (factor (high - i) + (i - low)) / (factor (high - low)), rounded half to even; yarnAttention gives 1 + 0.1 ln factor in units of 2^-30, ln 2 by its series over 2^70 times KN-87's log2, rounded half to even; Lean proves a pair up to low keeps its frequency and a pair from high is divided by factor, and evaluates Bonsai's frequencies (theta 1,000,000, head 128, factor 4, pairs 17 and 34) and scales that the kernel test replays through an independent integer reference over crates/exact's plain rope_frequencies
    Given the stage in app/src/Engine/Stage/Yarn.lex.tex and its proofs in app/src/Proofs/StageYarn.lex.tex
    When lexlean verify checks Proofs.StageYarn in the gate
    Then yarn_kept and yarn_quarter hold for every frequency and pair
    And yarn_row_0 and yarn_attention_row_0 evaluate the stage, and kernel_kn_111 replays them through its integer reference over crates/exact's rope_frequencies and finds the same values

  @KN-113 @build
  Scenario: A q4 row's exact sum is the same however its range is cut: Lean proves, for every matrix, input, row, start and pair of lengths, that Engine.Stage.Q4Product::q4ProductSumPos and q4ProductSumNeg over early + later terms from k are the sum over the first early plus the sum over later terms from k + early (q4_sum_pos_cut, q4_sum_neg_cut), by induction and never at a fixture, so the sum taken by units, by tiles or by row slices is the row's sum; and that a total below 2^63 is unchanged in a 64-bit word and one below 2^127 in a 128-bit word (narrow_word_holds, whole_word_holds). Taking a unit's scale out of its sum and a common power of two out before the rounding are not proved: this LexLean proves nothing about a product of two variables
    Given Engine.Stage.Q4Product::q4ProductSumPos and q4ProductSumNeg, and q4_sum_pos_cut and q4_sum_neg_cut in app/src/Proofs/StageQ4Cut.lex.tex
    When lexlean verify checks Proofs.StageQ4Cut in the gate
    Then q4_sum_pos_cut and q4_sum_neg_cut state the sum over early + later terms from k equals the sum over early from k plus the sum over later from k + early, with the matrix, the input, the row, k, early and later all free
    And kernel_kn_113 requires those statements, each resting on three inductions on early and none on an evaluation, and the stage's sums to step one term at a time
    And narrow_word_holds and whole_word_holds state a total below 2^63 is itself modulo 2^64 and one below 2^127 itself modulo 2^128
