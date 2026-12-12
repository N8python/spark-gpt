# Changes

## 2026-12-11 — BF16 dense and routed training on two GB10s

The dense path fuses the down-projection gradient with SwiGLU and recomputes
narrow gates in backward. Paired query heads share key and value tiles.
Expert kernels read original token rows directly and reuse their intermediate
products for the router gradient. At high top-k, tiles run in token order
and eligible projections accumulate directly into FP32 token outputs.

Muon reuses symmetric products and groups matrices to fit in cache. With
two ranks, compatible expert layers exchange local gradients in their native
dtype and combine them in FP32 on the owning rank. The ranks exchange BF16
updates and refresh their FP32 masters and BF16 copies together. The number
of outstanding transfers is bounded for large banks. Validation distributes
whole windows and sums the losses in their original order.

### Fixed-weight step throughput

[benchmark.py](benchmark.py) compared the BF16 implementation at each
milestone with `b1276a8` on two GB10s. Each 16-layer model used width 512,
a 259-token vocabulary, and the same packed windows with 95,853 real
targets across 98,304 positions. The timings include forward, loss, backward,
communication and the zero-learning-rate optimizer step. They exclude
compilation, data packing, validation, logging and checkpoints. Rates are
medians of three or five CUDA-event samples after three warmups, using
the slower rank for each sample. Peak allocation is for rank 0, excluding
reference snapshots.

| Model | Expert width | Before, tok/s | After, tok/s | Gain | Peak GiB before → after | Revision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Dense | — | 238,918 | 257,828 | +7.9% | 12.4 → 8.0 | `bb2644a` |
| 8×2 | 768 | 170,623 | 198,369 | +16.3% | 17.7 → 9.7 | `cb208bf` |
| 64×8 | 192 | 93,068 | 155,456 | +67.0% | 29.4 → 11.1 | `736e3b3` |
| 128×8 | 192 | 76,808 | 128,483 | +67.3% | 33.2 → 13.8 | `cddf4d7` |
| 128×16 | 96 | 59,885 | 137,553 | +129.7% | 43.0 → 11.4 | `736e3b3` |
| 64×2 | 768 | 90,072 | 129,599 | +43.9% | 29.7 → 17.8 | `e9f3a85` |
| 128×2 | 768 | 55,901 | 91,197 | +63.1% | 43.4 → 27.1 | `884a433` |
| 256×2 | 768 | 31,456 | 57,691 | +83.4% | 71.0 → 48.6 | `736e3b3` |
| 512×2 | 768 | — | 28,235 | — | 97.0 only | `e9f3a85` |
| 128×1 | 768 | 60,099 | 102,852 | +71.1% | 38.5 → 29.8 | `b70c12d` |

On these inputs, the 16-layer BF16 comparisons with a timed baseline had
relative full-gradient L2 differences of at most 0.152%. Absolute NLL
differences were below 0.000063 nats per target. For 512×2, only the
reference forward pass was run at full depth. The two-layer 512×2 check
had a 0.036% relative gradient difference. These are numerical comparisons
at fixed weights. Convergence and quality across architectures remain untested.

The opt-in FP8 MLP reached 283,980 tok/s on dense and 202,015 tok/s on
8×2, with relative gradient differences from the original BF16 implementation
of 2.44% and 1.08%. BF16 remains the default. See the
[benchmark instructions](README.md#measuring-a-kernel-change) for the commands.

## 2026-12-07 — Polar Express Newton-Schulz coefficients (`--polar-express`)

- **`--polar-express`** (off by default) swaps the fixed 5-step Newton-Schulz
  quintic `(3.4445, -4.7750, 2.0315)` in `_newtonschulz5_batched` for the
  per-step minimax `bf16`-safe Polar Express schedule (Amsel et al.,
  arXiv:2505.16932), with the `1.02 * norm + 1e-6` initial norm cushion.
  Uses the exact same three Triton `_bmm_epilogue` GEMMs per iteration (zero
  extra FLOPs or VRAM, bit-identical to cuBLAS across all 50M shapes) and
  composes with both `--shard-muon` and `--normuon`.
- **Result** (default 50M model, 1B tokens of `fineweb_1b`, one GB10 each,
  the same seed and batches, `--polar-express` the only difference):

  | | NS5 (default) | `--polar-express` |
  | --- | ---: | ---: |
  | final val loss | `0.77015` | **`0.76939`** (`-0.00075`) |
  | final val bpb | `1.11197` | **`1.11088`** (`-0.00109`) |
  | val checkpoints won | 0 / 20 | **20 / 20** |

  Ahead at all 20 validation points (`-0.0011` to `-0.0024` nats through 60%,
  `-0.0005` to `-0.0008` through cooldown), reaching NS5's final val loss at
  ~step 20,230 of 20,644 (~2.0% fewer steps). One seed per arm, default
  hyperparameters unchanged.
- **Tests**: Triton vs cuBLAS bit-identical parity on square/wide/tall shapes,
  orthogonality improvement over NS5, zero-matrix safety, step-count
  validation, and fused vs unfused + `--normuon` optimizer parity.

## 2026-12-07 — Multi-node DDP, optimizer, wide-MLP, and BPE-32k kernel speedups

`nsys` kernel traces across two GB10s (50M dense bf16 / `--fp8-mlp` / BPE-32k,
50M MoE 8x2, and 0.6B dense bf16) turned up seven recipe-preserving wins:

1. **Wide-model dense SwiGLU backward (`D > 512`, `SWIGLU_FUSED_BWD_MAX_D = 512`).**
   At hidden 1024 (`I = 3072`), the fused-prologue SwiGLU backward kernels
   recomputed `sigmoid(g)` 12x per token (8x in dgrad, 4x in wgrad: 22.7
   ms/layer). Materializing `rstd * d_gu` once in `_swiglu_bwd_mat_kernel`
   (6.98 ms) and running cuBLAS `dgrad`/`wgrad` (6.72 + 5.68 ms) drops it to
   19.38 ms/layer (**-115 ms/step** end-to-end on 0.6B, identical rounding;
   hidden 512 keeps the fused-prologue path).
2. **Fused `_norm_qkv_qk_rope_fwd_kernel`.** Because `BLOCK_N = 128 = head_dim`,
   each `n_tile` in `_norm_qkv_fwd_kernel` owns a complete head in registers.
   Running Q/K RMSNorm + rotate-half RoPE in the epilogue (`BLOCK_M=64,
   BLOCK_K=32, num_warps=4`) eliminates re-reading Q/K out of `qkv` (-4.4
   ms/step on 50M, -6.0 ms/step on 0.6B).
3. **Overlapped ZeRO-1 sharded Muon & NorMuon (`--shard-muon`, default on).**
   Each DDP rank owns momentum (`v` and NorMuon `row_ms`) and Newton-Schulz for
   its shard of each matrix-shape group, writes its bf16 orthogonalized updates
   while applying its local shard in `_bmm_epilogue_kernel`, overlaps
   `batch_isend_irecv` / `all_gather_into_tensor` across shape groups, and
   applies peer updates via `_apply_bf16_update_kernel` / `_row_scaled_update`.
   Bit-identical to replicated Muon (and within 1 fp32 ULP for NorMuon),
   bit-identical across ranks, and halves Muon momentum VRAM (-3 ms 50M, -12 ms
   MoE 8x2, -37 ms 0.6B).
4. **Fused AdamW (`torch._fused_adamw_`)** in `MuonAdamWHybrid._adamw_group`:
   replaces 9 `_foreach_*` passes over `embed_tokens` + `lm_head` on CUDA fp32
   (3.18x faster AdamW on BPE-32k: 13.7 -> 4.3 ms at 50M, 27.2 -> 8.7 ms at
   0.6B).
5. **Single-loop packed active-tile Triton attention** for sparse-grid batches
   (auto-enabled when active tiles < 55% of the 3-D `(cdiv(max_seqlen, 128),
   n_seq)` grid, e.g. BPE-32k where 84-87% of CTAs were empty and writing zero
   `DWQ`/`DWK` rows): bit-exact `out`/`dqkv`, -2.8 ms/step on 50M BPE-32k and
   -9.6 ms/step on 0.6B BPE-32k.
6. **LM-head `_LinearCrossEntropy`**: `exp2`/`log2`, early-return on ignored
   rows, vocab-adaptive `BLOCK_V` (`8192` for BPE-32k, `512` for bytes), and
   in-place `dw.add_(torch.mm(...))` (-5.7 ms/step on 50M BPE-32k).
7. **DDP & host overhead**: `gradient_as_bucket_view=True` (eliminates 202 MB
   to 1.76 GB/step D2D bucket copies), double-buffered pinned H2D staging in
   `batch_for`, and batched `fp8_update_scales` with cached device constants
   (24.3x faster, removes 32 H2D syncs/step). Paired with dual-rail CX7 RDMA
   (`NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`, 13.7 -> 23.0 GB/s busbw).

2-node end-to-end throughput (`alice` + `bob`, 98,304 tok/step, matched seeds
and schedules):

| Workload | `4c6ddd8` (1-HCA) | Now (2-HCA) | Gain | Loss (before -> now) | Peak mem |
| --- | ---: | ---: | ---: | :---: | :---: |
| 50M dense bf16 (80 steps) | 235.4k (417.5 ms) | **247.3k (397.5 ms)** | **+5.1%** | 2.9404 -> 2.9413 | 12.53 -> 12.44 GiB |
| 50M dense `--fp8-mlp` (60 steps) | 265.5k (370.3 ms) | **280.9k (349.9 ms)** | **+5.8%** | 3.0962 -> 3.0958 | 9.51 -> 9.41 GiB |
| 50M dense BPE-32k (60 steps) | 183.6k (535.5 ms) | **198.5k (495.3 ms)** | **+8.1%** | 9.1860 -> 9.1859 | 13.71 -> 13.62 GiB |
| 50M MoE 8x2 (60 steps) | 166.3k (591.2 ms) | **174.3k (563.9 ms)** | **+4.8%** | 3.1223 -> 3.1227 | 17.96 -> 17.85 GiB |
| 0.6B dense bf16 (25 steps) | 33.21k (2,960 ms) | **35.28k (2,787 ms)** | **+6.2%** | 3.6082 -> 3.6083 | 58.82 -> 58.81 GiB |

## 2026-12-06 — `--fp8-mlp`: 12 binades of headroom on the gradient tensors

- **What was wrong**: the fp8 MLP's delayed scales (this step quantizes with
  a power of two taken from the previous step's amax) left one binade of
  headroom on every tensor. That is enough for the forward tensors (`h` goes
  over range a few times per run, by at most 1.5x), but not for the two
  gradient tensors (`d_gu`, `dy`): a single
  batch can raise them by 10^3-10^4x in the low layers, and the stale scale
  then saturates them. On a two-node 50M byte-level run, one such batch at
  step 106 was over range by 87-4866x; against a bf16 backward pass on the
  same weights and batch, the MLP weight gradients of layers 0-6 came out at
  6-33% of the true norm (cosine 0.74-0.92), while everything outside the MLP
  path was right. Milder clips happened 200-370 times per rank in the first
  400 steps, nearly all on the gradient tensors, and the first step after loading a checkpoint clipped too (the
  prewarm step records amax under unit scales). The kernels themselves are
  exact: every stored tensor and output, recomputed from the same fp8
  operands with bf16 GEMMs, agrees to rounding at every step, spike included.
- **Fix**: `FP8_HEADROOM_BINADES` is now per tensor, `(1, 1, 1, 12, 12)`.
  e5m2 spans ~30 binades with the same relative precision in each, so
  storing the gradients 11 binades lower costs nothing until values reach
  the bottom of the range: an element is lost only if it is ~2^18 below the
  previous step's largest. Same kernels and the same delayed update, so the
  speed is unchanged (215k tok/s per rank either way on the two-node run). A
  same-step scale would also work but needs a second pass over `d_gu`, which
  the kernel writes once, already in e5m2.
- **Measured** (same two-node run, real kernels): gradient-tensor clip events
  over 400 steps 200-370 -> 0 and 1 per rank; MLP gradients at the step-106
  spike 0.98-0.99 of the bf16 norm, cosine 1.00; the step after the spike,
  when the scale has been set by it, cosine 0.99 (0.96-0.98 with 14 binades,
  which is why it is 12); ordinary steps unchanged (median cosine vs bf16
  0.989 either way); first step from a checkpoint, 4 of 32 gradient tensors
  clipped -> none.
- **First gradients of a fresh run**: the gradient scales could not be seeded
  before training, because the LM head starts at zero and so the prewarm step
  and step 1 send no gradient into the body (step 1 trains the head alone, in
  bf16 too). Step 2 then quantized its MLP gradients at the initial unit
  scale, where everything below 1.5e-5 is zero and `dy` peaks at 3e-9 to
  4e-6: the MLP weights and post-attention gains got exactly zero gradient
  and attention and the embedding 81-84% of theirs. The kernels record the
  true amax even so, so the trainer now runs that one step twice: when a
  backward pass has just recorded gradients for a block whose gradient scales
  were never set (`fp8_unseeded_gradients`), it rolls the scales and repeats
  the forward and backward before the optimizer step (ranks agree through one
  small all-reduce on the steps where this is still pending; the log gets an
  `fp8_seed_gradient_scales` event). Step-2 MLP gradients are now 0.99 of
  bf16's norm, cosine 1.00, like every later step, for one extra forward and
  backward per run. A resumed run's prewarm does see gradients, so nothing
  repeats there.
- **Result** (default 50M model, 1B tokens of `fineweb_1b`, one GB10 each, the
  same seed and batches):

  | step | 5,165 | 10,330 | 15,495 | 19,627 | final |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | bf16 val | 0.8817 | 0.8217 | 0.7876 | 0.7732 | 0.7715 |
  | `--fp8-mlp`, 1 binade (before) | 0.8805 | 0.8203 | 0.7861 | 0.7720 | 0.7703 |
  | `--fp8-mlp`, 12 binades (now) | 0.8821 | 0.8220 | 0.7879 | 0.7737 | 0.7720 |

  With 12 binades fp8 tracks bf16 (within 0.0005 from step 5,165 on) in 12.7%
  less time (7,262 s vs 8,320 s). With one binade it was ahead of bf16 at all
  20 validation points, by 0.0012-0.0022 from step 4,132 on, as in the
  2026-10-01 entry below, whose reading holds up: the stale scale was acting
  as elementwise gradient clipping. That small gain is given up on purpose.
  The point of the flag is bf16's training at fp8's speed, and the same
  clipping distorts the MLP gradients by up to an order of magnitude on the
  batches where it bites. On a second byte-level dataset (0.75B tokens, two
  nodes, two seeds) the 12-binade runs finished at 1.0976 and 1.0991 against
  bf16's 1.0974 and 1.0974. One run per arm throughout.
- **MoE experts** use the same scale update and the same repeated step: a
  150-step 8x2 run has the same training loss as the one-binade run to four
  decimals at steps 50 and 100 and 2.2488 vs 2.2481 at step 150.
- **Tests**: the seeded flags and the repeat condition; a run killed at step
  46 and resumed from the step-40 checkpoint reproduces steps 41-45 to four
  decimals and does not repeat a step.

## 2026-12-05 — NorMuon (`--normuon`)

- **`--normuon`** (off by default) turns the Muon groups' update into NorMuon's
  (arXiv:2510.05491). After Newton-Schulz, each row of the orthogonalized
  update (one output neuron) is divided by the square root of a running mean
  square of that row's past updates (`--normuon-beta2`, default 0.95), and the
  matrix is then scaled back to the Frobenius norm it had before. The step is
  therefore exactly as large as Muon's, so `--muon-lr` and the aspect-ratio
  factor mean what they did; only the split of the step across neurons
  changes. That norm restore follows modded-nanogpt rather than the paper's
  `0.2 * lr * sqrt(m * n)`, and it makes a bias correction of the
  zero-initialized average unnecessary (a uniform factor cancels). Rows are
  always the parameter's rows, as in the paper.
- **Fused path**: Muon writes its update to the parameters inside the last
  Newton-Schulz product. NorMuon cannot, because a row's scale depends on the
  whole row, but it needs only one more pass over the matrices:
  1. the last product stores the orthogonalized stack and, in the same
     epilogue, each tile's sums of squares along the parameter-row axis
     (every program owns its slots: no atomics, so the reduction is
     deterministic and DDP ranks stay bit-identical);
  2. the running average, the row scales and both Frobenius norms come from
     those row sums alone (`||O||^2 = sum_i sq_i`,
     `||scaled O||^2 = sum_i scale_i^2 sq_i`), a few operations on
     (matrices, rows) tables;
  3. `_row_scaled_update` reads the bf16 stack once and applies
     `p += -lr * scale[row] * O` to the fp32 parameters.

  Optimizer step on the default 50M shape (GB10): Muon 16.6 ms, NorMuon
  17.9 ms; with the last step done by torch ops instead, 21.2 ms. The apply
  kernel's tile size makes no difference (it is bandwidth bound).
- **Result** (default 50M model, 1B tokens of `fineweb_1b`, one GB10 each, the
  same seed and batches, this revision, `--normuon` the only difference):

  | | Muon | NorMuon |
  |---|---|---|
  | final val loss | 0.7715 | 0.7658 |
  | final val bpb | 1.1140 | 1.1058 |
  | real tokens/s | 120.2k | 120.5k |

  NorMuon is ahead at all 20 validation points, by 0.005-0.007 from step
  ~2,000 on, and on every logged training step after that. It reaches Muon's
  loss 6-8% sooner mid-run and Muon's final loss at step ~18,070 of 20,644
  (12.5% fewer steps). No end-to-end slowdown is measurable. One seed per arm,
  and NorMuon ran with Muon's hyperparameters unchanged, as in the paper.
- **State**: one fp32 value per row (`row_ms`), kept per parameter in the
  optimizer state, so `--save-every` / `--resume` carry it. A Muon checkpoint
  resumed with `--normuon` starts the average from zero.
- **Tests**: the fused path against an independent fp32 implementation, fused
  against torch apply, bit-identical repeats, the same step norm as Muon,
  all-zero gradients (unused experts) and a state-dict round trip.

## 2026-12-05 — AdamW beta2 scales with the batch size (was hard-coded 0.999)

- **Default**: beta2 of the three AdamW groups (embedding + gains, LM head,
  routers) is `0.99 ** (tokens_per_step / 98304)`, where `tokens_per_step` is
  `--tokens-per-batch` times the number of ranks. That holds the second
  moment's half-life at ~6.8M tokens whatever the batch size, the rule of
  arXiv:2507.07101 (`beta2* = beta2 ** (B*/B)`), anchored on our own reference
  point instead of the paper's baseline:

  | tokens per step | beta2 |
  |---|---|
  | 49,152 (one rank, default batch) | 0.99499 |
  | 98,304 (two ranks, default batch) | 0.99 |
  | 196,608 | 0.9801 |

  beta1 stays 0.9, and Muon is untouched.
- **`--adamw-beta2`** pins a value and turns the scaling off.
- **Why 0.99 at 98,304**: with the old 0.999 the second-moment estimate
  remembers ~1000 steps. At the 0.6B shape (two ranks, 98,304 tokens per step)
  that went unstable mid-run, at Muon lr 4e-3 and again at 2e-3. A replay
  showed the order of events: gradients on the final norm and LM head rose,
  the AdamW updates on gains, embedding and head grew 20-50x within ~25 steps
  because the stale second moment had not caught up, and only then did the
  Muon gradients spike. The same run with beta2 0.99 trained cleanly to the
  end. At 5M the switch made no measurable difference; at 50M it was only
  tested together with a lower Muon lr, and that run came out slightly ahead.
  Only that one point is measured: the values at other batch sizes come from
  the rule, not from runs.
- **Resume**: the optimizer state carries its betas, so a checkpoint written
  before this change keeps training with 0.999 under `--resume`, and
  `--adamw-beta2` has no effect on a resumed run.
- The run summary's `optimizer` block records `adamw_beta2`,
  `adamw_beta2_scaled` and `tokens_per_step`.

## 2026-10-04 — superword BPE, FineWeb caches, fused LM-head cross-entropy

The trainer is no longer byte-only: the tokenizer comes from the data cache.

- **Superword BPE** (`tokenize_data.py train-tokenizer`): byte-level BPE with
  no word-level pre-tokenization, so merges may span words and punctuation
  (`as many as `, `insight into the `); the one rule is that every decimal
  digit is its own token, so numbers are always spelled digit by digit.
  BOS/EOS/PAD (`<|bos|>`, `<|eos|>`, `<|pad|>`) are the last three ids; text
  that happens to contain those strings encodes as ordinary text. Trained on
  a uniform random sample (each document kept with a seeded probability).
  Memory grows with the sample (no word repeats to dedupe): 1 GB of text takes
  14 min and ~65 GB RAM on a GB10, which caps the sample at ~1.5 GB.
  `tokenizers/fineweb10bt-superword-32k/` is the 32,768-token one trained on
  1.03 GB of FineWeb `sample-10BT` (training side only: `--val-frac 0.1
  --split-seed 0`, the split of the caches below): 5.10 bytes/token on
  held-out FineWeb.
- **Caches from parquet, split by hash** (`tokenize_data.py build`): reads a
  directory of parquet files or a jsonl file. A document is in validation iff a
  seeded BLAKE2b hash of its id falls in the bottom `--val-frac`, decided
  before tokenization, so the tokenizer's sample can exclude validation
  (train it with the same `--val-frac` / `--split-seed`). Documents longer
  than `--max-doc-tokens` (or `--max-doc-bytes`, checked before encoding) are
  dropped, never split; each side is then written in its own seeded
  permutation, so any prefix is a uniform sample. Per-document UTF-8 byte
  lengths are stored. FineWeb `sample-10BT` at `--max-doc-tokens 4095`: 6.95B
  training tokens (13.2M docs), 770M validation tokens, 1.1% of documents (15%
  of tokens) dropped; 16 min to build.
- **Trainer**: vocabulary size and special ids from the cache's tokenizer;
  validation reports `val_bpb`, bits per UTF-8 byte of the validation text
  (every document's EOS prediction included), comparable across tokenizers;
  the HF export ships the trained `tokenizer.json`, prepending BOS on encode
  like the training inputs.
- **Fused LM head + cross-entropy** (`--fused-ce`, default on,
  `_LinearCrossEntropy`). With a 32k vocabulary the loss ran outside the
  compiled graph on a fp32 copy of the (49,152 x 32,768) logits: 355 ms of a
  768 ms step, 33.7 GiB peak. Now, per 8,192-token chunk, a bf16 GEMM writes
  the chunk's logits, one Triton kernel per row computes the fp32 log-sum-exp
  and loss and writes `softmax - onehot` over them in bf16, and two GEMMs
  produce dh and dW; the backward only scales them. 50M BPE: 64.2k -> 96.9k
  tok/s, 33.7 -> 13.4 GiB; loss curve matches the unfused path. Byte-level is
  unchanged (123.3k tok/s).

Matched comparison, 50M default recipe and hyperparameters (tuned for bytes),
one seed each: both caches built from `sample-10BT` with `--max-doc-bytes
4095` (identical documents in identical order, so the byte model fits 4096
positions), the same 6,115 validation documents (10.0 MB), a full cosine
schedule over each run's own steps, ~50 minutes of training:

| | steps | training time | text seen | final val |
| --- | ---: | ---: | ---: | ---: |
| byte-level (259) | 7,500 | 3,249 s | ~368 MB | 1.3036 bpb |
| superword BPE (32k) | 5,900 | 2,890 s | ~1.46 GB | **1.2734 bpb** |

BPE ends 0.030 bpb lower in 11% less time. The byte model is far more
efficient per byte of text (it is at 1.30 after ~370 MB; BPE was near 1.48
there) but spends ~5x the compute per byte, and its attention work per token
is 5x BPE's on the same documents (sum of squared segment lengths per window:
2,214 vs 443), which is also why its steps here took 432 ms rather than the
~400 ms of the old capped-at-2,048-bytes data.

## 2026-10-04 — tokenized document caches (`tokenize_data.py`)

Training no longer has to hold the corpus in RAM. `tokenize_data.py` streams a
jsonl corpus once and writes a cache: `uint16` token shards (every document as
`[BOS] tokens [EOS]`, never split across shards), `int64` per-document offsets
and a `manifest.json` with the tokenizer, the source checksum and the totals.
`--train-path` / `--val-path` accept the cache directory; the trainer
memory-maps the shards, keeps only document offsets in RAM, and reads each
batch's documents when it is built (`DocumentTokens`). The tokenizer is still
byte-level -- the cache encodes exactly what the jsonl path did -- and is
defined in `tokenize_data.py`, which is where a BPE tokenizer will go.

- Full 1B-token selection (786,311 docs, 20,644 batches): load + batch plan
  19.3 s -> 0.1 s, peak process memory 4.54 -> 0.99 GB (mostly the torch
  import), 0.25 ms to build a batch. Writing the cache: 5.4 s for 1 GB.
- Exactness: all 20,644 batches of the 1B schedule (ids, targets, positions,
  cu_seqlens) are identical between the cache and jsonl paths; a 5M-token run
  from each tracks to 5 decimals through step 12 and then within run-to-run
  noise (fresh-compile nondeterminism), 123.4k vs 122.7k tok/s.
- The jsonl path drops its two full pair-stream copies of the corpus too:
  batches are cut from document spans on both paths.
- DDP: ranks all-gather (cache digest, loss tokens, docs) at startup and all
  stop if any differ (every node reads its own copy). 2-node run from the
  cache: 229.7k tok/s aggregate. The cache digest identifies content, not
  layout: the same data sharded differently has the same digest, and it joins
  the resume fingerprint for cache runs (jsonl fingerprints are unchanged, so
  existing checkpoints still resume).

## 2026-10-01 — dense MLP RMSNorm folded into the SwiGLU GEMM; Muon update fused into Newton-Schulz

1. **`--fused-norm-mlp` (default on), `_NormSwiGLU`.** The bf16 dense MLP's
   post-attention RMSNorm gets the treatment the attention input norm got in
   the previous entry: its weight is folded into the gate_up weight, the
   fused SwiGLU GEMM accumulates the row sum of squares from the x tiles it
   already reads and scales gate/up by rstd before the activation, and the
   normalized input is never written or saved (-0.75 GiB peak at 50M). In the
   backward, scaling dh by rstd makes both SwiGLU kernels produce
   `rstd * d_gu`, so the weight gradient and the dgrad need no extra pass; the
   norm backward stays a torch op so inductor keeps fusing it with the
   residual-gradient add. Per layer at 50M the GEMM costs 0.08 ms more and the
   0.45 ms norm pass is gone. At hidden 1024 the GEMM moves to 128x64 tiles /
   4 stages, which also beats the old 64x64 plain kernel (9.0 vs 10.1 ms).
   Closer to an fp32 reference than the unfused path (output and every
   gradient, hidden 512 and 1024). `--fp8-mlp` and MoE blocks are unaffected
   (their norms were already fused or feed the router).
2. **Muon parameter update in the last Newton-Schulz product.** The update
   was a `_foreach_add_` of transposed bf16 views into fp32 parameters, which
   fell back to 64 separate elementwise kernels (2.4 ms/step). The last NS
   GEMM now applies `p += -lr * result` itself (the result rounded to bf16
   first, as before) through a cached per-matrix parameter-address table: the
   bf16 result is never written. Bit-identical parameters after each step.

Throughput (5M tokens, 104 steps, steady window; one fresh compile per run):

| | `59fdba2` | this tree | |
| --- | ---: | ---: | ---: |
| dense 50M | 120.4k-120.7k (407 ms/step) | **122.6k-123.0k (399-401 ms)** | +1.6-1.9% |
| dense 0.6B | 17.0k-17.2k | **17.4k-17.6k** | +2.5% |
| dense 50M `--fp8-mlp` (Muon only) | 139.0k-140.0k | **140.4k** | +0.5% |
| MoE 8x2 (Muon only) | 87.4k | **87.7k** | +0.3% |

The 50M runs split the two: 122.6k with the norm fusion alone, 123.0k with both.

Quality, the 4,100-step parity protocol (bf16; final held-out loss, training
time): `59fdba2` 0.8809 / 0.8771 (1,673 s), this tree 0.8753 / 0.8765
(1,641 s). `--fp8-mlp` and MoE only get the bit-identical Muon change.

## 2026-10-01 — input RMSNorm folded into the qkv GEMM; attention delta folded into dQ

A fresh kernel trace of the 50M `--fp8-mlp` step on `0d80ecd` (365 ms GPU,
no idle gaps): fp8 MLP 153 ms, attention core 91.5 ms, attention projections
60 ms (at the bandwidth floor), input RMSNorm 21.5 ms, optimizer 17 ms, q/k
norm + RoPE forward 12 ms. Two of those buckets still paid for passes that
only moved data:

1. **`--fused-norm-qkv` (default on), `_NormQKVAttention`.** Each attention
   block's input RMSNorm was a separate pass each way: write the normalized
   input and read it back in the qkv GEMM, then re-read the qkv dgrad's output
   in the norm backward. Now the norm weight is folded into the qkv weight
   (`W' = W * w`) and `_norm_qkv_fwd_kernel` computes `qkv = rstd * (x @ W'^T)`,
   accumulating the row sum of squares from the same x tiles the MMA reads:
   x is read once and the normalized copy is never written or saved (-0.75
   GiB peak at 50M). The Function covers the whole attention sub-block so its
   backward sees `dh`: the attention epilogues store `G' = rstd * dqkv`, which
   makes the weight gradient a plain GEMM (`dW' = G'^T @ x`), and
   `_norm_qkv_dgrad_kernel` computes `dx = dh + P - (rstd^2/D) x rowsum(x P)`,
   `P = G' @ W'`, in one pass over whole rows (qkv dgrad + norm backward +
   residual-gradient add). At hidden 1024 that whole-row tile re-reads W'
   every 32 rows and loses to GEMM + norm backward (8.2 vs 6.0 ms/layer), so
   wider models use the two-pass form; the fused forward wins at both widths.
   Numerics: closer to an fp32 reference than the unfused path for the block
   output and every gradient (the normalized input is never rounded to bf16).
2. **Attention backward:** the `delta = rowsum(dO * O)` preprocess (0.5
   ms/layer, bandwidth-bound) is gone. The dQ kernel loads the dO tile anyway,
   so it now runs first, computes delta itself and stores it for the dK/dV
   kernel. A tile sweep on real packed windows moved dQ to BLOCK_N=32, 3
   stages; forward and dK/dV were already at their best configs.

Per layer at 50M (bf16 trace, 424.0 -> 406.9 ms/step): norm + qkv forward
1.21 -> 0.80 ms, qkv dgrad + norm backward 1.60 -> 1.31 ms, attention
backward 4.47 -> 3.97 ms. The first tile configs of the two new kernels made
them no faster than the passes they replaced in-graph; a microbenchmark sweep
(forward 128x128x32 / 4 warps, dgrad 32 rows x 32 / 8 warps) found the above.

Throughput (5M tokens, 104 steps, steady window; one fresh compile on each
GB10; the 0.6B rows are same-box A/Bs, main and this tree back to back on
each box):

| | `0d80ecd` | this tree | |
| --- | ---: | ---: | ---: |
| dense 50M | 115.0k (427 ms/step) | **120.4k-120.7k (407 ms)** | +4.8% |
| dense 50M `--fp8-mlp` | 132.6k-133.0k (370 ms) | **139.0k-140.0k (351-354 ms)** | +5.0% |
| MoE 8x2 | 85.2k | **87.4k** | +2.6% |
| MoE 8x2 `--fp8-mlp` | 92.4k | **95.3k** | +3.2% |
| dense 0.6B | 16.5k-16.7k | **17.0k-17.2k** | +3.0-3.2% |
| dense 0.6B `--fp8-mlp` | 19.0k-19.2k | **19.5k-19.7k** | +2.4-2.5% |
| dense 50M, 2 nodes | 216k | **224k** (1.86x) | +3.5% |

One earlier 0.6B bf16 run of this tree measured 16.1k with the same GEMM
autotune picks as the 17.2k run on the same box; unexplained.

Quality, the 4,100-step parity protocol (final held-out loss; training time):

| | `0d80ecd` | this tree |
| --- | ---: | ---: |
| bf16 | 0.8791, 0.8775 (1,758 s) | 0.8809, 0.8771 (1,673 s) |
| `--fp8-mlp` | 0.8757, 0.8761, 0.8762, 0.8843 (1,537 s) | 0.8767 (1,459 s) |

Means 0.8783 vs 0.8790 (bf16): the two runs of each tree differ by more
than the trees do.

## 2026-10-01 — Triton attention replaces flash-attn on the default path

Flash-attn was 27% of the fp8 step, and its main kernels were already
efficient (~55 TFLOP/s); the waste was around them. The backward spent 2.4
ms/layer outside its main kernel: `dot_do_o` (D = rowsum(dO*O) plus zeroing an
fp32 dQ accumulator), the fp32 -> bf16 dQ conversion, and the dK/dV sum over
each GQA group. Then our own kernel re-read dq/dk to apply the RoPE + qk-norm
backward. `--triton-attention` (default on) replaces flash-attn on the fused
q/k-norm + RoPE path with four Triton kernels in `train.py`:

- forward: online-softmax varlen causal attention (GQA by kv-head index),
  base-2 LSE; matches flash-attn's speed (1.20 vs 1.23 ms per layer).
- backward: a delta preprocess, a dK/dV kernel that owns one kv head and loops
  over its query heads (native GQA: nothing to sum), and a dQ kernel that writes
  bf16 directly (no fp32 accumulator, no atomics, no conversion). Both epilogues
  apply the RoPE + qk-norm backward and write d(pre-norm q/k) straight into
  `dqkv`, with deterministic per-program norm-weight partials, so the separate
  q/k-norm backward kernel is gone. P is recomputed twice (~1.4x the main
  kernel's FLOPs) and the whole backward is still faster: 4.3 vs 5.6 ms before
  the fusion. The backward is now bit-deterministic.
- numerics match flash-attn: errors against an fp32 reference are within
  1.5x of flash-attn's on every output and gradient.

The forward q/k-norm + RoPE stays a separate pass: fusing it would re-normalize
and re-rotate every K tile once per query block that reads it, with RoPE table
gathers costing ~1-2 GB of L2 traffic per step.

Inductor pitfalls hit on the way (both cost a full 100 MB copy per layer): a
user Triton kernel that writes into a *view* makes inductor clone the view's
base, and so does passing one buffer to a kernel as two mutable arguments --
kernels get whole tensors plus column offsets, one mutable output each. And
splitting the inner-loop dots into two half-width (K = 64) products to get the
rotate-half pairs cost ~20%: the accumulator is split once, in the epilogue.

Throughput (5M tokens, 104 steps, steady window; the `f3226a8` column and the
dense `--fp8-mlp` row are one fresh compile on each GB10, the rest one run):

| | flash-attn (`f3226a8`) | `--triton-attention` | |
| --- | ---: | ---: | ---: |
| dense 50M | 106.4k (462 ms/step) | **115.0k (427 ms)** | +8.1% |
| dense 50M `--fp8-mlp` | 121.1k-121.3k (405 ms) | **132.6k-133.0k (370 ms)** | +9.5% |
| MoE 8x2 | 80.0k-80.4k | **85.2k** | +6.2% |
| MoE 8x2 `--fp8-mlp` | 87.8k-88.1k | **92.4k** | +5.0% |
| dense 0.6B | 15.3k-15.5k | **16.5k** | +7% |
| dense 0.6B `--fp8-mlp` | 17.4k-17.7k | **19.3k** | +9.6% |
| dense 50M, 2 nodes | 204k | **216k** (1.88x) | |

Quality, the 4,100-step parity protocol (final held-out loss): bf16 0.8791 vs
0.8810 with flash-attn. With `--fp8-mlp`, flash-attn gave 0.8762 twice and this
path 0.8843, 0.8757 and 0.8761: the first run fell behind by end of warmup
(1.378 at step 410, the worst of any run) and never recovered, while the other
two track flash-attn within 0.0005 at every checkpoint -- an unlucky trajectory
rather than a systematic shift (it was not the GB10: a repeat on the same box
gave 0.8761).

`--no-triton-attention` restores flash-attn varlen; the unfused
(`--no-fused-qk-rope`) path keeps using it.

## 2026-10-01 — `--fp8-mlp` extends to MoE experts

`_FP8Experts` is the MoE twin of `_FP8MLPBlock`: the same fp8 storage
(`x`, `gu`, `h` e4m3; `d_gu` e5m2), delayed per-tensor scales and epilogue
placement of the SwiGLU backward, as grouped kernels whose programs find their
expert from the routing offsets. The gather into expert order is fused with the
e4m3 quantization of `x`; expert weights get per-expert e4m3 copies (fp32
masters and gradients). The router, the sort and the router-weighted top-k
combine stay bf16, so routing decisions never see fp8 noise. Same flag:
`--fp8-mlp` now covers dense MLPs and experts.

Grouped-specific findings:

- An arbitrary per-expert `row_start` makes token-contiguous loads unprovably
  aligned, and a row-boundary mask that varies inside a contiguous group
  forces scalar loads: the first gate_up weight-gradient kernel took 17.6 ms.
  Loops now start on a block boundary and the weight gradient reads `x` row
  major (1.9 ms).
- Single layers are routinely very unbalanced (one captured layer sent 49% and
  35% of its tokens to two experts; the logged router stats average this
  away). The down-proj weight gradient therefore splits every expert into
  4,096-row chunks accumulated with fp32 atomics (1.79 -> 1.37 ms on that
  layer) -- its summation order, like flash-attn's backward, is not
  run-to-run deterministic. DDP ranks still agree bit for bit (the gradients
  are all-reduced).
- `torch._scaled_grouped_mm` is limited to sm_90/sm_100, so the grouped dgrad
  stays in Triton (1.5 ms vs cuBLAS's 1.0 ms for the dense equivalent); that
  and the routing/combine and Muon cost of 164M parameters, which fp8 does not
  touch, are why MoE gains less than dense.

| MoE 8x2 | `143fab2` (bf16) | `--fp8-mlp` | |
| --- | ---: | ---: | ---: |
| steady window tok/s | 80.0k-80.4k (612-614 ms/step) | **87.8k-88.1k (558-560 ms/step)** | +9.6% |
| peak alloc | 18.10 GiB | 13.78 GiB | -24% |

Quality, the 4,100-step parity protocol on the MoE default (held-out loss):

| step | 410 | 820 | 1230 | 1640 | 2050 | 2460 | 2870 | 3280 | 3690 | 4100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 1.2929 | 1.0735 | 1.0053 | 0.9629 | 0.9322 | 0.9069 | 0.8865 | 0.8710 | 0.8598 | 0.8529 |
| `--fp8-mlp` | 1.2869 | 1.0726 | 1.0031 | 0.9609 | 0.9298 | 0.9051 | 0.8846 | 0.8693 | 0.8581 | 0.8514 |

Ahead at every checkpoint, as with dense; router healthy (no unused experts).
Dense `--fp8-mlp` throughput is unchanged (121.1k-121.3k).

Also fixed (`143fab2`): the fp8 guard read `block.mlp.down_proj` before
checking `is_sparse`, which crashed every MoE model with or without the flag;
a regression test now trains a mixed dense/MoE model with the flag off and on.

## 2026-10-01 — `--fp8-mlp`: fp8-storage dense MLP (opt-in)

At dim 512 the MLP kernels are bandwidth-bound on their activations, not
their weights (a weight is ~3 MB; `gu`, `h` and their gradients are
75-450 MB per layer), so fp8 pays only if the *activations* and *activation
gradients* live in fp8 end to end. `_FP8MLPBlock` replaces the whole
post-attention sub-block (RMSNorm -> SwiGLU MLP -> residual):

- forward: RMSNorm writes `x` straight to e4m3 (row-major for the GEMM, plus
  a token-contiguous copy for the weight gradient); the fused SwiGLU GEMM
  (fp8 MMA) writes `gu` and `h` in e4m3; the down projection (fp8 MMA) adds
  the residual in its epilogue.
- backward: the down-proj dgrad runs the SwiGLU backward in its epilogue and
  writes `d_gu` once, in e5m2 (`dh` is never stored; with fp8 storage this is
  cheaper than the bf16 design's recompute-in-every-consumer); gate_up dgrad is
  a cuBLAS fp8 GEMM (`_scaled_mm`), gate_up and down wgrad are Triton fp8
  GEMMs (the down wgrad quantizes `dy` to e5m2 in registers); one kernel does
  the RMSNorm backward + residual gradient.
- scaling: delayed per-tensor power-of-two scales with one binade of
  headroom; kernels record each tensor's amax with atomics and the trainer
  rolls them into the next step's scales after the prewarm step and every
  optimizer step. Master weights stay fp32 (an e4m3 copy per call); weight and
  norm-weight gradients are fp32. Validation and export use the bf16 path.

fp8 MMA on GB10 wants both operands contiguous along the reduction: the
gate_up dgrad takes a transposed copy of the (tiny) fp8 weight, the wgrad a
transposed copy of fp8 `x` written by the norm kernel. Block-scaled MXFP8
(`tl.dot_scaled`) is slower than bf16 on sm_121 in Triton 3.7 (emulated), so
the scaling is per tensor.

Throughput, same protocol as below (5M tokens, 104 steps, seed 0, steady
window over the second half, fresh compile per run), one run per tree on each
GB10 (alice, bob):

| | `b9f2292` (bf16) | `--fp8-mlp` | |
| --- | ---: | ---: | ---: |
| dense 50M | 106.4k-106.7k (461 ms/step) | **121.2k (405 ms/step)** | +13.7% |
| dense 0.6B | 15.3k-15.5k | **17.4k-17.7k** | +14% |
| dense 50M, 2 nodes | 204k aggregate | **232k aggregate** (1.91x) | +13.7% |
| peak alloc 50M / 0.6B | 13.96 / 63.2 GiB | 10.26 / 49.8 GiB | |

(MoE experts gained the fp8 path in the next entry.)

Quality, same 4,100-step parity protocol as the 2026-09-30 entry
(held-out loss; `b9f2292` bf16 vs this tree):

| step | 410 | 820 | 1230 | 1640 | 2050 | 2460 | 2870 | 3280 | 3690 | 4100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 1.3692 | 1.0989 | 1.0297 | 0.9878 | 0.9573 | 0.9332 | 0.9137 | 0.8986 | 0.8876 | 0.8810 |
| fp8 fake-quant (just-in-time scales) | 1.3604 | 1.0966 | 1.0266 | 0.9855 | 0.9551 | 0.9315 | 0.9120 | 0.8971 | 0.8862 | 0.8799 |
| `--fp8-mlp` | 1.3396 | 1.0897 | 1.0234 | 0.9824 | 0.9523 | 0.9286 | 0.9087 | 0.8933 | 0.8824 | 0.8762 |

Full matched 1B-token run (the canonical 50M recipe, held-out val every 5%,
`b9f2292` on bob vs `--fp8-mlp` on alice): final val **0.7706 vs 0.7723**,
fp8 ahead at 19 of 20 checkpoints (behind only at 5%: 1.0743 vs 1.0721), in
**2.33 h vs 2.65 h** of training (115.8k vs 102.0k real tok/s including
validation).

| % of run | 5 | 10 | 25 | 50 | 75 | 90 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b9f2292` val | 1.0721 | 0.9729 | 0.8839 | 0.8229 | 0.7880 | 0.7763 | 0.7723 |
| `--fp8-mlp` val | 1.0743 | 0.9725 | 0.8822 | 0.8213 | 0.7868 | 0.7748 | 0.7706 |

On the 4,100-step parity run `--fp8-mlp` is ahead at every checkpoint. Not a precision effect (the real
kernels are more precise than the fake-quant emulation in several places):
a saturation count shows the forward tensors never clip, while early-training
gradient spikes in `d_gu` and `dy` do (steps 1-199: ~0.3-0.8 clipped
layer-tensors per step, up to 4.7x over range; rare after step 200) — delayed
scaling acts as elementwise gradient clipping where training is spikiest.
`FP8_HEADROOM_BINADES` trades that off. The flag stays opt-in because it
changes numerics; per-element error vs fp32 is 5-8% on every MLP output and
gradient.

## 2026-09-30 — fused q/k norm + RoPE, SwiGLU backward tiles

Kernel-level trace of the compiled 50M step (489 ms, no idle gaps): GEMMs
261 ms (the 147 ms of fused-SwiGLU GEMMs included), flash-attn 105 ms,
q/k norm + RoPE 56 ms, main RMSNorm 42 ms, optimizer 20 ms. At dim 512
everything outside attention is bandwidth-bound — the non-SwiGLU GEMMs
already run at ~190-237 GB/s — so the remaining wins are passes removed,
not faster kernels.

1. **`--fused-qk-rope` (default on), `_QKNormRoPEAttention`.** The q/k
   RMSNorm + RoPE path was 2 forward and 7 backward inductor kernels moving
   ~575 MB/layer in the backward against a ~275 MB minimum: two
   weight-gradient reductions re-read the RoPE gradient, the forward saved
   contiguous copies of pre-norm q/k that already live in `qkv`, and one
   kernel only copied dv into the dqkv buffer. Now one Triton kernel each
   way: the forward reads q/k straight out of `qkv` and writes rotated q/k +
   a per-head rstd; flash-attn writes dv directly into its slice of dqkv;
   the backward does RoPE + norm backward for every q/k head of a token block
   in one pass with deterministic per-program norm-weight partial sums.
   Attention block fwd+bwd 15.2 -> 13.3 ms/layer. Numerics: the forward is
   correctly rounded against an fp64 reference (the compiled unfused path:
   70%), and every gradient (dq, dk, dv, both norm weights) is closer to fp64
   than the unfused path's.
2. **SwiGLU backward tiles.** dgrad 64x64x32/4 warps -> 128x128x32/8 warps,
   wgrad (32, 64, 128)/4 warps -> (64, 64, 256)/8 warps: halves the per-tile
   SwiGLU-derivative recompute. Bit-identical output; dgrad 1.08x dense /
   1.19x MoE, wgrad 1.07x / 1.06x. The forward's 64x64x32 was already the
   best of 49 configs.

Found along the way: inductor launches user Triton kernels with runtime
Python floats typed **fp64** (Triton's own launcher uses fp32), which made
the first fused forward 2.9x slower in-graph than standalone; float kernel
arguments must be `tl.constexpr`.

Same protocol as below (5M tokens, 104 steps, seed 0, steady window over the
second half, fresh compile per run), one run per tree on each GB10:

| | dense 50M | MoE 8x2 | 0.6B | peak alloc |
| --- | ---: | ---: | ---: | --- |
| `cbb60d6` | 99.6k (493 ms/step) | 74.8k-74.9k (656 ms) | 14.6k-14.8k | unchanged |
| + SwiGLU tiles only | 100.8k-100.9k (+1.2%) | | | |
| 2 nodes (alice + bob), dense | | | | 192k -> **204k aggregate** (1.91x) |
| + fused q/k norm + RoPE | **106.7k-106.8k (+7.2%, 460 ms)** | **80.1k-80.3k (+7.1%, 612 ms)** | **15.3k-15.5k (+4.5%)** | 13.96 / 18.10 / 63.2 GiB |

Matched dense run, `cbb60d6` (bob) vs this tree (alice): the 1B-token
schedule truncated at 4,100 steps (~200M tokens, `--max-train-steps 4100`),
held-out `fineweb_10m_val_fixed_seed0` every 410 steps. This tree is ahead or
tied at every checkpoint and trains the 4,100 steps 7.1% faster
(1,884 s vs 2,027 s):

| step | 410 | 820 | 1230 | 1640 | 2050 | 2460 | 2870 | 3280 | 3690 | 4100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbb60d6` val | 1.3744 | 1.1010 | 1.0305 | 0.9878 | 0.9581 | 0.9342 | 0.9144 | 0.8993 | 0.8883 | 0.8817 |
| this tree | 1.3692 | 1.0989 | 1.0297 | 0.9878 | 0.9573 | 0.9332 | 0.9137 | 0.8986 | 0.8876 | 0.8810 |

Measured and not adopted: fp8 GEMMs at dim 512 (`_scaled_mm` is 1.25-2x
faster per GEMM, saving at most ~74 ms/step, but operand quantization costs
~143 ms/step even with delayed scaling, and fp8 dgrad would re-materialize
`d_gate_up`); a custom flash-attn build (its main backward kernel already
runs at ~55 TFLOP/s; the recoverable ~3.5% is in side passes — the GQA
dk/dv sum and fp32 dq conversion — that need a patched FA2 extension).

## 2026-08-23 — GB10 throughput optimization (dense 50M and MoE 8x2)

Two parallel optimization sessions on top of `40096c0`, merged here. The
training recipe is unchanged: whole-document no-split packing, data schedule,
resume fingerprint, checkpoint layout and HF export are all as before; every
change is at the kernel / overhead level, and the defaults still train the
same model (verified with matched 1B-token runs below).

Protocol for single-node numbers: one GB10, `fineweb_1b.jsonl`, seed 0,
`--target-tokens 5000000` (104 steps of 49,152 tokens), steady window tok/s
over the second half of the run, compile mode `default`,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

| | dense 50M | MoE 8x2 | peak alloc |
| --- | ---: | ---: | --- |
| `40096c0` | 83.7k | 59.3k | 14.08 / 18.13 GiB |
| + attention / optimizer changes (A1-A5) | 88.4k (+5.6%) | 65.2k (+10.0%) | unchanged |
| + MoE dispatch, GEMM autotune, fused SwiGLU (B1-B5) | **96.8k-99.3k (+16-19%)** | **72.4k-74.5k (+22-25%)** | 13.9-14.05 / 18.1 GiB |
| 2 nodes (alice + bob), dense | ~140k before | **192k aggregate**, rank checkpoints bit-identical | |

Dense numbers vary by about ±1% between compiles (GEMM autotuning picks can
differ from one benchmarking pass to the next), so they are quoted as ranges.

### Matched 1B-token runs (base vs this tree, same seed/data/flags, validation on `fineweb_10m_val_fixed_seed0` every 5%)

| path | base final val (nats/byte) | optimized final val | base wall / real tok/s | optimized wall / real tok/s |
| --- | ---: | ---: | ---: | ---: |
| MoE 8x2 | 0.7443 | 0.7434 | 4.91 h / 56.6k | 3.92 h / 70.9k |
| dense 50M | 0.7737 | 0.7717 | 3.48 h / 79.8k | 2.96 h / 94.0k |

Validation loss tracks within 0.001-0.004 nats at every 5% checkpoint on both
paths (the optimized tree is marginally ahead throughout).

### Session A: attention, forward/backward, optimizer

1. **flash-attn varlen traced inside the compiled graph.** flash-attn 2.8
   registers its varlen kernels as torch custom ops, so the per-layer
   `@torch._dynamo.disable` island is gone: one graph per forward/backward
   (1 unique graph across varying document counts; `cu_seqlens` stays
   `mark_dynamic`). +2.4% dense.
2. **Host-side per-step global token counts.** Every rank knows the whole
   packed schedule, so the global real-token count of each DDP step is a
   constant: no per-step all_reduce and no `.item()` sync between backward
   and the optimizer. +0.5%.
3. **Triton batched GEMM for Muon's Newton-Schulz.** cuBLAS's batched bf16
   heuristics on sm_121 pick 32x32 wmma kernels for the NS products
   (19-34 TFLOP/s) and `baddbmm` copies its bias matrix into the output
   first; a small Triton kernel computing `alpha*A@B + beta*C` with fp32
   accumulation runs them at 51-64 TFLOP/s, bit-identical to cuBLAS. Tile
   configs are derived from the shape (never autotuned) so DDP ranks stay
   bit-identical; cuBLAS fallback off-CUDA. Optimizer step 33 -> 22 ms
   (dense), 133 -> 73 ms (MoE).
4. **Nesterov update staged straight into the bf16 NS buffer** and
5. **fused momentum + Nesterov Triton pass** (bit-identical to the two-pass
   `torch.lerp` version; torch path kept as fallback). Optimizer step
   22 -> 17.8 ms (dense), 73 -> 61 ms (MoE).

Not adopted (measured): cuDNN attention (jagged-NT SDPA cannot train in
torch 2.12; the THD `aten::_cudnn_attention_forward` call hangs); torch's
built-in FA2 (same speed); SYRK-style symmetric NS products (3-5%, not
worth a second kernel); cuBLASLt / fp16 / layout changes for the NS bmm.
A custom sm_121 build of flash-attn 2.8.3 with 8 forward / 11 backward
`kernel_traits` variants showed the stock backward config is already the
best that fits GB10's 99 KB shared memory (the 4.7x bwd/fwd ratio is
structural); the forward could gain 9% (~0.3% of a step) by taking FA2's
sm8x 64x64 path on cc 12.x — left as an upstream suggestion.

### Session B: MoE dispatch, GEMM selection, fused SwiGLU

1. **Gather-only expert dispatch** (`_GatherTopK` / `_CombineTopK`): the
   sort-based `index_put_(accumulate=True)` backward and the scatter combine
   become gathers by the inverse permutation. +3.6% MoE.
2. **One packed all-reduce** in `global_load_balancing_loss` (was four).
3. **`--autotune-gemm` (default on).** Inductor's `is_big_gpu()` gate
   (>= 68 SMs) silently disabled Triton GEMM templates on the 48-SM GB10, so
   `mode="max-autotune"` never tried them (hence the old "max-autotune is
   slower" note). With the gate bypassed and only GEMM autotuning enabled,
   Triton wins the output-heavy shapes (gate_up 2.02 vs 2.70 ms, down-proj
   `addmm` 1.24 vs 1.74 ms) and cuBLAS keeps the K=49152 weight gradients.
   +4.3% dense. First uncached compile +20-30 s. Use `--no-autotune-gemm` on
   heterogeneous nodes.
4. **`--fused-swiglu` (default on).** Triton grouped GEMM with the SwiGLU
   epilogue for the dense MLP (E=1) and the experts (E=8, stock weight
   layout), Triton grouped dgrad / down-proj / wgrad kernels with device-side
   offsets (`torch._grouped_mm` on sm_121 is a host-synchronizing per-expert
   cuBLAS loop), and
5. **SwiGLU derivative evaluated inside the dgrad/wgrad GEMM prologues**, so
   the `d_gate_up` buffer and its ~755 MB/layer pass disappear. Rounding
   points match the unfused path. +11-12% on both paths over (3).

Dead ends (don't repeat): coordinate-descent tuning (no change), custom
RMSNorm / qk-norm+RoPE kernels (inductor's are at bandwidth), hand-written
dispatch gather/scatter kernels, FlexAttention with document block masks
(slower than FA2), inductor's own Triton grouped_mm template (TMA, loses to
aten on these shapes), padding the lm_head to 264/320.

### Measured GB10 (sm_121) facts worth keeping

- bf16 cuBLAS GEMM 55-77 TFLOP/s at the default shapes; ~220 GB/s device
  bandwidth; at dim 512 every elementwise pass is bandwidth-bound.
- cuBLAS batched bf16 `bmm`/`baddbmm` is mis-tuned (see A3); cuBLAS `addmm`
  with a full-matrix bias is 1.8-2.5x slower than `mm` + add.
- Inductor refuses Triton GEMM templates below 68 SMs unless `is_big_gpu()`
  is bypassed (B3).
- `F.grouped_mm` is the host-synchronizing fallback (DtoH + stream sync per
  call).
- With `expandable_segments:True` the first ~10-20 steps are slow while the
  allocator grows; benchmark harnesses need >= 20 warm-up steps.
- flash-attn 2.8.3 varlen custom ops trace under `torch.compile`; FA2 fwd
  1.2 ms / bwd 5.4-5.7 ms per layer at the default window.

Where the time goes now (dense, ~500 ms/step): GEMMs ~190 ms, flash-attn
~95 ms (backward 75), SwiGLU/activation traffic ~60 ms, norms/RoPE ~50 ms,
optimizer 18 ms. The remaining headroom without changing the recipe is
mostly the FA2 backward kernel and bf16 activation traffic the recipe
requires.
