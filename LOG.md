# Development log

Measured with `python evaluate.py my_submission --quick --share-weights` on a laptop RTX 5060 (8 GB) unless stated.
Scoring GPU is an NVIDIA L4; laptop numbers are indicative only.

## 2026-12-21: setup
- Python 3.12, torch 2.14.0 (same as the scoring image), Triton 3.8.
- Baseline vs itself: every kernel 1.00x, end-to-end correct.

## 2026-12-23: gated_rmsnorm
- One Triton program per row of 128; load x, z as bf16, compute in fp32, store bf16.
- 16/16 correct, 5.3x average (9.7x at 262,144 rows).

## 2026-12-24: gdn_decode
- One program per (sequence, head, block of 32 value columns). Columns of the state are independent,
  so each program loads its 128 x 32 slice once, does decay, read, delta, write and output in registers,
  and stores it once.
- 11/11 correct, 4.9x average. At B = 256 it moves 537 MB in 1.63 ms, about 330 GB/s (~85% of the
  laptop's peak bandwidth).
- End-to-end with both kernels: correct (top-1 agreement 98.8%), decode 1.5x to 1.8x.
- Finding: an exact PyTorch re-ordering of RMSNorm alone gives 98.95% agreement, so ~1% below 100% is
  bf16 rounding sensitivity of the model, not a kernel bug.

## 2026-12-24: conv1d_prefill
- Tiles of 16 time steps x 128 channels; the K = 4 taps are four shifted, masked loads. Only the last
  time block writes the conv state.
- 10/10 correct, 27x (1.21 ms at 1 x 16384, ~330 GB/s).

## 2026-12-29: conv1d_decode, gdn_prefill, CUDA-graph backbone
- conv1d_decode: one thread per channel, shift the state left in place, append x, weighted sum, SiLU.
  11/11 correct, 4.2x.
- gdn_prefill: chunked delta rule in two kernels.
  - Kernel 1, one program per 32-token chunk: normalise q, k; decay and beta; build the strictly lower
    triangular system and invert it; produce u, w and the masked, decayed q k^T.
  - Kernel 2, one program per (sequence, head, 32 value columns): walk the chunks in order with the
    128 x 32 state in registers; write o and the final state.
  - A faster inverse by repeated squaring, (I + L)^-1 = (I - L)(I + L^2)(I + L^4)..., passed on random
    inputs but blew up on real activations (relative error ~1e7): highly correlated keys make the
    powers of L huge. Replaced with forward substitution on two 16 x 16 diagonal blocks at once, joined
    by one exact block formula (fp32 "ieee" dots). Stable, 10/10 correct.
  - tf32 for the large dots: errors 2.8e-3 (limit 1.5e-2), 3x faster than full fp32.
  - 3.1x at this point.
- Backbone: static buffers for ids, position, logits and every layer's conv/state/K/V; the position
  lives in a GPU tensor; K/V written with `index_copy_`; one CUDA graph per (batch, max_len), captured
  after a warm-up on a side stream. Built only when decode steps follow (max_len > T), so timed
  prefill pays nothing.
- Graph vs eager decode: same top-1 at every position tested.
- End-to-end: correct (98.66%), 2.17x; decode b1 went 1.50x -> 2.15x.

## 2026-12-31: profiling, decode attention, agreement study, memory
- Profile of one decode step at b1 ctx4096 (7.4 ms): GEMMs 60% (already ~350 GB/s, near peak),
  attention 25%, small elementwise ops 14%. Attention read 51 MB, which needs ~0.13 ms: 14x off.
- Decode attention kernel: one program per (sequence, KV head, 128-token slice); each K/V block is
  loaded once for the 4 query heads that share it; online softmax; a second kernel merges the slices.
  Reads the position from the GPU and stops there, so it works inside the graph.

  | shape | PyTorch SDPA | ours | memory floor |
  |---|---|---|---|
  | b1, ctx 4096 | 323 us | 43 us | 22 us |
  | b32, ctx 1024 | 802 us | 220 us | 176 us |
  | b64, ctx 1024 | 1553 us | 424 us | 350 us |

  Decode step: b1 ctx4096 7.37 -> 5.65 ms; b32 ctx1024 13.9 -> 10.4 ms.
- Agreement study (dev set, 1712 positions; limit 98%, i.e. at most 34 mismatches):

  | configuration | top-1 | mismatches |
  |---|---|---|
  | full submission | 98.95% | 18 |
  | any one kernel swapped back to the reference | 98.48-98.95% | 18-26 |
  | decode attention swapped back to SDPA | 98.66% | 23 |
  | all five kernels reference, graph + SDPA | 98.36% | 28 |

  No kernel costs agreement. Every mismatch is a near-tie: the base model's top two logits differ by
  exactly one bf16 step (0.125 in 17 cases, 0.0625 in one), all in decode. 13.9% of positions are
  within one bf16 step of a tie, so any implementation that is not bit-identical flips a few of them.
  Equivalent implementations scatter between 98.4% and 99.0%.
- Memory: the official decode_b64_ctx1024 scenario ran out of memory on the 8 GB laptop. Fixes:
  prefill writes K/V and the final conv/GDN states straight into the graph's static buffers
  (`state_out` argument on conv1d_prefill and gdn_prefill), old buffers are freed before a new batch,
  and gdn_prefill recomputes the decayed q, k in kernel 2 instead of storing them (1 GB less at
  64 x 1024; kernel also faster, 3.2 -> 2.76 ms at 1 x 4096).
- All kernels compile for sm_89 (L4) with shared memory under the 99 KB limit (largest 48 KB).
- Official scoring scenarios, submission only (the reference baseline does not fit in 8 GB at these sizes):

  | scenario | time | peak memory |
  |---|---|---|
  | prefill_b1_t4096 | 250 ms | 1.8 GB |
  | prefill_b8_t512 | 249 ms | 2.0 GB |
  | prefill_b8_t4096 | 2263 ms | 3.6 GB |
  | decode_b1_ctx4096 | 5.91 ms/step | 2.1 GB |
  | decode_b64_ctx1024 | 16.2 ms/step | 6.7 GB |

- Current: all five kernels correct (conv1d_prefill 27.0x, conv1d_decode 4.2x, gdn_prefill 3.5x,
  gdn_decode 4.8x, gated_rmsnorm 5.4x); end-to-end correct, 98.66%, 2.28x.
  Report: `results/2026-12-31_full_submission_laptop.json`.
