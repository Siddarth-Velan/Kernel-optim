# Development log

Measured with `python evaluate.py my_submission --quick` on a laptop RTX 5060 (8 GB) unless stated.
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
  bf16 rounding sensitivity of the model, not a kernel bug. Leaves ~0.8% margin above the 98% limit:
  no approximations in the backbone.
- Cuda Graph optimisation might be req, checking it out

