== Approach
- One Triton program per row; each row is 128 contiguous values, so loads are coalesced and need no mask.
- Load bf16, do everything in fp32 (mean of squares, rsqrt, weight, SiLU gate), store bf16 once.
- The 128 weights are shared by all rows and loaded once per program.
- Replaces about six separate PyTorch kernels with one pass over the data.

== Results
- 16/16 correctness cases pass.
- *5.0x* average speedup, up to *7.4x* on large inputs (about 280 GB/s, near the memory limit).
- Small inputs are limited by launch time, so the speedup there is about 3x.

== Notes
- An early version loaded the weights with row offsets and read out of bounds; fixed by using column offsets.

*Credits.* Own implementation; the formula comes from the organisers' reference.
