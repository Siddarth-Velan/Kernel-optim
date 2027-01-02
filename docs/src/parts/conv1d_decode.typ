== Approach
- One thread per channel, 128 channels per program.
- The 4-entry state is shifted in place and the new input appended, in one pass with no temporary tensor.
- The weighted sum is done in fp32 in the same order as the reference, then SiLU, then stored as bf16.

== Results
- 11/11 correctness cases pass, state exact.
- *4.2x* average speedup. At batch 1 the time is mostly launch overhead, which the CUDA graph in the backbone removes.

== Possible next step
- Fuse it with the GDN decode step to save one launch per layer.

*Credits.* Structure follows the organisers' `examples/triton_conv_decode`; written for this submission.
