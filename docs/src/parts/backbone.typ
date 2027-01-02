== Approach
- Profiled one decode step first: matrix multiplies 60%, attention 25%, small elementwise ops 14%.
- *CUDA graph* for decode, with static buffers for every cache and state; the position lives on the GPU so each step just replays the graph.
- *Decode attention kernel* (split-K, as in Flash-Decoding): each K/V block is loaded once for the 4 query heads that share it, then a second kernel merges the pieces.
- *No extra memory:* prefill writes straight into the static caches, so the largest case (batch 64, context 1024) fits in 6.7 GB.

== Results
- End-to-end passes: 98.66% top-1 agreement (limit 98%), *2.2x* average speedup.
- Attention at batch 1, context 4096: 323 µs with PyTorch SDPA, 43 µs with our kernel.
- Graph and normal decode give the same top-1 at every position tested.

== Agreement study
- Swapping each kernel for the reference one does not change agreement meaningfully.
- Every mismatch is a near-tie in the base model (top two logits one bf16 step apart), so no approximate tricks such as fp8 were used.

*Credits.* Flash-Decoding (Dao et al., 2023); `rmsnorm_zc`, `rotate_half`, `Cache` and the prefill path come from the organisers' `model.py`.
