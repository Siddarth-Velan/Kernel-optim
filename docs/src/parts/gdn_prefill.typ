== Approach
- Chunked (WY) form of the delta rule with chunks of 32 tokens, split into two Triton kernels.
- *Kernel 1* (all chunks in parallel): normalise $q, k$, compute the gates, build the in-chunk matrix $A$, invert $I + A$, and write $u$ and $w$.
- *Kernel 2* (chunks in order): keeps a $128 times 32$ slice of the state in registers, writes the outputs, and stores the final state once.
- The inverse uses forward substitution on two $16 times 16$ blocks at once, then an exact formula joins them.
- The large matrix products use tf32; the small joining products use full fp32.

== Results
- 10/10 correctness cases pass, including real activations.
- *3.3x* average speedup.

== What went wrong along the way
- All fp32 products: no speedup, because tensor cores were not used.
- Inverse by repeated squaring: faster, and passed random tests, but failed on real text (errors around $10^7$). Replaced by substitution.
- Recomputing $q, k$ in kernel 2 instead of storing them saved time and 1 GB of memory.

*Credits.* Chunked form from Yang et al., "Gated Delta Networks" (ICLR 2025), as in the organisers' reference.
