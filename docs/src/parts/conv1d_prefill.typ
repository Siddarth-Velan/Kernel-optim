== Approach
- Each program computes a tile of 16 time steps by 128 channels.
- The causal convolution (4 taps) is four shifted, masked loads; masking gives the zero padding without building a padded copy.
- Accumulate in fp32, apply SiLU, store bf16 once.
- Only the program with the last time block writes the conv state, so there is no race and the state is exact.

== Results
- 10/10 correctness cases pass, state exact.
- *27.0x* average speedup; about 330 GB/s on the longest input.

== Notes
- Triton needs a variable to keep one type across an `if`; the state-copy branch uses its own index variable.

*Credits.* Own implementation; semantics from the organisers' reference.
