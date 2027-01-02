== Approach
- The kernel is memory bound: the 1 MB state per sequence per layer has to be read and written every step.
- Each column of the state updates independently, so the grid is (sequence, head, block of 32 columns).
- Each program keeps its $128 times 32$ slice of the state in registers: load once, decay, delta update, output, store once.
- $q$, $k$ normalisation and the gate and $beta$ are computed inside the kernel in fp32.
- The state stays in fp32, since the state tolerance is $10^(-3)$ and errors would build up over many steps.

== Results
- 11/11 correctness cases pass.
- *5.0x* average speedup; at batch 256 it reaches about 330 GB/s, around 85% of peak bandwidth.

== Notes
- Passing launch arguments in the wrong order caused an illegal memory access; they now follow the signature order.

*Credits.* Recurrence from Yang et al., "Gated Delta Networks" (ICLR 2025), as in the organisers' reference.
