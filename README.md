# Gated DeltaNet Kernel Challenge: submission

IICPC Winter AI Hackathon 2026, GPU Inference Optimisation track.

## Contents
- `solution.py`: the five kernels (Triton), a decode attention kernel, and the backbone (CUDA-graph decode).
- `docs/<kernel>.pdf`: one-page description of each optimised kernel, plus `docs/backbone.pdf`.
- `LOG.md`: development log with measurements. `results/`: evaluator reports at each milestone.

## Run
Place this directory inside the organisers' handout, next to `evaluate.py`, then:

    pip install -r requirements.txt          # the handout's requirements
    python evaluate.py my_submission         # add --share-weights on GPUs with 8 GB or less

## Status (laptop RTX 5060, `--quick`; scoring runs on an L4)
| part | implementation | speedup |
|---|---|---|
| conv1d_prefill | Triton, 16 x 128 tiles, shifted masked loads | 27.0x |
| conv1d_decode | Triton, one thread per channel, in-place shift | 4.2x |
| gdn_prefill | Triton, chunked (WY) delta rule, two kernels | 3.5x |
| gdn_decode | Triton, 128 x 32 state slice held in registers | 4.8x |
| gated_rmsnorm | Triton, one program per row | 5.4x |
| backbone | CUDA-graph decode, static buffers, split-K decode attention | 2.28x end-to-end, top-1 98.66% |

## Credits
- gdn_prefill follows the chunkwise (WY / UT-transform) form of the delta rule from Yang et al.,
  "Gated Delta Networks" (ICLR 2025), the same algorithm as the organisers' `reference.py`.
- The decode attention kernel uses the split-K ("flash-decoding") approach with an online softmax.
- conv1d_decode follows the structure of the organisers' `examples/triton_conv_decode`.
- The backbone reuses `rmsnorm_zc`, `rotate_half`, `Cache` and the prefill path of the organisers' `gdnbench/model.py`.
