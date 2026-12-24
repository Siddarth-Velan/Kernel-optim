# Gated DeltaNet Kernel Challenge: submission

IICPC Winter AI Hackathon 2026, GPU Inference Optimisation track.

## Contents
- `solution.py`: the five kernels (Triton) and the backbone.
- `docs/<kernel>.pdf`: one-page description of each optimised kernel.
- `LOG.md`: development log with measurements. `results/`: evaluator reports at each milestone.

## Run
Place this directory inside the organisers' handout, next to `evaluate.py`, then:

    pip install -r requirements.txt          # the handout's requirements
    python evaluate.py my_submission         # add --share-weights on GPUs with 8 GB or less

## Status
| kernel | status |
|---|---|
| gated_rmsnorm | Triton, done |
| gdn_decode | Triton, done |
| conv1d_prefill | Triton, done |
| conv1d_decode | baseline |
| gdn_prefill | baseline |
| backbone | organisers' pipeline with these kernels |

