#import "style.typ": *
#set document(title: "GPU Optimisation Track: Technical Report", author: author)
#show: base
#set heading(numbering: (..n) => if n.pos().len() == 1 { str(n.pos().first()) + "." })
#titleblock("GPU Optimisation Track: Technical Report", "IICPC Winter AI Hackathon")

= Summary
- Five Triton kernels and a CUDA-graph backbone for the Gated DeltaNet hybrid model.
- All kernels pass every correctness case; end-to-end passes with 98.66% top-1 agreement (limit 98%).
- Speedups over the baseline (laptop RTX 5060; scoring runs on an L4):
  - gdn_prefill *3.3x*, gdn_decode *5.0x*, gated_rmsnorm *5.0x*
  - conv1d_prefill *27.0x*, conv1d_decode *4.2x*
  - end-to-end *2.2x*
- Code: `solution.py` in the submission repository.

#for n in ("gdn_prefill", "gdn_decode", "gated_rmsnorm", "conv1d_prefill", "conv1d_decode", "backbone") [
  = #n
  #include "parts/" + n + ".typ"
]
