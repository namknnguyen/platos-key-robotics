# External sources used (accessed 2026-12-05)

Numbers from these sources that appear in the report are quoted from the summaries below, which were
taken from the pages on 2026-12-05 by a fetch subagent / web search. Full pages were not archived.

## Plato's Key (Hazy Research, Stanford), 2026-11-25
URL: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
Authors: Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré. No paper or code linked from the post at access time.
What we use from it (summary of the post):
- A donor LLM's hidden state at the last subject token is mapped into a recipient LLM by one orthogonal
  Procrustes rotation plus one global scale, fitted in closed form on fewer than 5,000 shared facts, and
  swapped in at a chosen layer; weights frozen, no gradient training.
- 20 model pairs, 12 base LLMs: median transfer accuracy 41% vs 55% for within-model swaps;
  random/shuffled-rotation controls 0.6–2.2%.
- Learned alternatives (ridge, whitened rotation, trained MLP) rarely beat the rotation.
- Selecting layers by geometric similarity (mKNN) transfers poorly: geometric similarity does not imply functional transfer.

## Platonic Representation Hypothesis (Huh et al., 2024)
URL: https://arxiv.org/abs/2405.07987 — representations of different models converge toward a shared statistical model of reality.

## Closest robotics work found (search snippets only; not read in full)
- Policy Stitching, arXiv 2309.13753 — modular robot/task networks aligned with anchor-based (relative) representations for zero/few-shot transfer.
- Perception Stitching, arXiv 2406.19971 — zero-shot perception-encoder transfer with relative representations; notes approximately isometric relations between latents trained with different seeds/kinematics.
- Cross-Embodiment Skill Transfer via Latent Space Alignment, arXiv 2406.01968 — adversarial + cycle-consistency alignment of source/target latent spaces.
- UniLatent, arXiv 2611.10061 — aligns visual encoders across robots using matched end-effector poses (trained alignment).
- Platonic Representation Hypothesis on World Models, arXiv 2608.23720 — world models with different vision encoders in the same environment converge; cross-model feature mapping.
