# Reproducibility notes

The historical result was produced with a private patient-level split and trained
expert checkpoints. The public code reconstructs patient tokens directly from the
specified PADSNet and audio checkpoints and stores those tokens under `outputs/`,
which is ignored by Git.

The locked architecture uses six video queries, six audio queries, two resampler
blocks, four attention heads, one patient-interaction block, Qwen3-0.6B, and rank-8
LoRA adapters on Q/K/V/O projections of the final four Qwen layers. The historical
video sliding-window step was 16.

Random seeds reduce but do not eliminate GPU nondeterminism. Report the exact package
versions, CUDA version, PADSNet commit, Hugging Face model revisions, validation
selection rule, and patient-level class counts in every reproduced experiment.

