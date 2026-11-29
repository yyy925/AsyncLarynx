# Release manifest

## Included

| Area | Public content |
| --- | --- |
| Fusion model | Learned-query resampling, patient-token interaction, Qwen-LoRA decoding, text-conditioned classification |
| Audio model | Pathology-aware WavLM-ECAPA encoder, Mel and clinical-acoustic processing, training and evaluation code |
| Video integration | Adapter and setup scripts for the external PADSNet repository |
| Data pipeline | De-identified split parsing, paired-sample construction, token caching, patient-level collation |
| Experiments | Audio and paired-fusion training/evaluation command-line interfaces |
| Documentation | Installation, expected private data layout, reproducibility boundary, and publication audit |
| Tests | Synthetic architecture smoke tests and split-helper tests |

## Intentionally excluded

| Excluded material | Reason |
| --- | --- |
| Laryngoscopy frames and masks | Sensitive clinical data and excessive size |
| Speech, waveforms, and Mel files | Sensitive biometric/clinical data |
| Real train/validation/test lists | May expose patient identifiers and the private experimental partition |
| Feature and token caches | Derived patient-level data |
| PADSNet, audio, Qwen-LoRA, and fusion checkpoints | Owner requested a source-only release; files are also large |
| Patient-level predictions and embeddings | Private derived clinical information |
| Test-result files | Owner requested that prediction/result archives not be published |
| Internal manuscripts and experiment archives | Not required to execute the public implementation |

## External components

PADSNet is referenced from `https://github.com/yyy925/PADSNet.git` at commit
`37d55d17cdc66577d7a5112d0d64a95da5f7ef29`. Qwen3-0.6B and WavLM Base Plus are
resolved through Hugging Face. No third-party source or weights are redistributed by
this directory.

## Publication decision

This directory is suitable for a source-only GitHub repository after the owner adds
an explicit repository license and performs a final clinical-data-governance review.
The absence of a license means third parties do not automatically receive permission
to reuse or redistribute the code.
