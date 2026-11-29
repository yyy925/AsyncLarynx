# Paired Audio-Visual Laryngeal Diagnosis

This repository contains the source code for the paired audio-visual diagnosis model
referred to as **early V15** in the development project. The released method operates
on paired, asynchronously acquired laryngoscopy videos and fixed-phrase outpatient
speech. It predicts one patient-level label: high-risk lesion, low-risk lesion, or
no lesion.

The release does not include clinical data, patient identifiers, split lists, cached
features, trained checkpoints, or patient-level predictions.

## Method overview

1. PADSNet encodes 32-frame laryngoscopy windows into visual evidence tokens.
2. A pathology-aware WavLM-ECAPA encoder converts the complete spoken phrase into
   acoustic evidence tokens and combines them with clinical acoustic descriptors.
3. Separate learned-query resamplers map variable-length video and audio token sets
   to six tokens per modality.
4. A patient-interaction transformer exchanges information between the resampled
   modality tokens.
5. Qwen3-0.6B receives the projected patient tokens and a diagnostic prompt. The
   Qwen backbone is frozen; LoRA is inserted into Q/K/V/O projections in its last
   four layers.
6. A diagnosis token is classified jointly with text-conditioned class anchors.

The modalities belong to the same patient but are not temporally synchronized. The
model therefore performs patient-level semantic fusion rather than frame-to-phoneme
alignment.

## Repository layout

```text
src/paired_av/
  models/       audio encoder, query resampler, Qwen-LoRA fusion, PADSNet adapter
  data/         audio processing, pairing, split, and token-cache utilities
  engine/       training and patient-level evaluation
  cli/          command-line entry points
configs/        architecture and training configuration
docs/           dataset, privacy, and release documentation
examples/       synthetic split-file examples only
tests/          architecture and publication-safety checks
```

## Installation

Python 3.10 is recommended. Install PyTorch and torchaudio for the CUDA version used
on your system, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`.

PADSNet is an external dependency. The adapter is pinned to commit
`37d55d17cdc66577d7a5112d0d64a95da5f7ef29`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_padsnet.ps1
```

or on Linux/macOS:

```bash
bash scripts/setup_padsnet.sh
```

The scripts clone [PADSNet](https://github.com/yyy925/PADSNet) into
`third_party/PADSNet`. You may instead set `PADSNET_ROOT` to an existing checkout.

## Private data layout

The expected local layout is described in [docs/DATASET.md](docs/DATASET.md). Keep
all clinical data outside Git or under the ignored `data/` directory. Split entries
must use de-identified sample identifiers.

## Training

Train the pathology-aware audio encoder:

```bash
python -m paired_av.cli.train_audio \
  --audio-root data/audio \
  --train-split-file splits/train.txt \
  --val-split-file splits/val.txt \
  --save-dir outputs/audio
```

Place a trained PADSNet checkpoint at `weights/padsnet.pth`, then train the paired
fusion model:

```bash
python -m paired_av.cli.train_fusion \
  --stage all \
  --data-root data/frames/train \
  --mask-root data/masks \
  --audio-root data/audio \
  --train-split-file splits/train.txt \
  --video-checkpoint weights/padsnet.pth \
  --audio-checkpoint outputs/audio/best_audio_model.pth \
  --save-dir outputs/fusion
```

The first run downloads `microsoft/wavlm-base-plus` and `Qwen/Qwen3-0.6B` from
Hugging Face unless local-only flags are supplied.

## Evaluation

```bash
python -m paired_av.cli.evaluate_fusion \
  --data-root data/frames/test \
  --mask-root data/masks \
  --audio-root data/audio \
  --split-file splits/test.txt \
  --video-checkpoint weights/padsnet.pth \
  --audio-checkpoint outputs/audio/best_audio_model.pth \
  --checkpoint-dir outputs/fusion \
  --save-dir outputs/evaluation
```

Checkpoint selection must be based on validation Macro-F1. Running evaluation over
multiple test checkpoints is provided for diagnostics and must not be used to select
the reported test model.

## Local validation

Run the source-level tests and the publication-safety audit before publishing:

```bash
python -m unittest discover -s tests -v
python scripts/audit_release.py
```

## Reference result

The locked historical early-V15 checkpoint achieved an accuracy of `0.9259` and a
Macro-F1 of `0.8893` on 54 paired test patients. These aggregate values are included
for context only. The checkpoint and patient-level predictions are not distributed.

## Reproducibility boundary

The code preserves the early-V15 computation and hyperparameters, but a public user
must provide independently authorized data and trained expert checkpoints. Exact
numerical reproduction also depends on the private patient split and preprocessing
assets, which are intentionally not published. See
[docs/PUBLIC_RELEASE_AUDIT.md](docs/PUBLIC_RELEASE_AUDIT.md).

The public PADSNet commit is used as an external dependency. It is not a vendored
copy of the historical workstation source tree, so checkpoint compatibility and
preprocessing equivalence must be verified before any future weight release.

## License status

No license is granted by this draft release directory. Add an owner-approved license
before publishing the repository if reuse or redistribution is intended. Third-party
models remain governed by their own repositories and model-card licenses.

