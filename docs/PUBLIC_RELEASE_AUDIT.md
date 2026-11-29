# Public release audit

## Safe to publish

- Model architecture, loss functions, training loops, and patient-level evaluation.
- Hyperparameters and aggregate cohort counts.
- Aggregate metrics and confusion matrices that cannot identify a patient.
- Synthetic split examples and synthetic unit-test tensors.
- Dependency names, model identifiers, and download instructions.
- The PADSNet repository URL and pinned commit identifier.

## Do not publish

- Raw laryngoscopy frames, masks, audio, Mel tensors, or extracted feature caches.
- Any filename, directory, spreadsheet, split row, or log containing a real patient
  name, hospital identifier, visit number, phone number, or date-linked identity.
- Patient-level labels, predictions, embeddings, attention maps, or error analyses.
- Trained `.pth`, `.pt`, `.ckpt`, `.bin`, or `.safetensors` files.
- Local Hugging Face caches or third-party pretrained weights.
- Absolute workstation paths, shell history, environment tokens, or private URLs.
- Internal manuscripts, reviewer correspondence, or unpublished clinical metadata.

## Third-party components

| Component | Public handling |
| --- | --- |
| PADSNet | External dependency pinned to `yyy925/PADSNet` commit `37d55d17...`; no weights bundled. |
| Qwen3-0.6B | Downloaded by `transformers`; users must follow its model-card license. |
| WavLM Base Plus | Downloaded by `transformers`; users must follow its model-card license. |
| PyTorch/timm/Transformers | Installed from their official package channels. |

The audited PADSNet commit did not contain a `LICENSE` file at packaging time. Because
PADSNet is referenced rather than vendored, this repository does not attempt to grant
rights over it. Add explicit licenses to both repositories before inviting third-party
reuse.

## Checks performed for this package

- No model checkpoint or feature-cache file is included.
- No historical patient prediction file is included.
- No original split file is included.
- Private absolute paths were removed from Python sources.
- Public CLI help was tested for audio training/evaluation, fusion
  training/evaluation, and the sequential pipeline.
- The fusion model completed a synthetic forward/backward smoke run using the matched
  non-language transformer backend.
- The historical fusion checkpoint loaded all 187 compact tensors, including 327,680
  LoRA parameters, under the renamed public model class.
- The historical audio checkpoint loaded under the public audio class, and the public
  PADSNet implementation matched all 235 tensors in the historical video checkpoint.
- A source wheel was built successfully from `pyproject.toml`.
- The release inventory and intentional exclusions are recorded in
  `docs/RELEASE_MANIFEST.md`.

## Final checks before `git push`

1. Choose an owner-approved license.
2. Replace any temporary paper title or repository name.
3. Run `python scripts/audit_release.py`.
4. Inspect `git status` and `git diff --cached` manually.
5. Confirm that Git LFS has not staged private weights.
6. Ask the clinical data custodian to review the repository tree.

