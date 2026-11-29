# Dataset specification

## Private cohort used in the historical experiment

The historical paired development pool contained 192 patients: 154 training patients
and 38 validation patients after a stratified split. The paired test cohort contained
54 patients: 4 high-risk, 43 low-risk, and 7 no-lesion cases. These counts may be
reported, but identifiers and patient-level rows must remain private.

## Class mapping

| Directory | Label | Diagnosis |
| --- | ---: | --- |
| `class_1` | 0 | High-risk lesion |
| `class_2` | 1 | Low-risk lesion |
| `class_3` | 2 | No lesion / normal |

## Local directory layout

```text
data/
  frames/
    train/<class>/<deidentified_patient>/*.png
    test/<class>/<deidentified_patient>/*.png
  masks/<globally_unique_frame_name>.png
  audio/<class>/<deidentified_patient>.mp3
splits/
  train.txt
  val.txt
  test.txt
weights/
  padsnet.pth
```

Each split row contains a relative video directory followed by the integer label:

```text
class_1/patient_0001 0
class_2/patient_0002 1
class_3/patient_0003 2
```

Use the same de-identified key for the video directory and corresponding audio file.
The audio and video must come from the same patient, but they do not need to be
temporally synchronized.

## Video preprocessing

- Input windows contain 32 RGB frames.
- Frame stride is 1 and the historical sliding-window step is 16.
- Frames are resized to 224 x 224.
- PADSNet receives RGB frames, vocal-fold masks, and an 8-dimensional bilateral
  distance feature for each frame.
- A maximum of 64 patient video tokens is retained for fusion.

## Audio preprocessing

- Audio is resampled to 16 kHz.
- The whole phrase is represented by an 80-bin log-Mel view with 800 target frames.
- Up to three six-second waveform chunks are processed by WavLM.
- The name-bearing phrase region can be masked to reduce identity memorization.
- Clinical acoustic descriptors are computed locally and are never committed.

## Split rules

1. Split strictly at the patient level before creating video windows.
2. Keep every window and every recording from one patient in the same partition.
3. Audit normalized patient identifiers and resolved audio paths across partitions.
4. Do not select checkpoints using the test set.
5. Do not publish real split files, even when the media itself is withheld.

