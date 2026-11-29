"""Evaluate standalone audio checkpoints at the patient level.

No video encoder, Qwen decoder, or multimodal fusion module is constructed here.
Each recording is inferred independently; recordings belonging to the same patient
are combined by averaging class probabilities before patient-level metrics are
computed.
"""

import argparse
import csv
import glob
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from paired_av.models.audio_encoder import load_pathology_audio_checkpoint
from paired_av.data.audio_dataset import (
    PAEFAudioDataset,
    PhraseAudioProcessor,
    collect_audio_samples,
    patient_keys_from_split,
)
from paired_av.engine.audio_training_utils import forward_audio, move_batch


CLASS_NAMES = ["high-risk", "low-risk", "no-lesion"]
CLASS_NAMES_SHORT = ["High-risk", "Low-risk", "No-lesion"]


def load_audio_checkpoint_auto(checkpoint_path, device, local_files_only=None):
    return load_pathology_audio_checkpoint(
        checkpoint_path,
        device=device,
        local_files_only=local_files_only,
    )


def checkpoint_sort_key(path):
    name = os.path.basename(path)
    if name == "best_audio_model.pth":
        return (0, 0, name)
    digits = "".join(character if character.isdigit() else " " for character in name)
    values = [int(value) for value in digits.split()]
    return (1, values[-1] if values else math.inf, name)


def resolve_checkpoints(args):
    paths = []
    if args.model_path:
        paths.append(args.model_path)
    paths.extend(args.model_paths)
    if not paths:
        paths.extend(glob.glob(os.path.join(args.checkpoint_dir, args.checkpoint_pattern)))
    resolved = []
    seen = set()
    for path in sorted(paths, key=checkpoint_sort_key):
        absolute = os.path.abspath(path)
        if absolute not in seen and os.path.isfile(absolute):
            seen.add(absolute)
            resolved.append(absolute)
    if not resolved:
        raise FileNotFoundError("No audio checkpoint was found for evaluation.")
    return resolved


def checkpoint_processor(checkpoint, args):
    training_args = checkpoint.get("args", {})

    def value(name, fallback):
        return training_args.get(name, fallback)

    return PhraseAudioProcessor(
        sample_rate=int(value("sample_rate", args.sample_rate)),
        n_mels=int(value("n_mels", args.n_mels)),
        phrase_frames=int(value("phrase_frames", args.phrase_frames)),
        chunk_seconds=float(value("chunk_seconds", args.chunk_seconds)),
        num_chunks=int(value("num_chunks", args.num_chunks)),
        cache_dir=args.audio_cache_dir,
        name_mask_start=float(value("name_mask_start", args.name_mask_start)),
        name_mask_end=float(value("name_mask_end", args.name_mask_end)),
        name_mask_probability=0.0,
        mask_name_at_inference=bool(value("mask_name_at_inference", True)),
    )


def prepare_test_samples(args):
    all_samples = collect_audio_samples(args.audio_root)
    test_keys = patient_keys_from_split(args.test_split_file)
    if not test_keys:
        raise RuntimeError(f"The test split is empty or unavailable: {args.test_split_file}")
    samples = [
        sample
        for sample in all_samples
        if (sample["class_name"], sample["patient"]) in test_keys
    ]
    if args.max_patients > 0:
        selected = []
        selected_keys = set()
        for sample in samples:
            key = (sample["class_name"], sample["patient"])
            if key not in selected_keys and len(selected_keys) >= args.max_patients:
                continue
            selected_keys.add(key)
            selected.append(sample)
        samples = selected
    if not samples:
        raise RuntimeError(
            "No test audio matched the fixed patient split. Check --audio-root and "
            "--test-split-file."
        )
    matched_keys = {(sample["class_name"], sample["patient"]) for sample in samples}
    missing_keys = sorted(test_keys - matched_keys)
    class_counts = defaultdict(int)
    for class_name, _ in matched_keys:
        class_counts[class_name] += 1
    print(
        f"Audio-only test coverage: {len(matched_keys)}/{len(test_keys)} patients, "
        f"recordings={len(samples)}, classes={dict(class_counts)}"
    )
    return samples, test_keys, missing_keys


@torch.no_grad()
def infer_recordings(model, loader, device, amp_enabled):
    model.eval()
    rows = []
    embeddings = []
    for raw_batch in tqdm(loader, desc="Audio-only inference", leave=False):
        batch = move_batch(raw_batch, device)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            output = forward_audio(model, batch)
        probabilities = output["probability"].float().cpu()
        batch_embeddings = output["embedding"].float().cpu()
        for index in range(probabilities.size(0)):
            probability = probabilities[index]
            label = int(batch["label"][index].item())
            rows.append(
                {
                    "patient": raw_batch["patient"][index],
                    "audio_path": raw_batch["audio_path"][index],
                    "label": label,
                    "label_name": CLASS_NAMES[label],
                    "prediction": int(probability.argmax().item()),
                    "prediction_name": CLASS_NAMES[int(probability.argmax().item())],
                    "prob_high": float(probability[0].item()),
                    "prob_low": float(probability[1].item()),
                    "prob_no_lesion": float(probability[2].item()),
                    "confidence": float(probability.max().item()),
                    "entropy": float(output["entropy"][index].item()),
                    "margin": float(output["margin"][index].item()),
                    "audio_quality": float(batch["audio_quality"][index].item()),
                    "correct": int(probability.argmax().item() == label),
                }
            )
            embeddings.append(batch_embeddings[index].numpy())
    return rows, np.asarray(embeddings, dtype=np.float32)


def aggregate_patients(recording_rows):
    grouped = defaultdict(list)
    for row in recording_rows:
        grouped[row["patient"]].append(row)
    patient_rows = []
    for patient, rows in sorted(grouped.items()):
        labels = {int(row["label"]) for row in rows}
        if len(labels) != 1:
            raise RuntimeError(f"Conflicting labels found for patient: {patient}")
        label = labels.pop()
        probabilities = np.asarray(
            [
                [row["prob_high"], row["prob_low"], row["prob_no_lesion"]]
                for row in rows
            ],
            dtype=np.float64,
        )
        probability = probabilities.mean(axis=0)
        probability /= probability.sum().clip(min=1e-12)
        prediction = int(probability.argmax())
        entropy = float(-(probability * np.log(np.clip(probability, 1e-12, 1.0))).sum())
        sorted_probability = np.sort(probability)[::-1]
        patient_rows.append(
            {
                "patient": patient,
                "label": label,
                "label_name": CLASS_NAMES[label],
                "prediction": prediction,
                "prediction_name": CLASS_NAMES[prediction],
                "prob_high": float(probability[0]),
                "prob_low": float(probability[1]),
                "prob_no_lesion": float(probability[2]),
                "confidence": float(probability.max()),
                "entropy": entropy,
                "margin": float(sorted_probability[0] - sorted_probability[1]),
                "audio_quality": float(np.mean([row["audio_quality"] for row in rows])),
                "num_recordings": len(rows),
                "correct": int(prediction == label),
            }
        )
    return patient_rows


def expected_calibration_error(labels, probabilities, bins=10):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        include = (confidence > lower) & (confidence <= upper)
        if include.any():
            bin_accuracy = (predictions[include] == labels[include]).mean()
            ece += include.mean() * abs(bin_accuracy - confidence[include].mean())
    return float(ece)


def calculate_metrics(rows):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    predictions = np.asarray([row["prediction"] for row in rows], dtype=np.int64)
    probabilities = np.asarray(
        [[row["prob_high"], row["prob_low"], row["prob_no_lesion"]] for row in rows],
        dtype=np.float64,
    )
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0
    )
    one_hot = np.eye(3, dtype=np.float64)[labels]
    return {
        "num_patients": int(len(rows)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(
            recall_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "nll": float(log_loss(labels, probabilities, labels=[0, 1, 2])),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece": expected_calibration_error(labels, probabilities),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": per_class_f1.tolist(),
        "per_class_support": support.astype(int).tolist(),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
    }


def bootstrap_intervals(rows, samples, seed):
    if samples <= 0 or len(rows) < 2:
        return {}
    rng = random.Random(seed)
    accuracy_values = []
    f1_values = []
    for _ in range(samples):
        draw = [rows[rng.randrange(len(rows))] for _ in rows]
        metrics = calculate_metrics(draw)
        accuracy_values.append(metrics["accuracy"])
        f1_values.append(metrics["macro_f1"])
    return {
        "accuracy_95ci": np.percentile(accuracy_values, [2.5, 97.5]).tolist(),
        "macro_f1_95ci": np.percentile(f1_values, [2.5, 97.5]).tolist(),
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_confusion(output_dir, matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    write_csv(
        os.path.join(output_dir, "confusion_matrix.csv"),
        [
            {"true_class": CLASS_NAMES[row], **{CLASS_NAMES[col]: int(matrix[row, col]) for col in range(3)}}
            for row in range(3)
        ],
    )
    fig, axis = plt.subplots(figsize=(6.2, 5.4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(3), CLASS_NAMES_SHORT, rotation=20, ha="right")
    axis.set_yticks(range(3), CLASS_NAMES_SHORT)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Audio-only patient-level confusion matrix")
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(3):
        for column in range(3):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    fig.savefig(os.path.join(output_dir, "confusion_matrix.pdf"))
    plt.close(fig)


def save_report(output_dir, checkpoint_path, patient_rows, metrics, intervals, coverage):
    labels = [row["label"] for row in patient_rows]
    predictions = [row["prediction"] for row in patient_rows]
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    with open(os.path.join(output_dir, "audio_test_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(f"checkpoint: {checkpoint_path}\n")
        handle.write(f"test coverage: {coverage['matched']}/{coverage['total']} patients\n")
        handle.write(f"accuracy: {metrics['accuracy']:.4f}\n")
        handle.write(f"macro_f1: {metrics['macro_f1']:.4f}\n")
        handle.write(f"balanced_accuracy: {metrics['balanced_accuracy']:.4f}\n")
        handle.write(f"nll: {metrics['nll']:.4f}\n")
        handle.write(f"brier: {metrics['brier']:.4f}\n")
        handle.write(f"ece: {metrics['ece']:.4f}\n")
        for name, value in intervals.items():
            handle.write(f"{name}: [{value[0]:.4f}, {value[1]:.4f}]\n")
        handle.write("\n" + report)


def evaluate_checkpoint(checkpoint_path, samples, split_keys, missing_keys, args, device):
    model, checkpoint = load_audio_checkpoint_auto(
        checkpoint_path,
        device=device,
        local_files_only=args.local_files_only,
    )
    processor = checkpoint_processor(checkpoint, args)
    loader = DataLoader(
        PAEFAudioDataset(samples, processor, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    recording_rows, embeddings = infer_recordings(
        model, loader, device, args.amp and device.type == "cuda"
    )
    patient_rows = aggregate_patients(recording_rows)
    metrics = calculate_metrics(patient_rows)
    intervals = bootstrap_intervals(patient_rows, args.bootstrap_samples, args.seed)
    stem = Path(checkpoint_path).stem
    output_dir = os.path.join(args.save_dir, stem)
    os.makedirs(output_dir, exist_ok=True)
    write_csv(os.path.join(output_dir, "recording_predictions.csv"), recording_rows)
    write_csv(os.path.join(output_dir, "patient_predictions.csv"), patient_rows)
    write_csv(
        os.path.join(output_dir, "missing_test_audio.csv"),
        [{"class_name": class_name, "patient": patient} for class_name, patient in missing_keys],
    )
    np.savez_compressed(
        os.path.join(output_dir, "recording_embeddings.npz"),
        embeddings=embeddings,
        labels=np.asarray([row["label"] for row in recording_rows], dtype=np.int64),
        patients=np.asarray([row["patient"] for row in recording_rows]),
    )
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump({**metrics, **intervals}, handle, ensure_ascii=False, indent=2)
    save_confusion(output_dir, metrics["confusion_matrix"])
    save_report(
        output_dir,
        checkpoint_path,
        patient_rows,
        metrics,
        intervals,
        {"matched": len(patient_rows), "total": len(split_keys)},
    )
    print(
        f"{os.path.basename(checkpoint_path)}: patients={len(patient_rows)}, "
        f"accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, "
        f"balanced_acc={metrics['balanced_accuracy']:.4f}"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "checkpoint": checkpoint_path,
        "epoch": checkpoint.get("epoch", ""),
        "patients": len(patient_rows),
        "test_coverage": len(patient_rows) / max(1, len(split_keys)),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "nll": metrics["nll"],
        "brier": metrics["brier"],
        "ece": metrics["ece"],
    }


def test(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}, amp={args.amp and device.type == 'cuda'}")
    samples, split_keys, missing_keys = prepare_test_samples(args)
    checkpoints = resolve_checkpoints(args)
    print(f"Evaluating {len(checkpoints)} audio checkpoint(s).")
    summaries = [
        evaluate_checkpoint(path, samples, split_keys, missing_keys, args, device)
        for path in checkpoints
    ]
    write_csv(os.path.join(args.save_dir, "audio_checkpoint_summary.csv"), summaries)
    print(
        "Audio checkpoints were reported independently. Use validation Macro-F1, not test "
        "Macro-F1, to select the final checkpoint."
    )


def build_argparser():
    parser = argparse.ArgumentParser(
        description="Test one or every standalone PAEF audio checkpoint at patient level."
    )
    parser.add_argument("--audio-root", default="data/audio")
    parser.add_argument("--audio-cache-dir", default="outputs/audio_cache")
    parser.add_argument(
        "--test-split-file",
        default="splits/test.txt",
    )
    parser.add_argument("--model-path", default="")
    parser.add_argument("--model-paths", nargs="*", default=[])
    parser.add_argument("--checkpoint-dir", default="outputs/audio")
    parser.add_argument("--checkpoint-pattern", default="*.pth")
    parser.add_argument("--save-dir", default=str(PROJECT_ROOT / "outputs/audio_evaluation"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--phrase-frames", type=int, default=800)
    parser.add_argument("--chunk-seconds", type=float, default=6.0)
    parser.add_argument("--num-chunks", type=int, default=3)
    parser.add_argument("--name-mask-start", type=float, default=0.10)
    parser.add_argument("--name-mask-end", type=float, default=0.42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-patients", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    return parser


if __name__ == "__main__":
    test(build_argparser().parse_args())






