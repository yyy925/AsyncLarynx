import argparse
import glob
import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from paired_av.models.semantic_decoder import SemanticFusionDecoder
from paired_av.data.token_dataset import (
    CLASS_NAMES,
    SemanticTokenDataset,
    classification_metrics,
    collate_token_records,
    create_or_load_token_cache,
    move_token_batch,
    synthetic_token_records,
    write_csv,
)


def checkpoint_sort_key(path):
    name = os.path.basename(path).lower()
    match = re.search(r"epoch[_-]?(\d+)", name)
    if match:
        return (1, int(match.group(1)), name)
    if name == "best_model.pth":
        return (0, 0, name)
    if name == "last_model.pth":
        return (2, 0, name)
    return (3, 0, name)


def resolve_checkpoints(args):
    paths = []
    if args.model_paths:
        for pattern in args.model_paths:
            matches = glob.glob(pattern)
            paths.extend(matches if matches else [pattern])
    elif args.model_path:
        paths = [args.model_path]
    else:
        paths = glob.glob(os.path.join(args.checkpoint_dir, args.checkpoint_pattern))
    paths = sorted(
        {os.path.abspath(path) for path in paths if os.path.isfile(path)},
        key=checkpoint_sort_key,
    )
    if not paths:
        raise FileNotFoundError("No semantic fusion checkpoints matched the requested path(s).")
    return paths


def decoder_amp_dtype(model):
    if model.decoder_backend == "qwen":
        dtype = next(model.decoder.parameters()).dtype
        if dtype in (torch.float16, torch.bfloat16):
            return dtype
    return torch.float16


def load_checkpoint_payload(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_variant") != "semantic_fusion_decoder":
        raise ValueError(f"Not a semantic fusion semantic decoder checkpoint: {path}")
    return checkpoint


@torch.no_grad()
def collect_predictions(model, loader, device, amp_enabled, amp_dtype):
    model.eval()
    rows = []
    joint_embeddings = []
    video_embeddings = []
    audio_embeddings = []
    labels = []
    patients = []
    has_audio_all = []
    class_fusion_weights_all = []
    joint_class_tokens_all = []
    class_anchors = None
    for raw_batch in loader:
        batch = move_token_batch(raw_batch, device)
        with torch.autocast(
            device_type="cuda", enabled=amp_enabled, dtype=amp_dtype
        ):
            output = model(
                video_tokens=batch["video_tokens"],
                video_valid=batch["video_valid"],
                audio_tokens=batch["audio_tokens"],
                audio_valid=batch["audio_valid"],
                video_base_logits=batch["video_base_logits"],
                audio_base_logits=batch["audio_base_logits"],
                has_video=batch["has_video"],
                has_audio=batch["has_audio"],
                audio_quality=batch["audio_quality"],
            )
        probability = torch.softmax(output["logits"].float(), dim=1)
        joint_probability = torch.softmax(output["joint_logits"].float(), dim=1)
        video_probability = torch.softmax(output["video_logits"].float(), dim=1)
        audio_probability = torch.softmax(output["audio_logits"].float(), dim=1)
        video_semantic_probability = torch.softmax(
            output["video_anchor_logits"].float(), dim=1
        )
        audio_semantic_probability = torch.softmax(
            output["audio_anchor_logits"].float(), dim=1
        )
        base_video_probability = torch.softmax(batch["video_base_logits"].float(), dim=1)
        base_audio_probability = torch.softmax(batch["audio_base_logits"].float(), dim=1)
        similarity = output["joint_semantic"].float() @ output["class_anchors"].float().t()
        cross_modal_similarity = (
            output["video_semantic"].float() * output["audio_semantic"].float()
        ).sum(dim=1)
        for index in range(batch["label"].size(0)):
            row = {
                    "patient": raw_batch["patient"][index],
                    "video_path": raw_batch["video_path"][index],
                    "audio_path": raw_batch["audio_path"][index],
                    "label": int(batch["label"][index].item()),
                    "has_audio": int(batch["has_audio"][index].item() > 0.5),
                    "prediction": int(probability[index].argmax().item()),
                    "joint_prediction": int(joint_probability[index].argmax().item()),
                    "video_prediction": int(video_probability[index].argmax().item()),
                    "audio_prediction": int(audio_probability[index].argmax().item()),
                    "video_semantic_prediction": int(
                        video_semantic_probability[index].argmax().item()
                    ),
                    "audio_semantic_prediction": int(
                        audio_semantic_probability[index].argmax().item()
                    ),
                    "base_video_prediction": int(base_video_probability[index].argmax().item()),
                    "base_audio_prediction": int(base_audio_probability[index].argmax().item()),
                    "prob_high": float(probability[index, 0].item()),
                    "prob_low": float(probability[index, 1].item()),
                    "prob_no_lesion": float(probability[index, 2].item()),
                    "video_prob_high": float(video_probability[index, 0].item()),
                    "video_prob_low": float(video_probability[index, 1].item()),
                    "video_prob_no_lesion": float(video_probability[index, 2].item()),
                    "audio_prob_high": float(audio_probability[index, 0].item()),
                    "audio_prob_low": float(audio_probability[index, 1].item()),
                    "audio_prob_no_lesion": float(audio_probability[index, 2].item()),
                    "video_semantic_prob_high": float(video_semantic_probability[index, 0].item()),
                    "video_semantic_prob_low": float(video_semantic_probability[index, 1].item()),
                    "video_semantic_prob_no_lesion": float(video_semantic_probability[index, 2].item()),
                    "audio_semantic_prob_high": float(audio_semantic_probability[index, 0].item()),
                    "audio_semantic_prob_low": float(audio_semantic_probability[index, 1].item()),
                    "audio_semantic_prob_no_lesion": float(audio_semantic_probability[index, 2].item()),
                    "similarity_high_anchor": float(similarity[index, 0].item()),
                    "similarity_low_anchor": float(similarity[index, 1].item()),
                    "similarity_no_lesion_anchor": float(similarity[index, 2].item()),
                    "video_audio_semantic_cosine": float(cross_modal_similarity[index].item()),
                    "video_windows": int(batch["num_video_windows"][index].item()),
                    "audio_quality": float(batch["audio_quality"][index].item()),
                    "anchor_mix": float(output["anchor_mix"].item()),
                }
            if "class_fusion_weights" in output:
                weights = output["class_fusion_weights"][index].float()
                for class_index, class_name in enumerate(CLASS_NAMES):
                    class_key = class_name.replace("-", "_")
                    row[f"gate_{class_key}_video"] = float(weights[class_index, 0].item())
                    row[f"gate_{class_key}_audio"] = float(weights[class_index, 1].item())
                    row[f"gate_{class_key}_interaction"] = float(weights[class_index, 2].item())
            for evidence_name in (
                "video_class_evidence",
                "audio_class_evidence",
                "joint_class_evidence",
            ):
                if evidence_name in output:
                    evidence = output[evidence_name][index].float()
                    for class_index, class_name in enumerate(CLASS_NAMES):
                        class_key = class_name.replace("-", "_")
                        row[f"{evidence_name}_{class_key}"] = float(
                            evidence[class_index].item()
                        )
            if "grounding_gates" in output:
                grounding = output["grounding_gates"].float()
                for modality_index, modality in enumerate(("video", "audio", "joint")):
                    for class_index, class_name in enumerate(CLASS_NAMES):
                        class_key = class_name.replace("-", "_")
                        row[f"grounding_{modality}_{class_key}"] = float(
                            grounding[modality_index, class_index].item()
                        )
            if "semantic_query_mix" in output:
                row["video_semantic_query_mix"] = float(
                    output["semantic_query_mix"][0].item()
                )
                row["audio_semantic_query_mix"] = float(
                    output["semantic_query_mix"][1].item()
                )
            if "qwen_target_token_rms" in output:
                row["qwen_target_token_rms"] = float(
                    output["qwen_target_token_rms"].item()
                )
            rows.append(row)
        joint_embeddings.append(output["joint_semantic"].float().cpu())
        video_embeddings.append(output["video_semantic"].float().cpu())
        audio_embeddings.append(output["audio_semantic"].float().cpu())
        if "class_fusion_weights" in output:
            class_fusion_weights_all.append(output["class_fusion_weights"].float().cpu())
        if "joint_class_tokens" in output:
            joint_class_tokens_all.append(output["joint_class_tokens"].float().cpu())
        labels.extend(batch["label"].cpu().tolist())
        patients.extend(raw_batch["patient"])
        has_audio_all.extend((batch["has_audio"] > 0.5).cpu().tolist())
        class_anchors = output["class_anchors"].float().cpu()
    embedding_payload = {
        "joint": torch.cat(joint_embeddings).numpy(),
        "video": torch.cat(video_embeddings).numpy(),
        "audio": torch.cat(audio_embeddings).numpy(),
        "class_anchors": class_anchors.numpy(),
        "labels": np.asarray(labels, dtype=np.int64),
        "patients": np.asarray(patients, dtype=object),
        "has_audio": np.asarray(has_audio_all, dtype=np.bool_),
    }
    if class_fusion_weights_all:
        embedding_payload["class_fusion_weights"] = torch.cat(
            class_fusion_weights_all
        ).numpy()
    if joint_class_tokens_all:
        embedding_payload["joint_class_tokens"] = torch.cat(
            joint_class_tokens_all
        ).numpy()
    return rows, embedding_payload


def subset_metrics(rows, prediction_key, predicate=lambda row: True):
    selected = [row for row in rows if predicate(row)]
    if not selected:
        return None
    result = classification_metrics(
        [row["label"] for row in selected],
        [row[prediction_key] for row in selected],
    )
    result["patients"] = len(selected)
    return result


def summarize(rows):
    paired = lambda row: row["has_audio"] == 1
    missing = lambda row: row["has_audio"] == 0
    return {
        "main_all": subset_metrics(rows, "prediction"),
        "fusion_paired": subset_metrics(rows, "prediction", paired),
        "missing_audio": subset_metrics(rows, "prediction", missing),
        "video_all": subset_metrics(rows, "video_prediction"),
        "video_paired": subset_metrics(rows, "video_prediction", paired),
        "audio_paired": subset_metrics(rows, "audio_prediction", paired),
        "base_video_all": subset_metrics(rows, "base_video_prediction"),
        "base_audio_paired": subset_metrics(rows, "base_audio_prediction", paired),
    }


def metric_value(summary, group, key):
    value = summary.get(group)
    return float("nan") if value is None else float(value[key])


def save_confusion(rows, prediction_key, predicate, title, prefix):
    selected = [row for row in rows if predicate(row)]
    if not selected:
        return
    labels = [row["label"] for row in selected]
    predictions = [row[prediction_key] for row in selected]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    row_sum = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix.astype(np.float64),
        row_sum,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sum > 0,
    )
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        square=True,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[0],
    )
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".1%",
        vmin=0.0,
        vmax=1.0,
        cmap="Blues",
        square=True,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[1],
    )
    axes[0].set_title("Counts")
    axes[1].set_title("Row-normalized")
    for axis in axes:
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.tick_params(axis="x", rotation=20)
        axis.tick_params(axis="y", rotation=0)
    figure.suptitle(f"{title} (n={len(selected)})", fontsize=13)
    figure.tight_layout()
    figure.savefig(f"{prefix}.png", dpi=300, bbox_inches="tight")
    figure.savefig(f"{prefix}.pdf", bbox_inches="tight")
    plt.close(figure)
    write_csv(
        f"{prefix}.csv",
        [
            {
                "true_class": CLASS_NAMES[index],
                "pred_high_risk": int(matrix[index, 0]),
                "pred_low_risk": int(matrix[index, 1]),
                "pred_no_lesion": int(matrix[index, 2]),
                "recall": float(normalized[index, index]),
            }
            for index in range(3)
        ],
    )


def save_anchor_similarity_plot(embeddings, output_dir):
    labels = embeddings["labels"]
    paired = embeddings["has_audio"]
    anchors = embeddings["class_anchors"]
    row_names = []
    values = []
    for modality in ("joint", "video", "audio"):
        feature = embeddings[modality]
        for label, class_name in enumerate(CLASS_NAMES):
            selected = labels == label
            if modality == "audio":
                selected = selected & paired
            if not selected.any():
                mean_similarity = np.zeros(3, dtype=np.float32)
            else:
                mean_similarity = (feature[selected] @ anchors.T).mean(axis=0)
            row_names.append(f"{modality}/{class_name}")
            values.append(mean_similarity)
    values = np.stack(values)
    figure, axis = plt.subplots(figsize=(7.0, 6.2))
    sns.heatmap(
        values,
        annot=True,
        fmt=".3f",
        cmap="vlag",
        center=0.0,
        xticklabels=CLASS_NAMES,
        yticklabels=row_names,
        ax=axis,
    )
    axis.set_xlabel("Text disease anchor")
    axis.set_ylabel("True class and representation")
    axis.set_title("Mean semantic similarity to disease anchors")
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "semantic_anchor_similarity.png"), dpi=300)
    figure.savefig(os.path.join(output_dir, "semantic_anchor_similarity.pdf"))
    plt.close(figure)


def write_report(path, checkpoint_path, checkpoint, summary, rows):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"Checkpoint: {checkpoint_path}\n")
        handle.write(f"Epoch: {checkpoint.get('epoch', '')}\n")
        handle.write(f"Validation metric saved: {checkpoint.get('best_metric', '')}\n\n")
        for group, metrics in summary.items():
            if metrics is None:
                continue
            handle.write(
                f"{group}: n={metrics['patients']}, accuracy={metrics['accuracy']:.4f}, "
                f"macro_f1={metrics['macro_f1']:.4f}, "
                f"recall={[round(float(value), 4) for value in metrics['recall']]}\n"
            )
        handle.write("\nMain-route classification report:\n")
        handle.write(
            classification_report(
                [row["label"] for row in rows],
                [row["prediction"] for row in rows],
                labels=[0, 1, 2],
                target_names=CLASS_NAMES,
                digits=4,
                zero_division=0,
            )
        )


def test(args):
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = resolve_checkpoints(args)
    if args.dry_run:
        records = synthetic_token_records(12, args.seed)
    else:
        cache_path = args.feature_cache or os.path.join(
            args.save_dir, "fusion_test_tokens.pt"
        )
        records = create_or_load_token_cache(
            args,
            args.split_file,
            cache_path,
            require_audio=False,
            device=device,
        )
    dataset = SemanticTokenDataset(records, paired_only=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_token_records,
    )

    model = None
    active_config = None
    comparison = []
    for checkpoint_path in checkpoints:
        checkpoint = load_checkpoint_payload(checkpoint_path)
        config = dict(checkpoint["model_config"])
        if args.decoder_local_files_only:
            config["decoder_local_files_only"] = True
        signature = json.dumps(config, sort_keys=True)
        if model is None or signature != active_config:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"Loading semantic decoder: backend={config['decoder_backend']}, "
                f"name={config['decoder_name']}"
            )
            model = SemanticFusionDecoder(**config).to(device)
            active_config = signature
        model.load_adapter_state_dict(checkpoint["adapter_state_dict"])
        model.eval()
        amp_enabled = bool(args.amp and device.type == "cuda")
        amp_dtype = decoder_amp_dtype(model)
        rows, embeddings = collect_predictions(
            model, loader, device, amp_enabled, amp_dtype
        )
        summary = summarize(rows)
        checkpoint_name = Path(checkpoint_path).stem
        output_dir = os.path.join(args.save_dir, checkpoint_name)
        os.makedirs(output_dir, exist_ok=True)
        write_csv(os.path.join(output_dir, "fusion_patient_predictions.csv"), rows)
        np.savez_compressed(
            os.path.join(output_dir, "fusion_semantic_embeddings.npz"), **embeddings
        )
        save_confusion(
            rows,
            "prediction",
            lambda row: True,
            "semantic fusion main route",
            os.path.join(output_dir, "confusion_main_route"),
        )
        save_confusion(
            rows,
            "prediction",
            lambda row: row["has_audio"] == 1,
            "semantic fusion paired audio-video fusion",
            os.path.join(output_dir, "confusion_paired_fusion"),
        )
        save_confusion(
            rows,
            "video_prediction",
            lambda row: True,
            "semantic fusion video branch",
            os.path.join(output_dir, "confusion_video_branch"),
        )
        save_confusion(
            rows,
            "audio_prediction",
            lambda row: row["has_audio"] == 1,
            "semantic fusion audio branch",
            os.path.join(output_dir, "confusion_audio_branch"),
        )
        save_confusion(
            rows,
            "prediction",
            lambda row: row["has_audio"] == 0,
            "semantic fusion missing-audio route",
            os.path.join(output_dir, "confusion_missing_audio"),
        )
        save_anchor_similarity_plot(embeddings, output_dir)
        write_report(
            os.path.join(output_dir, "fusion_test_report.txt"),
            checkpoint_path,
            checkpoint,
            summary,
            rows,
        )
        comparison.append(
            {
                "checkpoint": os.path.basename(checkpoint_path),
                "checkpoint_path": checkpoint_path,
                "epoch": checkpoint.get("epoch", ""),
                "saved_validation_f1": checkpoint.get("best_metric", ""),
                "patients": summary["main_all"]["patients"],
                "main_accuracy": summary["main_all"]["accuracy"],
                "main_macro_f1": summary["main_all"]["macro_f1"],
                "paired_patients": summary["fusion_paired"]["patients"] if summary["fusion_paired"] else 0,
                "paired_accuracy": metric_value(summary, "fusion_paired", "accuracy"),
                "paired_macro_f1": metric_value(summary, "fusion_paired", "macro_f1"),
                "missing_audio_macro_f1": metric_value(summary, "missing_audio", "macro_f1"),
                "video_macro_f1": metric_value(summary, "video_all", "macro_f1"),
                "audio_macro_f1": metric_value(summary, "audio_paired", "macro_f1"),
                "base_video_macro_f1": metric_value(summary, "base_video_all", "macro_f1"),
                "base_audio_macro_f1": metric_value(summary, "base_audio_paired", "macro_f1"),
            }
        )
        print(
            f"{os.path.basename(checkpoint_path)}: "
            f"main_acc={summary['main_all']['accuracy']:.4f}, "
            f"main_f1={summary['main_all']['macro_f1']:.4f}, "
            f"paired_f1={metric_value(summary, 'fusion_paired', 'macro_f1'):.4f}, "
            f"video_f1={metric_value(summary, 'video_all', 'macro_f1'):.4f}, "
            f"audio_f1={metric_value(summary, 'audio_paired', 'macro_f1'):.4f}"
        )
    write_csv(os.path.join(args.save_dir, "fusion_checkpoint_comparison.csv"), comparison)
    print(
        "All requested checkpoints were evaluated. The comparison table reports test metrics, "
        "but checkpoint selection must remain based on validation Macro-F1."
    )


def build_argparser():
    parser = argparse.ArgumentParser(
        description="Test one or every semantic fusion LLM semantic decoder checkpoint."
    )
    parser.add_argument(
        "--data-root", default="data/frames/test"
    )
    parser.add_argument(
        "--split-file",
        default="splits/test.txt",
    )
    parser.add_argument(
        "--mask-root", default="data/masks"
    )
    parser.add_argument("--audio-root", default="data/audio")
    parser.add_argument("--audio-cache-dir", default="outputs/audio_cache")
    parser.add_argument(
        "--video-checkpoint",
        default="weights/padsnet.pth",
    )
    parser.add_argument(
        "--audio-checkpoint",
        default="weights/audio_encoder.pth",
    )
    parser.add_argument("--model-path", default="")
    parser.add_argument("--model-paths", nargs="*", default=[])
    parser.add_argument(
        "--checkpoint-dir", default=str(PROJECT_ROOT / "outputs/fusion")
    )
    parser.add_argument("--checkpoint-pattern", default="*.pth")
    parser.add_argument("--save-dir", default=str(PROJECT_ROOT / "outputs/evaluation"))
    parser.add_argument("--feature-cache", default="")
    parser.add_argument("--rebuild-feature-cache", action="store_true")
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--phrase-frames", type=int, default=800)
    parser.add_argument("--chunk-seconds", type=float, default=6.0)
    parser.add_argument("--num-chunks", type=int, default=3)
    parser.add_argument("--slide-step", type=int, default=16)
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument("--video-mini-batch-size", type=int, default=2)
    parser.add_argument("--max-video-tokens", type=int, default=64)
    parser.add_argument("--max-audio-recordings", type=int, default=3)
    parser.add_argument("--max-audio-tokens", type=int, default=18)
    parser.add_argument("--max-cache-patients", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--decoder-local-files-only", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    test(build_argparser().parse_args())







