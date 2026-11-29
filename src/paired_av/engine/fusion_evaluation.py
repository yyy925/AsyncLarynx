import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from paired_av.data.token_dataset import (
    CLASS_NAMES,
    SemanticTokenDataset,
    collate_token_records,
    create_or_load_token_cache,
    synthetic_token_records,
    write_csv,
)
from paired_av.models.semantic_fusion import PairedAudioVisualFusion
from paired_av.data.feature_extraction import (
    PatientWindowBagDataset,
    AudioCheckpointEncoder,
    PADSNetTokenEncoder,
    audio_processor_from_checkpoint,
    extract_patient_records,
    refresh_audio_records,
)
from paired_av.engine.evaluation_utils import (
    collect_predictions,
    metric_value,
    save_anchor_similarity_plot,
    save_confusion,
    summarize,
    write_report,
)


MODEL_VARIANT = "paired_av_qwen_lora"
LEGACY_MODEL_VARIANTS = {"pathology_audio_qwen_fusion_v15"}
MODEL_CLASS = PairedAudioVisualFusion
VERSION_LABEL = "PairedAV"
OUTPUT_PREFIX = "paired_av"
DEFAULT_CHECKPOINT_DIRECTORY = "outputs/fusion"
DEFAULT_RESULTS_DIRECTORY = "outputs/evaluation"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
VIDEO_BRANCH_PREDICTION_KEY = "video_prediction"
AUDIO_BRANCH_PREDICTION_KEY = "audio_prediction"


def checkpoint_sort_key(path):
    name = os.path.basename(path).lower()
    match = re.search(r"(?:online_|model_)?epoch[_-]?(\d+)", name)
    if name == "best_model.pth":
        return (0, 0, name)
    if name == "best_lora_model.pth":
        return (1, 0, name)
    if name in ("best_fusion_model.pth", "best_online_model.pth"):
        return (1, 1, name)
    if match:
        return (2, int(match.group(1)), name)
    if name in ("last_model.pth", "last_fusion_model.pth", "last_online_model.pth"):
        return (3, 0, name)
    return (4, 0, name)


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
        raise FileNotFoundError(
            f"No {VERSION_LABEL} checkpoints matched the requested path(s)."
        )
    return paths


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    supported = {MODEL_VARIANT, *LEGACY_MODEL_VARIANTS}
    if checkpoint.get("model_variant") not in supported:
        raise ValueError(f"Not a {VERSION_LABEL} checkpoint: {path}")
    return checkpoint


def decoder_amp_dtype(model):
    if model.decoder_backend == "qwen":
        dtype = next(model.decoder.parameters()).dtype
        if dtype in (torch.float16, torch.bfloat16):
            return dtype
    return torch.float16


def build_online_dataset(args):
    return PatientWindowBagDataset(
        data_root=args.data_root,
        mask_root=args.mask_root,
        split_file=args.split_file,
        audio_root=args.audio_root,
        audio_cache_dir=args.audio_cache_dir,
        require_audio=False,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        audio_target_frames=args.phrase_frames,
        slide_step=args.slide_step,
        skip_frames_3d_32=args.skip_frames,
        train=False,
        max_windows=0,
    )


def records_for_checkpoint(args, checkpoint, base_records, device):
    if checkpoint.get("training_stage") != "online_selective":
        return base_records
    audio_scope = checkpoint.get("audio_unfreeze_scope", "none")
    video_scope = checkpoint.get("video_unfreeze_scope", "none")
    audio_encoder = AudioCheckpointEncoder(
        args.audio_checkpoint,
        scope=audio_scope,
        device=device,
        local_files_only=args.audio_local_files_only,
    )
    if checkpoint.get("audio_tuned_state_dict"):
        audio_encoder.load_compact_state_dict(checkpoint["audio_tuned_state_dict"])
    processor = audio_processor_from_checkpoint(args, audio_encoder.checkpoint)
    if video_scope == "none":
        return refresh_audio_records(
            base_records,
            audio_encoder,
            processor,
            device,
            max_audio_recordings=args.max_audio_recordings,
            max_audio_tokens=args.max_audio_tokens,
        )
    video_encoder = PADSNetTokenEncoder(
        args.video_checkpoint,
        scope=video_scope,
        num_classes=args.num_classes,
    ).to(device)
    if checkpoint.get("video_tuned_state_dict"):
        video_encoder.load_compact_state_dict(checkpoint["video_tuned_state_dict"])
    return extract_patient_records(
        build_online_dataset(args),
        video_encoder,
        audio_encoder,
        processor,
        device,
        video_mini_batch_size=args.video_mini_batch_size,
        max_video_tokens=args.max_video_tokens,
        max_audio_recordings=args.max_audio_recordings,
        max_audio_tokens=args.max_audio_tokens,
    )


def save_class_fusion_diagnostics(embeddings, output_dir):
    weights = embeddings.get("class_fusion_weights")
    if weights is None or weights.size == 0:
        return
    mean_weights = weights.mean(axis=0)
    rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        rows.append(
            {
                "disease_class": class_name,
                "video_weight": float(mean_weights[class_index, 0]),
                "audio_weight": float(mean_weights[class_index, 1]),
                "interaction_weight": float(mean_weights[class_index, 2]),
            }
        )
    write_csv(os.path.join(output_dir, "class_fusion_weights.csv"), rows)
    figure, axis = plt.subplots(figsize=(6.3, 3.8))
    sns.heatmap(
        mean_weights,
        annot=True,
        fmt=".3f",
        vmin=0.0,
        vmax=1.0,
        cmap="Blues",
        xticklabels=("Video", "Audio", "Interaction"),
        yticklabels=CLASS_NAMES,
        ax=axis,
    )
    axis.set_xlabel("Patient-level evidence source")
    axis.set_ylabel("Disease-class semantic query")
    axis.set_title(f"{VERSION_LABEL} mean class-conditioned fusion weights")
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "class_fusion_weights.png"), dpi=300)
    figure.savefig(os.path.join(output_dir, "class_fusion_weights.pdf"))
    plt.close(figure)


def save_checkpoint_outputs(
    args,
    checkpoint_path,
    checkpoint,
    model,
    records,
    device,
):
    dataset = SemanticTokenDataset(records, paired_only=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_token_records,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    rows, embeddings = collect_predictions(
        model,
        loader,
        device,
        amp_enabled,
        decoder_amp_dtype(model),
    )
    summary = summarize(rows)
    checkpoint_name = Path(checkpoint_path).stem
    output_dir = os.path.join(args.save_dir, checkpoint_name)
    os.makedirs(output_dir, exist_ok=True)
    write_csv(
        os.path.join(output_dir, f"{OUTPUT_PREFIX}_patient_predictions.csv"), rows
    )
    np.savez_compressed(
        os.path.join(output_dir, f"{OUTPUT_PREFIX}_semantic_embeddings.npz"),
        **embeddings,
    )
    save_confusion(
        rows,
        "prediction",
        lambda row: True,
        f"{VERSION_LABEL} main patient route",
        os.path.join(output_dir, "confusion_main_route"),
    )
    save_confusion(
        rows,
        "prediction",
        lambda row: row["has_audio"] == 1,
        f"{VERSION_LABEL} paired audio-video fusion",
        os.path.join(output_dir, "confusion_paired_fusion"),
    )
    save_confusion(
        rows,
        VIDEO_BRANCH_PREDICTION_KEY,
        lambda row: True,
        f"{VERSION_LABEL} video branch",
        os.path.join(output_dir, "confusion_video_branch"),
    )
    save_confusion(
        rows,
        AUDIO_BRANCH_PREDICTION_KEY,
        lambda row: row["has_audio"] == 1,
        f"{VERSION_LABEL} audio branch",
        os.path.join(output_dir, "confusion_audio_branch"),
    )
    save_confusion(
        rows,
        "prediction",
        lambda row: row["has_audio"] == 0,
        f"{VERSION_LABEL} missing-audio route",
        os.path.join(output_dir, "confusion_missing_audio"),
    )
    save_anchor_similarity_plot(embeddings, output_dir)
    save_class_fusion_diagnostics(embeddings, output_dir)
    write_report(
        os.path.join(output_dir, f"{OUTPUT_PREFIX}_test_report.txt"),
        checkpoint_path,
        checkpoint,
        summary,
        rows,
    )
    return summary


def test(args):
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = resolve_checkpoints(args)
    if args.dry_run:
        base_records = synthetic_token_records(9, args.seed)
    else:
        cache_path = args.feature_cache or os.path.join(
            args.save_dir, f"{OUTPUT_PREFIX}_test_tokens.pt"
        )
        base_records = create_or_load_token_cache(
            args,
            args.split_file,
            cache_path,
            require_audio=False,
            device=device,
        )

    model = None
    active_signature = None
    comparison = []
    for checkpoint_path in checkpoints:
        checkpoint = load_checkpoint(checkpoint_path)
        config = dict(checkpoint["model_config"])
        if args.decoder_local_files_only:
            config["decoder_local_files_only"] = True
        signature = json.dumps(config, sort_keys=True)
        if model is None or signature != active_signature:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model = MODEL_CLASS(**config).to(device)
            active_signature = signature
        model.load_compact_state_dict(checkpoint["compact_state_dict"])
        model.set_lora_trainable(False)
        model.eval()
        records = records_for_checkpoint(args, checkpoint, base_records, device)
        summary = save_checkpoint_outputs(
            args,
            checkpoint_path,
            checkpoint,
            model,
            records,
            device,
        )
        comparison.append(
            {
                "checkpoint": os.path.basename(checkpoint_path),
                "checkpoint_path": checkpoint_path,
                "training_stage": checkpoint.get("training_stage", ""),
                "epoch": checkpoint.get("epoch", ""),
                "saved_validation_f1": checkpoint.get("best_metric", ""),
                "audio_scope": checkpoint.get("audio_unfreeze_scope", "none"),
                "video_scope": checkpoint.get("video_unfreeze_scope", "none"),
                "patients": summary["main_all"]["patients"],
                "main_accuracy": summary["main_all"]["accuracy"],
                "main_macro_f1": summary["main_all"]["macro_f1"],
                "paired_patients": (
                    summary["fusion_paired"]["patients"] if summary["fusion_paired"] else 0
                ),
                "paired_macro_f1": metric_value(summary, "fusion_paired", "macro_f1"),
                "missing_audio_macro_f1": metric_value(summary, "missing_audio", "macro_f1"),
                "video_macro_f1": metric_value(summary, "video_all", "macro_f1"),
                "audio_macro_f1": metric_value(summary, "audio_paired", "macro_f1"),
                "base_video_macro_f1": metric_value(summary, "base_video_all", "macro_f1"),
                "base_audio_macro_f1": metric_value(summary, "base_audio_paired", "macro_f1"),
            }
        )
        print(
            f"{os.path.basename(checkpoint_path)} [{checkpoint.get('training_stage', '')}]: "
            f"main_acc={summary['main_all']['accuracy']:.4f}, "
            f"main_f1={summary['main_all']['macro_f1']:.4f}, "
            f"paired_f1={metric_value(summary, 'fusion_paired', 'macro_f1'):.4f}, "
            f"video_f1={metric_value(summary, 'video_all', 'macro_f1'):.4f}, "
            f"audio_f1={metric_value(summary, 'audio_paired', 'macro_f1'):.4f}"
        )
    write_csv(
        os.path.join(args.save_dir, f"{OUTPUT_PREFIX}_checkpoint_comparison.csv"),
        comparison,
    )
    print(
        f"Evaluated {len(comparison)} {VERSION_LABEL} checkpoint(s). "
        "Use validation Macro-F1 for model selection; the test comparison is for final reporting."
    )


def build_argparser():
    parser = argparse.ArgumentParser(
        description=f"Test one or all {VERSION_LABEL} parameter-efficient multimodal checkpoints."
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
        "--checkpoint-dir", default=str(PROJECT_ROOT / DEFAULT_CHECKPOINT_DIRECTORY)
    )
    parser.add_argument("--checkpoint-pattern", default="*.pth")
    parser.add_argument("--save-dir", default=str(PROJECT_ROOT / DEFAULT_RESULTS_DIRECTORY))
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
    parser.add_argument("--video-mini-batch-size", type=int, default=1)
    parser.add_argument("--max-video-tokens", type=int, default=64)
    parser.add_argument("--max-audio-recordings", type=int, default=3)
    parser.add_argument("--max-audio-tokens", type=int, default=18)
    parser.add_argument("--max-cache-patients", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--decoder-local-files-only", action="store_true")
    parser.add_argument("--audio-local-files-only", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    test(build_argparser().parse_args())







