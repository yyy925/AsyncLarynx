"""Train the pathology-aware WavLM-ECAPA audio encoder."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[3]

from paired_av.engine import audio_training_utils as audio_base  # noqa: E402
from paired_av.models.audio_encoder import (  # noqa: E402
    MODEL_VARIANT,
    PathologyAwareAudioClassifier,
)


CLASS_NAMES = ["high-risk", "low-risk", "no-lesion"]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_config(args):
    return {
        "num_classes": args.num_classes,
        "embedding_dim": args.embedding_dim,
        "token_dim": args.token_dim,
        "num_evidence_tokens": args.num_evidence_tokens,
        "pretrained_audio_name": args.pretrained_audio_name,
        "ecapa_channels": args.ecapa_channels,
        "ecapa_output_channels": args.ecapa_output_channels,
        "wavlm_unfreeze_layers": args.wavlm_unfreeze_layers,
        "wavlm_batch_size": args.wavlm_batch_size,
        "local_files_only": args.local_files_only,
        "dropout": args.dropout,
    }


def checkpoint_payload(model, optimizer, epoch, metric, args):
    return {
        "model_variant": MODEL_VARIANT,
        "epoch": int(epoch),
        "best_metric": float(metric),
        "selection_metric": "validation_macro_f1",
        "model_config": dict(model.config),
        "model_state_dict": model.compact_state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "args": vars(args),
        "class_names": list(CLASS_NAMES),
    }


def atomic_save(payload, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def cosine_factor(epoch, epochs, minimum=0.05):
    progress = min(max(epoch, 0), epochs) / max(1, epochs)
    return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(args):
    audio_base.set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    print(f"Using device: {device}, amp={amp_enabled}")

    train_samples, val_samples = audio_base.prepare_samples(args)
    if not train_samples or not val_samples:
        raise RuntimeError("Audio train/validation split is empty.")
    processor = audio_base.PhraseAudioProcessor(
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        phrase_frames=args.phrase_frames,
        chunk_seconds=args.chunk_seconds,
        num_chunks=args.num_chunks,
        cache_dir=args.audio_cache_dir,
        name_mask_start=args.name_mask_start,
        name_mask_end=args.name_mask_end,
        name_mask_probability=args.name_mask_probability,
        mask_name_at_inference=args.mask_name_at_inference,
    )
    train_dataset = audio_base.PAEFAudioDataset(train_samples, processor, train=True)
    val_dataset = audio_base.PAEFAudioDataset(val_samples, processor, train=False)
    train_loader = audio_base.build_loader(
        train_dataset, args.batch_size, args.num_workers, train=True
    )
    val_loader = audio_base.build_loader(
        val_dataset, args.val_batch_size, args.num_workers, train=False
    )

    model = PathologyAwareAudioClassifier(**model_config(args)).to(device)
    model.configure_wavlm_unfreeze(0)
    task_parameters = model.task_parameters()
    wavlm_parameters = model.selected_wavlm_parameters()
    groups = [{"params": task_parameters, "lr": args.lr, "name": "audio_head"}]
    if wavlm_parameters:
        groups.append(
            {"params": wavlm_parameters, "lr": args.wavlm_lr, "name": "wavlm_top"}
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: cosine_factor(epoch, args.epochs),
    )
    gradient_parameters = task_parameters + wavlm_parameters
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    weights = audio_base.class_weights(
        [sample["label"] for sample in train_samples],
        args.num_classes,
        device,
        power=args.class_weight_power,
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=args.label_smoothing
    )
    print(
        f"Audio parameters: task={sum(p.numel() for p in task_parameters):,}, "
        f"selected_wavlm={sum(p.numel() for p in wavlm_parameters):,}; "
        f"WavLM layers unfreeze after epoch {args.frozen_epochs}."
    )

    if args.dry_run:
        batch = audio_base.move_batch(next(iter(train_loader)), device)
        model.train()
        with torch.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
            output = audio_base.forward_audio(model, batch)
            losses = audio_base.compute_loss(output, batch["label"], criterion, args)
        losses[0].backward()
        gradient = sum(
            float(parameter.grad.abs().sum().item())
            for parameter in task_parameters
            if parameter.grad is not None
        )
        print(
            f"Audio dry run OK: logits={tuple(output['logits'].shape)}, "
            f"tokens={tuple(output['phrase_tokens'].shape)}, "
            f"loss={float(losses[0].item()):.4f}, task_grad_l1={gradient:.4f}"
        )
        return

    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history = []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        active_layers = args.wavlm_unfreeze_layers if epoch > args.frozen_epochs else 0
        model.configure_wavlm_unfreeze(active_layers)
        model.train()
        running_loss = 0.0
        samples_seen = 0
        labels_all = []
        predictions = []
        start = time.time()
        progress = tqdm(
            train_loader, desc=f"Audio epoch {epoch}/{args.epochs}", leave=False
        )
        for step, raw_batch in enumerate(progress):
            batch = audio_base.move_batch(raw_batch, device)
            with torch.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                output = audio_base.forward_audio(model, batch)
                losses = audio_base.compute_loss(
                    output, batch["label"], criterion, args
                )
                scaled_loss = losses[0] / args.accumulation_steps
            if not torch.isfinite(scaled_loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(scaled_loss).backward()
            should_step = (step + 1) % args.accumulation_steps == 0 or step + 1 == len(
                train_loader
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    gradient_parameters, args.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            batch_size = batch["label"].size(0)
            samples_seen += batch_size
            running_loss += float(losses[0].detach().item()) * batch_size
            labels_all.extend(batch["label"].detach().cpu().tolist())
            predictions.extend(output["logits"].argmax(dim=1).detach().cpu().tolist())
        scheduler.step()

        validation_losses, validation, val_labels, val_predictions = audio_base.evaluate(
            model, val_loader, criterion, args, device, amp_enabled
        )
        training = audio_base.metrics(labels_all, predictions)
        row = {
            "epoch": epoch,
            "wavlm_unfrozen_layers": active_layers,
            "train_loss": running_loss / max(1, samples_seen),
            "train_macro_f1": training["macro_f1"],
            "val_loss": validation_losses["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
            "val_high_recall": float(validation["recall"][0]),
            "val_low_recall": float(validation["recall"][1]),
            "val_no_lesion_recall": float(validation["recall"][2]),
            "head_lr": optimizer.param_groups[0]["lr"],
            "wavlm_lr": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0,
            "time_seconds": time.time() - start,
        }
        history.append(row)
        write_csv(os.path.join(args.save_dir, "audio_history.csv"), history)
        layer_weights = model.encoder.wavlm.normalized_layer_weights().detach().cpu()
        top_layers = torch.topk(layer_weights, k=min(3, layer_weights.numel())).indices.tolist()
        print(
            f"Epoch {epoch}: loss={row['train_loss']:.4f}, "
            f"train_f1={row['train_macro_f1']:.4f}, val_acc={row['val_accuracy']:.4f}, "
            f"val_f1={row['val_macro_f1']:.4f}, "
            f"recall={[round(float(x), 4) for x in validation['recall']]}, "
            f"wavlm_unfrozen={active_layers}, time={row['time_seconds']:.1f}s"
        )
        print(
            "  WavLM mixture: "
            + ", ".join(
                f"layer_{index}={layer_weights[index].item():.3f}"
                for index in top_layers
            )
        )

        improved = validation["macro_f1"] > best_f1 + args.min_delta
        if improved:
            best_f1 = float(validation["macro_f1"])
            best_epoch = epoch
            stale_epochs = 0
            atomic_save(
                checkpoint_payload(model, None, epoch, best_f1, args),
                os.path.join(args.save_dir, "best_audio_model.pth"),
            )
            report = classification_report(
                val_labels,
                val_predictions,
                labels=[0, 1, 2],
                target_names=CLASS_NAMES,
                digits=4,
                zero_division=0,
            )
            with open(
                os.path.join(args.save_dir, "best_audio_report.txt"),
                "w",
                encoding="utf-8",
            ) as handle:
                handle.write(f"best_epoch: {best_epoch}\n")
                handle.write(f"validation_macro_f1: {best_f1:.6f}\n\n")
                handle.write(report)
        else:
            stale_epochs += 1
        atomic_save(
            checkpoint_payload(model, optimizer, epoch, best_f1, args),
            os.path.join(args.save_dir, "last_audio_model.pth"),
        )
        if args.save_freq > 0 and epoch % args.save_freq == 0:
            atomic_save(
                checkpoint_payload(model, None, epoch, validation["macro_f1"], args),
                os.path.join(args.save_dir, f"audio_epoch_{epoch}.pth"),
            )
        if args.patience > 0 and stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}.")
            break
    print(f"Audio training complete: best val Macro-F1={best_f1:.4f} at epoch {best_epoch}.")


def build_argparser():
    parser = argparse.ArgumentParser(
        description="Train the pathology-aware WavLM-ECAPA audio encoder."
    )
    parser.add_argument("--audio-root", default="data/audio")
    parser.add_argument("--audio-cache-dir", default="outputs/audio_cache")
    parser.add_argument(
        "--train-split-file",
        default=str(PROJECT_ROOT / "splits" / "train.txt"),
    )
    parser.add_argument(
        "--val-split-file",
        default=str(PROJECT_ROOT / "splits" / "val.txt"),
    )
    parser.add_argument(
        "--test-split-file",
        default="splits/test.txt",
    )
    parser.add_argument("--save-dir", default=str(PROJECT_ROOT / "outputs" / "audio"))
    parser.add_argument("--paired-only", action="store_true", default=True)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--phrase-frames", type=int, default=800)
    parser.add_argument("--chunk-seconds", type=float, default=6.0)
    parser.add_argument("--num-chunks", type=int, default=3)
    parser.add_argument("--name-mask-start", type=float, default=0.10)
    parser.add_argument("--name-mask-end", type=float, default=0.42)
    parser.add_argument("--name-mask-probability", type=float, default=0.75)
    parser.add_argument("--mask-name-at-inference", action="store_true", default=True)
    parser.add_argument(
        "--keep-name-at-inference", dest="mask_name_at_inference", action="store_false"
    )
    parser.add_argument("--embedding-dim", type=int, default=192)
    parser.add_argument("--token-dim", type=int, default=192)
    parser.add_argument("--num-evidence-tokens", type=int, default=6)
    parser.add_argument("--pretrained-audio-name", default="microsoft/wavlm-base-plus")
    parser.add_argument("--ecapa-channels", type=int, default=256)
    parser.add_argument("--ecapa-output-channels", type=int, default=384)
    parser.add_argument("--wavlm-unfreeze-layers", type=int, default=2)
    parser.add_argument("--wavlm-batch-size", type=int, default=2)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--frozen-epochs", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wavlm-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=5.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weight-power", type=float, default=0.0)
    parser.add_argument("--lambda-macro-f1", type=float, default=0.35)
    parser.add_argument("--lambda-supcon", type=float, default=0.02)
    parser.add_argument("--contrastive-temperature", type=float, default=0.12)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-freq", type=int, default=5)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    return parser


def main() -> None:
    train(build_argparser().parse_args())


if __name__ == "__main__":
    main()






