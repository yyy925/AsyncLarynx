import argparse
import gc
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from paired_av.data.token_dataset import (
    SemanticTokenDataset,
    balanced_sampler,
    class_weights,
    classification_metrics,
    collate_token_records,
    create_or_load_token_cache,
    move_token_batch,
    set_seed,
    soft_macro_f1_loss,
    synthetic_token_records,
    write_csv,
)
from paired_av.models.semantic_fusion import PairedAudioVisualFusion
from paired_av.data.feature_extraction import (
    PatientWindowBagDataset,
    AudioCheckpointEncoder,
    PADSNetTokenEncoder,
    audio_processor_from_checkpoint,
    encode_audio_paths,
    encode_online_patient,
    extract_patient_records,
    js_consistency,
    refresh_audio_records,
    stochastic_valid_mask,
    symmetric_kl_from_logits,
)
from paired_av.data.splits import prepare_split_files


MODEL_VARIANT = "paired_av_qwen_lora"
LEGACY_MODEL_VARIANTS = {"pathology_audio_qwen_fusion_v15"}
MODEL_CLASS = PairedAudioVisualFusion
VERSION_LABEL = "PairedAV"
OUTPUT_PREFIX = "paired_av"
DEFAULT_SAVE_DIRECTORY = "outputs/fusion"
MODEL_SELECTION_FN = None


def selection_metric(metrics, args):
    if MODEL_SELECTION_FN is None:
        return float(metrics["main"]["macro_f1"])
    return float(MODEL_SELECTION_FN(metrics, args))


def sample_modality_routes(batch, dropout_probability):
    video = batch["has_video"].clone()
    audio = batch["has_audio"].clone()
    if dropout_probability <= 0:
        return video, audio
    paired = (video > 0.5) & (audio > 0.5)
    values = torch.rand_like(video)
    drop_video = paired & (values < dropout_probability * 0.5)
    drop_audio = paired & (values >= dropout_probability * 0.5) & (
        values < dropout_probability
    )
    video[drop_video] = 0.0
    audio[drop_audio] = 0.0
    return video, audio


def masked_cross_entropy(criterion, logits, labels, mask):
    mask = mask.bool()
    if not mask.any():
        return logits.sum() * 0.0
    return criterion(logits[mask], labels[mask])


def compute_losses(output, batch, criterion, args):
    labels = batch["label"]
    route_video = output["route_has_video"] > 0.5
    route_audio = output["route_has_audio"] > 0.5
    paired = route_video & route_audio
    main = criterion(output["logits"], labels)
    macro = soft_macro_f1_loss(output["logits"], labels, args.num_classes)
    video = masked_cross_entropy(
        criterion, output["video_logits"], labels, batch["has_video"] > 0.5
    )
    audio = masked_cross_entropy(
        criterion, output["audio_logits"], labels, batch["has_audio"] > 0.5
    )
    joint_anchor = masked_cross_entropy(criterion, output["anchor_logits"], labels, paired)
    video_anchor = masked_cross_entropy(
        criterion, output["video_anchor_logits"], labels, batch["has_video"] > 0.5
    )
    audio_anchor = masked_cross_entropy(
        criterion, output["audio_anchor_logits"], labels, batch["has_audio"] > 0.5
    )
    anchor = joint_anchor + 0.25 * (video_anchor + audio_anchor)
    video_residual = output["video_logits"] - batch["video_base_logits"].float()
    audio_residual = output["audio_logits"] - batch["audio_base_logits"].float()
    residual = video_residual.square().mean() + audio_residual.square().mean()
    query = output["logits"].sum() * 0.0
    if all(
        key in output
        for key in ("video_query_logits", "audio_query_logits", "joint_query_logits")
    ):
        query = (
            criterion(output["video_query_logits"], labels)
            + criterion(output["audio_query_logits"], labels)
            + criterion(output["joint_query_logits"], labels)
        ) / 3.0
    total = (
        main
        + args.lambda_macro_f1 * macro
        + args.lambda_video * video
        + args.lambda_audio * audio
        + args.lambda_text_anchor * anchor
        + args.lambda_branch_residual * residual
        + getattr(args, "lambda_class_query", 0.0) * query
    )
    return {
        "loss": total,
        "main": main.detach(),
        "macro": macro.detach(),
        "video": video.detach(),
        "audio": audio.detach(),
        "anchor": anchor.detach(),
        "residual": residual.detach(),
        "query": query.detach(),
    }


def decoder_amp_dtype(model):
    if model.decoder_backend == "qwen":
        dtype = next(model.decoder.parameters()).dtype
        if dtype in (torch.float16, torch.bfloat16):
            return dtype
    return torch.float16


def _metric(labels, predictions):
    if not labels:
        return None
    result = classification_metrics(labels, predictions)
    result["patients"] = len(labels)
    return result


@torch.no_grad()
def evaluate_cached(model, loader, device, amp_enabled, amp_dtype):
    model.eval()
    labels = []
    main_predictions = []
    video_predictions = []
    audio_predictions = []
    base_video_predictions = []
    base_audio_predictions = []
    paired_flags = []
    for raw_batch in loader:
        batch = move_token_batch(raw_batch, device)
        with torch.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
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
        labels.extend(batch["label"].cpu().tolist())
        main_predictions.extend(output["logits"].argmax(dim=1).cpu().tolist())
        video_predictions.extend(output["video_logits"].argmax(dim=1).cpu().tolist())
        audio_predictions.extend(output["audio_logits"].argmax(dim=1).cpu().tolist())
        base_video_predictions.extend(batch["video_base_logits"].argmax(dim=1).cpu().tolist())
        base_audio_predictions.extend(batch["audio_base_logits"].argmax(dim=1).cpu().tolist())
        paired_flags.extend(((batch["has_video"] > 0.5) & (batch["has_audio"] > 0.5)).cpu().tolist())
    audio_labels = [label for label, paired in zip(labels, paired_flags) if paired]
    return {
        "main": _metric(labels, main_predictions),
        "video": _metric(labels, video_predictions),
        "audio": _metric(
            audio_labels,
            [pred for pred, paired in zip(audio_predictions, paired_flags) if paired],
        ),
        "base_video": _metric(labels, base_video_predictions),
        "base_audio": _metric(
            audio_labels,
            [pred for pred, paired in zip(base_audio_predictions, paired_flags) if paired],
        ),
    }


def build_model_config(args, records):
    return {
        "video_input_dim": int(records[0]["video_tokens"].shape[-1]),
        "audio_input_dim": int(records[0]["audio_tokens"].shape[-1]),
        "num_classes": args.num_classes,
        "bridge_dim": args.bridge_dim,
        "semantic_dim": args.semantic_dim,
        "num_video_queries": args.num_video_queries,
        "num_audio_queries": args.num_audio_queries,
        "resampler_layers": args.resampler_layers,
        "resampler_heads": args.resampler_heads,
        "interaction_layers": args.interaction_layers,
        "decoder_backend": args.decoder_backend,
        "decoder_name": args.decoder_name,
        "decoder_dtype": args.decoder_dtype,
        "decoder_local_files_only": args.decoder_local_files_only,
        "tiny_hidden_size": args.tiny_hidden_size,
        "tiny_layers": args.tiny_layers,
        "dropout": args.dropout,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_last_layers": args.lora_last_layers,
        "lora_targets": args.lora_targets,
    }


def atomic_torch_save(payload, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def checkpoint_payload(
    model,
    epoch,
    best_metric,
    args,
    training_stage,
    optimizer=None,
    scheduler=None,
    scaler=None,
    video_encoder=None,
    audio_encoder=None,
):
    return {
        "model_variant": MODEL_VARIANT,
        "training_stage": training_stage,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model_config": dict(model.config),
        "compact_state_dict": model.compact_state_dict(),
        "video_unfreeze_scope": video_encoder.scope if video_encoder is not None else "none",
        "audio_unfreeze_scope": audio_encoder.scope if audio_encoder is not None else "none",
        "video_tuned_state_dict": (
            video_encoder.compact_state_dict() if video_encoder is not None else {}
        ),
        "audio_tuned_state_dict": (
            audio_encoder.compact_state_dict() if audio_encoder is not None else {}
        ),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "args": vars(args),
        "class_names": ["high-risk", "low-risk", "no-lesion"],
    }


def load_fusion_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    supported = {MODEL_VARIANT, *LEGACY_MODEL_VARIANTS}
    if checkpoint.get("model_variant") not in supported:
        raise ValueError(f"Not a {VERSION_LABEL} checkpoint: {path}")
    return checkpoint


def _optimizer_groups(model, args, audio_encoder=None, video_encoder=None, online=False):
    groups = []
    fusion = model.fusion_parameters()
    if fusion:
        groups.append(
            {
                "params": fusion,
                "lr": args.online_fusion_lr if online else args.lr,
                "name": "fusion",
            }
        )
    lora = model.lora_parameters()
    if lora:
        groups.append({"params": lora, "lr": args.lora_lr, "name": "qwen_lora"})
    if audio_encoder is not None and audio_encoder.trainable_parameters():
        groups.append(
            {
                "params": audio_encoder.trainable_parameters(),
                "lr": args.audio_lr,
                "name": "audio_tail",
            }
        )
    if video_encoder is not None and video_encoder.trainable_parameters():
        groups.append(
            {
                "params": video_encoder.trainable_parameters(),
                "lr": args.video_lr,
                "name": "video_tail",
            }
        )
    return groups


def _gradient_parameters(optimizer):
    return [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad
    ]


def prepare_records(args, device):
    if args.dry_run:
        train_count = 6 if args.dry_run_with_qwen else 18
        val_count = 3 if args.dry_run_with_qwen else 9
        train_records = synthetic_token_records(train_count, args.seed)
        val_records = synthetic_token_records(val_count, args.seed + 1)
        if not args.dry_run_with_qwen:
            args.decoder_backend = "transformer"
            args.decoder_dtype = "float32"
        return "", "", train_records, val_records
    train_split, val_split, _ = prepare_split_files(
        args.train_split_file,
        args.save_dir,
        args.val_ratio,
        args.val_split_seed,
    )
    cache_dir = args.feature_cache_dir or os.path.join(args.save_dir, "feature_cache")
    os.makedirs(cache_dir, exist_ok=True)
    train_records = create_or_load_token_cache(
        args,
        train_split,
        os.path.join(cache_dir, f"{OUTPUT_PREFIX}_train_tokens.pt"),
        require_audio=True,
        device=device,
    )
    val_records = create_or_load_token_cache(
        args,
        val_split,
        os.path.join(cache_dir, f"{OUTPUT_PREFIX}_val_tokens.pt"),
        require_audio=True,
        device=device,
    )
    return train_split, val_split, train_records, val_records


def _make_stochastic_view(batch, args):
    view = dict(batch)
    view["video_valid"] = stochastic_valid_mask(
        batch["video_valid"], args.train_video_tokens
    )
    view["audio_valid"] = stochastic_valid_mask(
        batch["audio_valid"], args.train_audio_tokens
    )
    return view


def _forward_model(model, batch, route_video, route_audio):
    return model(
        video_tokens=batch["video_tokens"],
        video_valid=batch["video_valid"],
        audio_tokens=batch["audio_tokens"],
        audio_valid=batch["audio_valid"],
        video_base_logits=batch["video_base_logits"],
        audio_base_logits=batch["audio_base_logits"],
        has_video=batch["has_video"],
        has_audio=batch["has_audio"],
        audio_quality=batch["audio_quality"],
        route_has_video=route_video,
        route_has_audio=route_audio,
    )


def train_cached_stage(args, device, train_records, val_records):
    train_dataset = SemanticTokenDataset(train_records, paired_only=True)
    val_dataset = SemanticTokenDataset(val_records, paired_only=True)
    if not train_dataset.records or not val_dataset.records:
        raise RuntimeError(
            f"{VERSION_LABEL} requires non-empty paired train and validation datasets."
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=balanced_sampler(train_dataset),
        num_workers=args.num_workers,
        collate_fn=collate_token_records,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_token_records,
        pin_memory=device.type == "cuda",
    )

    resume = load_fusion_checkpoint(args.resume) if args.resume else None
    config = dict(resume["model_config"]) if resume else build_model_config(args, train_records)
    if args.decoder_local_files_only:
        config["decoder_local_files_only"] = True
    model = MODEL_CLASS(**config).to(device)
    if resume:
        model.load_compact_state_dict(resume["compact_state_dict"])
    model.set_lora_trainable(False)
    groups = _optimizer_groups(model, args)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )
    start_epoch = 0
    best_f1 = -1.0
    best_lora_f1 = -1.0
    if resume:
        start_epoch = int(resume.get("epoch", 0))
        best_f1 = float(resume.get("best_metric", -1.0))
        if resume.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(resume["optimizer_state_dict"])
        if resume.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume["scheduler_state_dict"])

    weight = class_weights(train_dataset.records, args.num_classes, args.class_weight_power).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = decoder_amp_dtype(model)
    scaler_enabled = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    if resume and scaler_enabled and resume.get("scaler_state_dict") is not None:
        scaler.load_state_dict(resume["scaler_state_dict"])

    print(
        f"{VERSION_LABEL} cached stage: fusion={sum(p.numel() for p in model.fusion_parameters()):,}, "
        f"qwen_lora={model.lora_parameter_count():,}, modules={len(model.lora_module_names)}"
    )
    history = []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs):
        lora_enabled = epoch + 1 >= args.lora_start_epoch
        model.set_lora_trainable(lora_enabled)
        model.train()
        totals = {
            key: 0.0
            for key in (
                "loss",
                "main",
                "macro",
                "video",
                "audio",
                "anchor",
                "residual",
                "query",
                "bag_js",
            )
        }
        patients = 0
        start = time.time()
        for step, raw_batch in enumerate(
            tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{args.epochs} [{VERSION_LABEL} cached]",
                leave=False,
            )
        ):
            batch = move_token_batch(raw_batch, device)
            route_video, route_audio = sample_modality_routes(batch, args.modality_dropout)
            first_view = _make_stochastic_view(batch, args)
            with torch.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                first_output = _forward_model(model, first_view, route_video, route_audio)
                first_losses = compute_losses(first_output, first_view, criterion, args)
                total_loss = first_losses["loss"]
                bag_js = total_loss.new_zeros(())
                if args.bag_views > 1:
                    second_view = _make_stochastic_view(batch, args)
                    second_output = _forward_model(model, second_view, route_video, route_audio)
                    second_losses = compute_losses(second_output, second_view, criterion, args)
                    total_loss = 0.5 * (first_losses["loss"] + second_losses["loss"])
                    bag_js = js_consistency(first_output["logits"], second_output["logits"])
                    total_loss = total_loss + args.lambda_bag_consistency * bag_js
                scaled_loss = total_loss / args.accumulation_steps
            if scaler_enabled:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            should_step = (step + 1) % args.accumulation_steps == 0 or step + 1 == len(train_loader)
            if should_step:
                if scaler_enabled:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(_gradient_parameters(optimizer), args.max_grad_norm)
                if scaler_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            size = batch["label"].size(0)
            patients += size
            totals["loss"] += float(total_loss.detach().item()) * size
            totals["bag_js"] += float(bag_js.detach().item()) * size
            for key in ("main", "macro", "video", "audio", "anchor", "residual", "query"):
                totals[key] += float(first_losses[key].item()) * size
        scheduler.step()
        metrics = evaluate_cached(model, val_loader, device, amp_enabled, amp_dtype)
        main = metrics["main"]
        current_selection_metric = selection_metric(metrics, args)
        elapsed = time.time() - start
        row = {
            "epoch": epoch + 1,
            "stage": "cached_lora" if lora_enabled else "cached_adapter",
            "train_loss": totals["loss"] / max(1, patients),
            "train_bag_js": totals["bag_js"] / max(1, patients),
            "train_class_query": totals["query"] / max(1, patients),
            "val_accuracy": main["accuracy"],
            "val_macro_f1": main["macro_f1"],
            "val_video_f1": metrics["video"]["macro_f1"],
            "val_audio_f1": metrics["audio"]["macro_f1"],
            "val_selection_metric": current_selection_metric,
            "high_risk_recall": float(main["recall"][0]),
            "lora_enabled": int(lora_enabled),
            "fusion_lr": optimizer.param_groups[0]["lr"],
            "time_seconds": elapsed,
        }
        history.append(row)
        write_csv(
            os.path.join(args.save_dir, f"{OUTPUT_PREFIX}_cached_history.csv"), history
        )
        print(
            f"Epoch {epoch + 1}: stage={row['stage']}, loss={row['train_loss']:.4f}, "
            f"val_acc={main['accuracy']:.4f}, val_f1={main['macro_f1']:.4f}, "
            f"video_f1={row['val_video_f1']:.4f}, audio_f1={row['val_audio_f1']:.4f}, "
            f"select={row['val_selection_metric']:.4f}, "
            f"high_recall={row['high_risk_recall']:.4f}, bag_js={row['train_bag_js']:.4f}, "
            f"query={row['train_class_query']:.4f}, "
            f"time={elapsed:.1f}s"
        )
        common = dict(
            model=model,
            epoch=epoch + 1,
            best_metric=best_f1,
            args=args,
            training_stage=row["stage"],
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if scaler_enabled else None,
        )
        if current_selection_metric > best_f1:
            best_f1 = current_selection_metric
            common["best_metric"] = best_f1
            lightweight = dict(common)
            lightweight.update(optimizer=None, scheduler=None, scaler=None)
            atomic_torch_save(
                checkpoint_payload(**lightweight), os.path.join(args.save_dir, "best_model.pth")
            )
        if lora_enabled and current_selection_metric > best_lora_f1:
            best_lora_f1 = current_selection_metric
            lora_best = dict(common)
            lora_best["best_metric"] = best_lora_f1
            lora_best.update(optimizer=None, scheduler=None, scaler=None)
            atomic_torch_save(
                checkpoint_payload(**lora_best),
                os.path.join(args.save_dir, "best_lora_model.pth"),
            )
        common["best_metric"] = best_f1
        atomic_torch_save(
            checkpoint_payload(**common), os.path.join(args.save_dir, "last_model.pth")
        )
        if args.save_freq > 0 and (epoch + 1) % args.save_freq == 0:
            lightweight = dict(common)
            lightweight.update(optimizer=None, scheduler=None, scaler=None)
            atomic_torch_save(
                checkpoint_payload(**lightweight),
                os.path.join(args.save_dir, f"model_epoch_{epoch + 1}.pth"),
            )
        if args.dry_run:
            break
    lora_path = os.path.join(args.save_dir, "best_lora_model.pth")
    return lora_path if os.path.isfile(lora_path) else os.path.join(args.save_dir, "best_model.pth")


def _refresh_audio_batch(raw_batch, batch, audio_encoder, processor, device, args, train):
    audio_items = []
    for packed_paths in raw_batch["audio_path"]:
        paths = [path for path in str(packed_paths).split("|") if path]
        audio_items.append(
            encode_audio_paths(
                paths,
                audio_encoder,
                processor,
                device,
                train=train,
                max_recordings=args.max_audio_recordings,
                max_tokens=args.max_audio_tokens,
            )
        )
    batch["audio_tokens"] = pad_sequence(
        [item["tokens"] for item in audio_items], batch_first=True
    )
    batch["audio_valid"] = pad_sequence(
        [item["valid"] for item in audio_items], batch_first=True, padding_value=False
    )
    batch["audio_base_logits"] = torch.stack([item["base_logits"] for item in audio_items])
    batch["audio_quality"] = torch.stack([item["quality"] for item in audio_items]).view(-1)
    batch["has_audio"] = torch.stack([item["has_audio"] for item in audio_items]).view(-1)
    return batch


def _single_patient_collate(samples):
    if len(samples) != 1:
        raise ValueError("Online video fine-tuning requires batch_size=1.")
    return samples[0]


def _raw_patient_sampler(dataset):
    labels = [int(label) for _, label in dataset.raw_data_list]
    counts = {label: labels.count(label) for label in set(labels)}
    weights = [1.0 / counts[label] for label in labels]
    print(f"{VERSION_LABEL} online patient-balanced sampler: {counts}")
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _build_online_patient_dataset(args, split_file, train):
    return PatientWindowBagDataset(
        data_root=args.data_root,
        mask_root=args.mask_root,
        split_file=split_file,
        audio_root=args.audio_root,
        audio_cache_dir=args.audio_cache_dir,
        require_audio=True,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        audio_target_frames=args.phrase_frames,
        slide_step=args.slide_step,
        skip_frames_3d_32=args.skip_frames,
        train=train,
        max_windows=args.online_video_windows if train else 0,
    )


def _reference_map(records):
    return {
        (record["patient"], int(torch.as_tensor(record["label"]).item())): record
        for record in records
    }


def _online_validation_records(
    args,
    val_records,
    val_split,
    video_encoder,
    audio_encoder,
    processor,
    device,
):
    if args.video_unfreeze_scope == "none":
        return refresh_audio_records(
            val_records,
            audio_encoder,
            processor,
            device,
            max_audio_recordings=args.max_audio_recordings,
            max_audio_tokens=args.max_audio_tokens,
        )
    dataset = _build_online_patient_dataset(args, val_split, train=False)
    return extract_patient_records(
        dataset,
        video_encoder,
        audio_encoder,
        processor,
        device,
        video_mini_batch_size=args.video_mini_batch_size,
        max_video_tokens=args.max_video_tokens,
        max_audio_recordings=args.max_audio_recordings,
        max_audio_tokens=args.max_audio_tokens,
    )


def train_online_stage(
    args,
    device,
    train_split,
    val_split,
    train_records,
    val_records,
    resume_path,
):
    if not resume_path:
        raise ValueError("The online stage requires --resume or a completed cached stage.")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    checkpoint = load_fusion_checkpoint(resume_path)
    config = dict(checkpoint["model_config"])
    if args.decoder_local_files_only:
        config["decoder_local_files_only"] = True
    model = MODEL_CLASS(**config).to(device)
    model.load_compact_state_dict(checkpoint["compact_state_dict"])
    model.set_lora_trainable(True)

    audio_encoder = AudioCheckpointEncoder(
        args.audio_checkpoint,
        scope=args.audio_unfreeze_scope,
        device=device,
        local_files_only=args.audio_local_files_only,
    )
    processor = audio_processor_from_checkpoint(args, audio_encoder.checkpoint)
    video_encoder = None
    if args.video_unfreeze_scope != "none":
        video_encoder = PADSNetTokenEncoder(
            args.video_checkpoint,
            scope=args.video_unfreeze_scope,
            num_classes=args.num_classes,
        ).to(device)
    if checkpoint.get("training_stage") == "online_selective":
        if checkpoint.get("audio_tuned_state_dict"):
            audio_encoder.load_compact_state_dict(checkpoint["audio_tuned_state_dict"])
        if video_encoder is not None and checkpoint.get("video_tuned_state_dict"):
            video_encoder.load_compact_state_dict(checkpoint["video_tuned_state_dict"])

    groups = _optimizer_groups(model, args, audio_encoder, video_encoder, online=True)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.online_epochs),
        eta_min=min(args.video_lr, args.audio_lr, args.lora_lr) * 0.1,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = decoder_amp_dtype(model)
    scaler_enabled = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    weight = class_weights(train_records, args.num_classes, args.class_weight_power).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    references = _reference_map(train_records)

    if args.video_unfreeze_scope == "none":
        dataset = SemanticTokenDataset(train_records, paired_only=True)
        train_loader = DataLoader(
            dataset,
            batch_size=args.online_batch_size,
            sampler=balanced_sampler(dataset),
            num_workers=0,
            collate_fn=collate_token_records,
        )
    else:
        dataset = _build_online_patient_dataset(args, train_split, train=True)
        train_loader = DataLoader(
            dataset,
            batch_size=1,
            sampler=_raw_patient_sampler(dataset),
            num_workers=0,
            collate_fn=_single_patient_collate,
        )

    print(
        f"{VERSION_LABEL} online stage trainable parameters: "
        f"fusion={sum(p.numel() for p in model.fusion_parameters()):,}, "
        f"lora={model.lora_parameter_count():,}, "
        f"audio={sum(p.numel() for p in audio_encoder.trainable_parameters()):,}, "
        f"video={sum(p.numel() for p in video_encoder.trainable_parameters()) if video_encoder else 0:,}"
    )
    best_f1 = -1.0
    history = []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.online_epochs):
        model.train()
        audio_encoder.train()
        if video_encoder is not None:
            video_encoder.train()
        totals = {key: 0.0 for key in ("loss", "main", "audio", "video", "distill")}
        patients = 0
        start = time.time()
        for step, raw in enumerate(
            tqdm(
                train_loader,
                desc=f"Online {epoch + 1}/{args.online_epochs} [{VERSION_LABEL}]",
                leave=False,
            )
        ):
            if args.video_unfreeze_scope == "none":
                batch = move_token_batch(raw, device)
                reference_video = batch["video_base_logits"].detach()
                reference_audio = batch["audio_base_logits"].detach()
                batch = _refresh_audio_batch(
                    raw, batch, audio_encoder, processor, device, args, train=True
                )
            else:
                batch = encode_online_patient(
                    raw,
                    video_encoder,
                    audio_encoder,
                    processor,
                    device,
                    train=True,
                    video_mini_batch_size=args.video_mini_batch_size,
                    max_video_tokens=args.max_video_tokens,
                    max_audio_recordings=args.max_audio_recordings,
                    max_audio_tokens=args.max_audio_tokens,
                )
                reference = references.get((raw["patient"], int(raw["label"].item())))
                reference_video = (
                    reference["video_base_logits"].to(device).view(1, -1)
                    if reference is not None
                    else batch["video_base_logits"].detach()
                )
                reference_audio = (
                    reference["audio_base_logits"].to(device).view(1, -1)
                    if reference is not None
                    else batch["audio_base_logits"].detach()
                )
            batch["video_valid"] = stochastic_valid_mask(
                batch["video_valid"], args.train_video_tokens
            )
            batch["audio_valid"] = stochastic_valid_mask(
                batch["audio_valid"], args.train_audio_tokens
            )
            route_video, route_audio = sample_modality_routes(batch, args.modality_dropout)
            with torch.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                output = _forward_model(model, batch, route_video, route_audio)
                losses = compute_losses(output, batch, criterion, args)
                distill = symmetric_kl_from_logits(
                    batch["video_base_logits"], reference_video
                ) + symmetric_kl_from_logits(batch["audio_base_logits"], reference_audio)
                total_loss = losses["loss"] + args.lambda_encoder_distill * distill
                scaled_loss = total_loss / args.accumulation_steps
            if scaler_enabled:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            should_step = (step + 1) % args.accumulation_steps == 0 or step + 1 == len(train_loader)
            if should_step:
                if scaler_enabled:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(_gradient_parameters(optimizer), args.max_grad_norm)
                if scaler_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            size = batch["label"].size(0)
            patients += size
            totals["loss"] += float(total_loss.detach().item()) * size
            totals["main"] += float(losses["main"].item()) * size
            totals["audio"] += float(losses["audio"].item()) * size
            totals["video"] += float(losses["video"].item()) * size
            totals["distill"] += float(distill.detach().item()) * size
        scheduler.step()

        validation_records = _online_validation_records(
            args,
            val_records,
            val_split,
            video_encoder,
            audio_encoder,
            processor,
            device,
        )
        validation_dataset = SemanticTokenDataset(validation_records, paired_only=True)
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_token_records,
        )
        metrics = evaluate_cached(model, validation_loader, device, amp_enabled, amp_dtype)
        main = metrics["main"]
        current_selection_metric = selection_metric(metrics, args)
        elapsed = time.time() - start
        row = {
            "epoch": epoch + 1,
            "stage": "online_selective",
            "train_loss": totals["loss"] / max(1, patients),
            "train_distill": totals["distill"] / max(1, patients),
            "val_accuracy": main["accuracy"],
            "val_macro_f1": main["macro_f1"],
            "val_video_f1": metrics["video"]["macro_f1"],
            "val_audio_f1": metrics["audio"]["macro_f1"],
            "val_selection_metric": current_selection_metric,
            "high_risk_recall": float(main["recall"][0]),
            "time_seconds": elapsed,
        }
        history.append(row)
        write_csv(
            os.path.join(args.save_dir, f"{OUTPUT_PREFIX}_online_history.csv"), history
        )
        print(
            f"Online {epoch + 1}: loss={row['train_loss']:.4f}, "
            f"distill={row['train_distill']:.4f}, val_acc={main['accuracy']:.4f}, "
            f"val_f1={main['macro_f1']:.4f}, video_f1={row['val_video_f1']:.4f}, "
            f"audio_f1={row['val_audio_f1']:.4f}, select={row['val_selection_metric']:.4f}, "
            f"high_recall={row['high_risk_recall']:.4f}, "
            f"time={elapsed:.1f}s"
        )
        common = dict(
            model=model,
            epoch=epoch + 1,
            best_metric=best_f1,
            args=args,
            training_stage="online_selective",
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if scaler_enabled else None,
            video_encoder=video_encoder,
            audio_encoder=audio_encoder,
        )
        if current_selection_metric > best_f1:
            best_f1 = current_selection_metric
            common["best_metric"] = best_f1
            lightweight = dict(common)
            lightweight.update(optimizer=None, scheduler=None, scaler=None)
            atomic_torch_save(
                checkpoint_payload(**lightweight),
                os.path.join(args.save_dir, "best_fusion_model.pth"),
            )
        common["best_metric"] = best_f1
        atomic_torch_save(
            checkpoint_payload(**common),
            os.path.join(args.save_dir, "last_fusion_model.pth"),
        )
        if args.save_freq > 0 and (epoch + 1) % args.save_freq == 0:
            lightweight = dict(common)
            lightweight.update(optimizer=None, scheduler=None, scaler=None)
            atomic_torch_save(
                checkpoint_payload(**lightweight),
                os.path.join(args.save_dir, f"fusion_epoch_{epoch + 1}.pth"),
            )
    return os.path.join(args.save_dir, "best_fusion_model.pth")


def train(args):
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}, stage={args.stage}")
    train_split, val_split, train_records, val_records = prepare_records(args, device)
    if args.dry_run:
        args.epochs = 1
        args.online_epochs = 0

    cached_best = args.resume
    if args.stage in ("cached", "all"):
        cached_best = train_cached_stage(args, device, train_records, val_records)
    if args.stage in ("online", "all") and args.online_epochs > 0:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        train_online_stage(
            args,
            device,
            train_split,
            val_split,
            train_records,
            val_records,
            cached_best,
        )


def build_argparser():
    parser = argparse.ArgumentParser(
        description=f"Train {VERSION_LABEL} patient-level Qwen-LoRA audio-video semantic fusion."
    )
    parser.add_argument("--stage", choices=["cached", "online", "all"], default="all")
    parser.add_argument(
        "--data-root", default="data/frames/train"
    )
    parser.add_argument(
        "--train-split-file",
        default="splits/train.txt",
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
    parser.add_argument("--save-dir", default=str(PROJECT_ROOT / DEFAULT_SAVE_DIRECTORY))
    parser.add_argument("--feature-cache-dir", default="")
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

    parser.add_argument("--decoder-backend", choices=["qwen", "transformer"], default="qwen")
    parser.add_argument("--decoder-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--decoder-dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
    )
    parser.add_argument("--decoder-local-files-only", action="store_true")
    parser.add_argument("--audio-local-files-only", action="store_true")
    parser.add_argument("--bridge-dim", type=int, default=256)
    parser.add_argument("--semantic-dim", type=int, default=256)
    parser.add_argument("--num-video-queries", type=int, default=6)
    parser.add_argument("--num-audio-queries", type=int, default=6)
    parser.add_argument("--resampler-layers", type=int, default=2)
    parser.add_argument("--resampler-heads", type=int, default=4)
    parser.add_argument("--interaction-layers", type=int, default=1)
    parser.add_argument("--tiny-hidden-size", type=int, default=128)
    parser.add_argument("--tiny-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)

    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-last-layers", type=int, default=4)
    parser.add_argument(
        "--lora-targets",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    parser.add_argument("--lora-start-epoch", type=int, default=5)
    parser.add_argument("--audio-unfreeze-scope", choices=["none", "heads", "encoder_top"], default="heads")
    parser.add_argument("--video-unfreeze-scope", choices=["none", "heads", "last_stage"], default="none")

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--online-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--online-batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--online-fusion-lr", type=float, default=5e-5)
    parser.add_argument("--lora-lr", type=float, default=1e-5)
    parser.add_argument("--audio-lr", type=float, default=1e-5)
    parser.add_argument("--video-lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=5.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weight-power", type=float, default=0.0)
    parser.add_argument("--lambda-macro-f1", type=float, default=0.30)
    parser.add_argument("--lambda-video", type=float, default=0.20)
    parser.add_argument("--lambda-audio", type=float, default=0.25)
    parser.add_argument("--lambda-text-anchor", type=float, default=0.05)
    parser.add_argument("--lambda-branch-residual", type=float, default=0.01)
    parser.add_argument("--lambda-bag-consistency", type=float, default=0.10)
    parser.add_argument("--lambda-encoder-distill", type=float, default=0.20)
    parser.add_argument("--modality-dropout", type=float, default=0.15)
    parser.add_argument("--bag-views", type=int, choices=[1, 2], default=2)
    parser.add_argument("--train-video-tokens", type=int, default=4)
    parser.add_argument("--train-audio-tokens", type=int, default=6)
    parser.add_argument("--online-video-windows", type=int, default=2)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--val-split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-freq", type=int, default=10)
    parser.add_argument("--resume", default="")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-with-qwen", action="store_true")
    return parser


if __name__ == "__main__":
    train(build_argparser().parse_args())







