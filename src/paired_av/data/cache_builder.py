"""Audio checkpoint adapters and patient-token cache construction."""

from __future__ import annotations

import gc
import os

import torch
import torch.nn as nn


from paired_av.data.audio_dataset import PhraseAudioProcessor
from paired_av.data.feature_extraction import (
    PADSNetTokenEncoder,
    PatientWindowBagDataset,
    extract_patient_records,
)
from paired_av.data.token_dataset import synthetic_token_records
from paired_av.data.splits import prepare_split_files
from paired_av.models.audio_encoder import (
    PathologyAwareAudioClassifier,
    load_pathology_audio_checkpoint,
)


AUDIO_SCOPE_PREFIXES = {
    "none": (),
    "heads": (
        "encoder.evidence_tokenizer.",
        "encoder.clinical_encoder.",
        "encoder.clinical_to_token.",
        "encoder.quality_gate.",
        "encoder.embedding_norm.",
        "encoder.token_norm.",
        "encoder.token_importance.",
        "classifier.",
        "logit_scale",
    ),
    "encoder_top": (
        "encoder.wavlm.layer_logits",
        "encoder.wavlm.frame_projection.",
        "encoder.ecapa.",
        "encoder.statistics_pool.",
        "encoder.deep_projection.",
        "encoder.evidence_tokenizer.",
        "encoder.clinical_encoder.",
        "encoder.clinical_to_token.",
        "encoder.quality_gate.",
        "encoder.embedding_norm.",
        "encoder.token_norm.",
        "encoder.token_importance.",
        "classifier.",
        "logit_scale",
    ),
}


def _matches_prefix(name, prefixes):
    return any(name == prefix.rstrip(".") or name.startswith(prefix) for prefix in prefixes)


def _module_by_name(root, name):
    module = root
    for part in name.split("."):
        module = getattr(module, part)
    return module


def _root_modules(model, prefixes):
    available = dict(model.named_modules())
    roots = []
    for prefix in prefixes:
        candidate = prefix.rstrip(".")
        if candidate in available:
            roots.append(candidate)
    return sorted(set(roots), key=lambda value: value.count("."))


class SelectivePathologyAudioEncoder(nn.Module):
    """Expose selected audio modules during online adaptation."""

    def __init__(
        self, checkpoint_path, scope="heads", device="cpu", local_files_only=None
    ):
        super().__init__()
        model, checkpoint = load_pathology_audio_checkpoint(
            checkpoint_path, device=device, local_files_only=local_files_only
        )
        self.audio_model: PathologyAwareAudioClassifier = model
        self.checkpoint = checkpoint
        self.scope = "none"
        self._prefixes = ()
        self._train_module_names = []
        self.configure(scope)

    @property
    def token_dim(self):
        return int(self.audio_model.config["token_dim"])

    def configure(self, scope):
        if scope not in AUDIO_SCOPE_PREFIXES:
            raise ValueError(f"Unsupported audio unfreeze scope: {scope}")
        prefixes = AUDIO_SCOPE_PREFIXES[scope]
        self.audio_model.configure_wavlm_unfreeze(0)
        for parameter in self.audio_model.parameters():
            parameter.requires_grad = False
        for name, parameter in self.audio_model.named_parameters():
            if _matches_prefix(name, prefixes):
                parameter.requires_grad = True
        self.scope = str(scope)
        self._prefixes = tuple(prefixes)
        self._train_module_names = _root_modules(self.audio_model, prefixes)
        return self.trainable_parameters()

    def trainable_parameters(self):
        return [
            parameter for parameter in self.audio_model.parameters() if parameter.requires_grad
        ]

    def compact_state_dict(self):
        return {
            name: tensor.detach().cpu()
            for name, tensor in self.audio_model.state_dict().items()
            if _matches_prefix(name, self._prefixes)
        }

    def load_compact_state_dict(self, state_dict):
        target = self.audio_model.state_dict()
        unexpected = [name for name in state_dict if name not in target]
        if unexpected:
            raise RuntimeError(f"Unexpected audio tensors: {unexpected[:10]}")
        self.audio_model.load_state_dict(state_dict, strict=False)

    def train(self, mode=True):
        self.training = bool(mode)
        self.audio_model.eval()
        if mode:
            for name in self._train_module_names:
                _module_by_name(self.audio_model, name).train(True)
        self.audio_model.encoder.wavlm.model.eval()
        return self

    def forward(self, **kwargs):
        enabled = bool(self.trainable_parameters()) and torch.is_grad_enabled()
        with torch.set_grad_enabled(enabled):
            return self.audio_model(**kwargs)


def audio_processor_from_checkpoint(args, checkpoint):
    saved = checkpoint.get("args", {})
    return PhraseAudioProcessor(
        sample_rate=int(saved.get("sample_rate", args.sample_rate)),
        n_mels=int(saved.get("n_mels", args.n_mels)),
        phrase_frames=int(saved.get("phrase_frames", args.phrase_frames)),
        chunk_seconds=float(saved.get("chunk_seconds", args.chunk_seconds)),
        num_chunks=int(saved.get("num_chunks", args.num_chunks)),
        cache_dir=args.audio_cache_dir,
        name_mask_start=float(saved.get("name_mask_start", 0.10)),
        name_mask_end=float(saved.get("name_mask_end", 0.42)),
        name_mask_probability=float(saved.get("name_mask_probability", 0.75)),
        mask_name_at_inference=bool(saved.get("mask_name_at_inference", True)),
    )


def _file_signature(path):
    path = os.path.abspath(path)
    stat = os.stat(path)
    return {"path": path, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _load_cache(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "records" in payload:
        return payload["records"], dict(payload.get("metadata", {}))
    if isinstance(payload, list):
        return payload, {}
    raise ValueError(f"Unsupported token cache format: {path}")


def _atomic_cache_save(records, metadata, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    torch.save({"records": records, "metadata": metadata}, temporary)
    os.replace(temporary, path)


def load_or_build_token_cache(args, split_file, output_cache, require_audio, device):
    if not os.path.isfile(args.audio_checkpoint):
        raise FileNotFoundError(f"Audio checkpoint not found: {args.audio_checkpoint}")
    if not os.path.isfile(args.video_checkpoint):
        raise FileNotFoundError(f"PADSNet checkpoint not found: {args.video_checkpoint}")

    signature = {
        "architecture": "paired_pathology_audio_visual",
        "split": _file_signature(split_file),
        "video_checkpoint": _file_signature(args.video_checkpoint),
        "audio_checkpoint": _file_signature(args.audio_checkpoint),
        "slide_step": int(args.slide_step),
        "skip_frames": int(args.skip_frames),
        "max_video_tokens": int(args.max_video_tokens),
        "max_audio_recordings": int(args.max_audio_recordings),
        "max_audio_tokens": int(args.max_audio_tokens),
        "require_audio": bool(require_audio),
    }
    if os.path.isfile(output_cache) and not args.rebuild_feature_cache:
        records, metadata = _load_cache(output_cache)
        if metadata.get("feature_signature") == signature:
            print(f"Loaded verified token cache: {output_cache} ({len(records)} patients)")
            return records
        print(f"Token-cache signature changed; rebuilding: {output_cache}")

    offline_audio = bool(
        getattr(args, "audio_local_files_only", False)
        or getattr(args, "decoder_local_files_only", False)
    )
    audio_encoder = SelectivePathologyAudioEncoder(
        args.audio_checkpoint,
        scope="none",
        device=device,
        local_files_only=offline_audio,
    )
    video_encoder = PADSNetTokenEncoder(
        args.video_checkpoint,
        scope="none",
        num_classes=args.num_classes,
    ).to(device)
    processor = audio_processor_from_checkpoint(args, audio_encoder.checkpoint)
    dataset = PatientWindowBagDataset(
        data_root=args.data_root,
        mask_root=args.mask_root,
        split_file=split_file,
        audio_root=args.audio_root,
        audio_cache_dir=args.audio_cache_dir,
        require_audio=require_audio,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        audio_target_frames=args.phrase_frames,
        slide_step=args.slide_step,
        skip_frames_3d_32=args.skip_frames,
        train=False,
        max_windows=0,
    )
    records = extract_patient_records(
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
    if require_audio and any(
        float(torch.as_tensor(record["has_audio"]).item()) <= 0.5 for record in records
    ):
        raise RuntimeError("A paired record is missing its audio modality.")

    metadata = {
        "feature_signature": signature,
        "audio_encoder": "PathologyAwareAudioClassifier",
    }
    _atomic_cache_save(records, metadata, output_cache)
    print(f"Saved token cache: {output_cache} ({len(records)} patients)")
    del audio_encoder, video_encoder
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def prepare_training_records(args, device):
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
    train_records = load_or_build_token_cache(
        args,
        train_split,
        os.path.join(cache_dir, "train_tokens.pt"),
        require_audio=True,
        device=device,
    )
    val_records = load_or_build_token_cache(
        args,
        val_split,
        os.path.join(cache_dir, "val_tokens.pt"),
        require_audio=True,
        device=device,
    )
    return train_split, val_split, train_records, val_records


def create_or_load_test_cache(args, split_file, cache_path, require_audio, device):
    return load_or_build_token_cache(
        args,
        split_file,
        cache_path,
        require_audio=require_audio,
        device=device,
    )






