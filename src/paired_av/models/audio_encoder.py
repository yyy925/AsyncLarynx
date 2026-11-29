"""Pathology-aware WavLM-ECAPA encoder."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_VARIANT = "pathology_aware_wavlm_ecapa"
LEGACY_MODEL_VARIANTS = {"pathology_wavlm_ecapa_audio_v15"}


def _load_cached_safetensors_model(model_name: str):
    """Load split Hugging Face cache snapshots without network access.

    On Windows, automatic safetensors conversion can leave config.json and
    model.safetensors in different snapshot directories. Transformers then
    fails to resolve the model offline even though both files are cached.
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    hub_root = os.environ.get("HF_HUB_CACHE")
    if not hub_root:
        hf_home = os.environ.get("HF_HOME")
        hub_root = str(Path(hf_home) / "hub") if hf_home else str(
            Path.home() / ".cache" / "huggingface" / "hub"
        )
    model_cache = Path(hub_root) / ("models--" + model_name.replace("/", "--"))
    candidates = sorted(
        (model_cache / "snapshots").glob("*/model.safetensors"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No cached model.safetensors found under {model_cache / 'snapshots'}"
        )
    config = AutoConfig.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_config(config)
    state = load_file(str(candidates[0]), device="cpu")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Cached safetensors checkpoint mismatch: "
            f"missing={incompatible.missing_keys[:8]}, "
            f"unexpected={incompatible.unexpected_keys[:8]}"
        )
    print(f"Loaded WavLM from cached safetensors: {candidates[0]}")
    return model


def _masked_moments(features: torch.Tensor, valid: torch.Tensor):
    weights = valid.to(features.dtype).unsqueeze(1)
    denominator = weights.sum(dim=2, keepdim=True).clamp_min(1.0)
    mean = (features * weights).sum(dim=2, keepdim=True) / denominator
    variance = ((features - mean).square() * weights).sum(dim=2, keepdim=True)
    variance = variance / denominator
    return mean, variance.clamp_min(1e-5).sqrt()


class WavLMFrameBackbone(nn.Module):
    """Return a learned mixture of WavLM frame-level hidden states."""

    def __init__(
        self,
        model_name: str,
        output_dim: int,
        max_unfreeze_layers: int = 2,
        inference_batch_size: int = 2,
        local_files_only: bool = False,
    ):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as error:
            raise ImportError("transformers is required for the WavLM encoder.") from error

        load_kwargs = {"local_files_only": bool(local_files_only)}
        try:
            self.model = AutoModel.from_pretrained(
                model_name, use_safetensors=True, **load_kwargs
            )
        except Exception as primary_error:
            try:
                self.model = _load_cached_safetensors_model(model_name)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Unable to load safetensors weights for {model_name!r}. "
                    f"Standard loader error: {primary_error}. "
                    f"Local cache fallback error: {fallback_error}."
                ) from fallback_error

        hidden_dim = int(self.model.config.hidden_size)
        layer_count = int(self.model.config.num_hidden_layers)
        self.model_name = str(model_name)
        self.max_unfreeze_layers = min(max(0, int(max_unfreeze_layers)), layer_count)
        self.active_unfreeze_layers = 0
        self.inference_batch_size = max(1, int(inference_batch_size))
        self.layer_logits = nn.Parameter(torch.zeros(layer_count + 1))
        self.frame_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )
        self.configure_unfreeze(self.max_unfreeze_layers)

    @property
    def layer_count(self):
        return int(self.model.config.num_hidden_layers)

    def _adapted_layer_indices(self):
        start = self.layer_count - self.max_unfreeze_layers
        return list(range(start, self.layer_count))

    def selected_backbone_parameters(self) -> List[nn.Parameter]:
        parameters: List[nn.Parameter] = []
        for index in self._adapted_layer_indices():
            parameters.extend(self.model.encoder.layers[index].parameters())
        if self.max_unfreeze_layers > 0 and hasattr(self.model.encoder, "layer_norm"):
            parameters.extend(self.model.encoder.layer_norm.parameters())
        return list(parameters)

    def configure_unfreeze(self, top_layers: int):
        top_layers = min(max(0, int(top_layers)), self.max_unfreeze_layers)
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        if top_layers > 0:
            start = self.layer_count - top_layers
            for index in range(start, self.layer_count):
                for parameter in self.model.encoder.layers[index].parameters():
                    parameter.requires_grad = True
            if hasattr(self.model.encoder, "layer_norm"):
                for parameter in self.model.encoder.layer_norm.parameters():
                    parameter.requires_grad = True
        self.active_unfreeze_layers = top_layers
        self.model.eval()

    def is_adapted_model_key(self, key: str) -> bool:
        if self.max_unfreeze_layers <= 0:
            return False
        if key.startswith("encoder.layer_norm."):
            return True
        return any(
            key.startswith(f"encoder.layers.{index}.")
            for index in self._adapted_layer_indices()
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Deterministic pretrained features are important for this small dataset.
        self.model.eval()
        return self

    def normalized_layer_weights(self):
        return torch.softmax(self.layer_logits, dim=0)

    def _encode(self, waveform: torch.Tensor, lengths: torch.Tensor):
        positions = torch.arange(waveform.size(1), device=waveform.device).unsqueeze(0)
        attention_mask = positions < lengths.unsqueeze(1)
        gradient_enabled = self.active_unfreeze_layers > 0 and torch.is_grad_enabled()
        with torch.set_grad_enabled(gradient_enabled):
            output = self.model(
                waveform,
                attention_mask=attention_mask.long(),
                output_hidden_states=True,
                return_dict=True,
            )
        hidden_states = output.hidden_states
        layer_weights = self.normalized_layer_weights().to(hidden_states[0].dtype)
        hidden = sum(weight * state for weight, state in zip(layer_weights, hidden_states))
        feature_valid = self.model._get_feature_vector_attention_mask(
            hidden.size(1), attention_mask
        ).bool()
        return self.frame_projection(hidden.float()), feature_valid

    def forward(
        self,
        waveform_chunks: torch.Tensor,
        chunk_lengths: torch.Tensor,
        chunk_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, chunks = waveform_chunks.shape[:2]
        flat_waveform = waveform_chunks.reshape(batch * chunks, -1).float()
        samples = flat_waveform.size(1)
        flat_lengths = chunk_lengths.reshape(-1).long()
        valid_indices = torch.nonzero(
            chunk_valid.reshape(-1).bool() & (flat_lengths > 0), as_tuple=False
        ).flatten()
        if valid_indices.numel() == 0:
            raise ValueError("The audio encoder received no valid waveform chunk.")

        encoded_parts = []
        mask_parts = []
        for offset in range(0, valid_indices.numel(), self.inference_batch_size):
            indices = valid_indices[offset : offset + self.inference_batch_size]
            encoded, valid = self._encode(flat_waveform[indices], flat_lengths[indices])
            encoded_parts.append(encoded)
            mask_parts.append(valid)
        encoded_valid = torch.cat(encoded_parts, dim=0)
        mask_valid = torch.cat(mask_parts, dim=0)
        frames = encoded_valid.new_zeros(
            batch * chunks, encoded_valid.size(1), encoded_valid.size(2)
        ).index_copy(0, valid_indices, encoded_valid)
        frame_valid = torch.zeros(
            batch * chunks,
            mask_valid.size(1),
            dtype=torch.bool,
            device=mask_valid.device,
        ).index_copy(0, valid_indices, mask_valid)
        return (
            frames.reshape(batch, chunks, frames.size(1), frames.size(2)),
            frame_valid.reshape(batch, chunks, frame_valid.size(1)),
        )


class SqueezeExcitation1d(nn.Module):
    def __init__(self, channels: int, bottleneck: int):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Conv1d(channels, bottleneck, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor, valid: torch.Tensor):
        mean, _ = _masked_moments(features, valid)
        return features * self.transform(mean)


class SERes2Block1d(nn.Module):
    def __init__(self, channels: int, scale: int, dilation: int, dropout: float):
        super().__init__()
        if channels % scale:
            raise ValueError("ECAPA channels must be divisible by the Res2 scale.")
        width = channels // scale
        self.scale = int(scale)
        self.pre = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        width,
                        width,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    nn.GroupNorm(max(1, min(8, width)), width),
                    nn.SiLU(),
                )
                for _ in range(scale - 1)
            ]
        )
        self.post = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.se = SqueezeExcitation1d(channels, max(16, channels // 8))
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, valid: torch.Tensor):
        residual = features
        splits = self.pre(features).chunk(self.scale, dim=1)
        outputs = [splits[0]]
        running = splits[1]
        for index, branch in enumerate(self.branches):
            if index > 0:
                running = running + splits[index + 1]
            running = branch(running)
            outputs.append(running)
        hidden = self.post(torch.cat(outputs, dim=1))
        hidden = self.se(hidden, valid)
        hidden = self.dropout(hidden)
        return F.silu(residual + hidden) * valid.unsqueeze(1).to(hidden.dtype)


class LightweightECAPA(nn.Module):
    def __init__(self, input_dim: int, channels: int, output_channels: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [SERes2Block1d(channels, scale=4, dilation=d, dropout=dropout) for d in (2, 3, 4)]
        )
        self.aggregate = nn.Sequential(
            nn.Conv1d(channels * 3, output_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, output_channels),
            nn.SiLU(),
        )

    def forward(self, frame_features: torch.Tensor, valid: torch.Tensor):
        mask = valid.unsqueeze(1).to(frame_features.dtype)
        hidden = self.stem(frame_features.transpose(1, 2)) * mask
        hierarchy = []
        for block in self.blocks:
            hidden = block(hidden, valid)
            hierarchy.append(hidden)
        return self.aggregate(torch.cat(hierarchy, dim=1)) * mask


class ChannelAttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels: int, attention_channels: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels * 3, attention_channels, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attention_channels, channels, kernel_size=1),
        )

    def forward(self, features: torch.Tensor, valid: torch.Tensor):
        mean, std = _masked_moments(features, valid)
        context = torch.cat(
            [features, mean.expand_as(features), std.expand_as(features)], dim=1
        )
        scores = self.attention(context).masked_fill(~valid.unsqueeze(1), -1e4)
        weights = torch.softmax(scores, dim=2)
        weighted_mean = (features * weights).sum(dim=2)
        weighted_variance = ((features - weighted_mean.unsqueeze(2)).square() * weights).sum(dim=2)
        weighted_std = weighted_variance.clamp_min(1e-5).sqrt()
        return torch.cat([weighted_mean, weighted_std], dim=1), weights


class TemporalStatisticsTokenizer(nn.Module):
    def __init__(self, channels: int, token_dim: int, num_tokens: int):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.projection = nn.Sequential(
            nn.Linear(channels * 2, token_dim),
            nn.GELU(),
            nn.LayerNorm(token_dim),
        )

    def forward(self, sequences: List[torch.Tensor]):
        tokens = []
        for sequence in sequences:
            mean = F.adaptive_avg_pool1d(sequence.unsqueeze(0), self.num_tokens)
            second = F.adaptive_avg_pool1d(sequence.square().unsqueeze(0), self.num_tokens)
            std = (second - mean.square()).clamp_min(1e-5).sqrt()
            statistics = torch.cat([mean, std], dim=1).transpose(1, 2)
            tokens.append(self.projection(statistics).squeeze(0))
        return torch.stack(tokens, dim=0)


class PathologyAwareAudioEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 192,
        token_dim: int = 192,
        num_evidence_tokens: int = 6,
        pretrained_audio_name: str = "microsoft/wavlm-base-plus",
        ecapa_channels: int = 256,
        ecapa_output_channels: int = 384,
        wavlm_unfreeze_layers: int = 2,
        wavlm_batch_size: int = 2,
        local_files_only: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.wavlm = WavLMFrameBackbone(
            pretrained_audio_name,
            output_dim=ecapa_channels,
            max_unfreeze_layers=wavlm_unfreeze_layers,
            inference_batch_size=wavlm_batch_size,
            local_files_only=local_files_only,
        )
        self.ecapa = LightweightECAPA(
            ecapa_channels, ecapa_channels, ecapa_output_channels, dropout * 0.5
        )
        self.statistics_pool = ChannelAttentiveStatisticsPooling(ecapa_output_channels)
        self.deep_projection = nn.Sequential(
            nn.LayerNorm(ecapa_output_channels * 2),
            nn.Linear(ecapa_output_channels * 2, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embedding_dim),
        )
        self.evidence_tokenizer = TemporalStatisticsTokenizer(
            ecapa_output_channels, token_dim, num_evidence_tokens
        )
        self.clinical_encoder = nn.Sequential(
            nn.LayerNorm(22),
            nn.Linear(22, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.clinical_to_token = nn.Linear(embedding_dim, token_dim)
        self.quality_gate = nn.Sequential(
            nn.Linear(embedding_dim * 2 + 1, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.embedding_norm = nn.LayerNorm(embedding_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.token_importance = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.Tanh(),
            nn.Linear(token_dim // 2, 1),
        )

    @property
    def token_dim(self):
        return int(self.token_norm.normalized_shape[0])

    @staticmethod
    def _combine_chunks(features: torch.Tensor, valid: torch.Tensor):
        sequences = []
        for patient_index in range(features.size(0)):
            pieces = []
            for chunk_index in range(features.size(1)):
                keep = valid[patient_index, chunk_index]
                if keep.any():
                    pieces.append(features[patient_index, chunk_index, :, keep])
            if not pieces:
                pieces = [features.new_zeros(features.size(2), 1)]
            sequences.append(torch.cat(pieces, dim=1))
        maximum = max(sequence.size(1) for sequence in sequences)
        padded = features.new_zeros(features.size(0), features.size(2), maximum)
        mask = torch.zeros(features.size(0), maximum, dtype=torch.bool, device=features.device)
        for index, sequence in enumerate(sequences):
            padded[index, :, : sequence.size(1)] = sequence
            mask[index, : sequence.size(1)] = True
        return sequences, padded, mask

    def configure_wavlm_unfreeze(self, top_layers: int):
        self.wavlm.configure_unfreeze(top_layers)

    def forward(
        self,
        waveform_chunks: torch.Tensor,
        chunk_lengths: torch.Tensor,
        chunk_valid: torch.Tensor,
        audio_quality: torch.Tensor | None = None,
        clinical_features: torch.Tensor | None = None,
    ):
        frame_features, frame_valid = self.wavlm(
            waveform_chunks, chunk_lengths, chunk_valid
        )
        batch, chunks, frames, channels = frame_features.shape
        ecapa = self.ecapa(
            frame_features.reshape(batch * chunks, frames, channels),
            frame_valid.reshape(batch * chunks, frames),
        ).reshape(batch, chunks, -1, frames)
        ecapa = ecapa * chunk_valid.unsqueeze(2).unsqueeze(3).to(ecapa.dtype)
        sequences, padded, valid = self._combine_chunks(ecapa, frame_valid)
        statistics, frame_attention = self.statistics_pool(padded, valid)
        deep_embedding = self.deep_projection(statistics)

        if clinical_features is None:
            clinical_features = deep_embedding.new_zeros(batch, 22)
        clinical_embedding = self.clinical_encoder(clinical_features.float())
        if audio_quality is None:
            quality = deep_embedding.new_ones(batch, 1)
        else:
            quality = audio_quality.float().reshape(batch, 1).clamp(0.0, 1.0)
        learned_gate = self.quality_gate(
            torch.cat([deep_embedding, clinical_embedding, quality], dim=1)
        )
        clinical_gate = learned_gate * quality
        embedding = self.embedding_norm(
            deep_embedding + clinical_gate * clinical_embedding
        )

        phrase_tokens = self.evidence_tokenizer(sequences)
        clinical_token = self.clinical_to_token(clinical_embedding).unsqueeze(1)
        phrase_tokens = self.token_norm(
            phrase_tokens + clinical_gate.unsqueeze(2) * clinical_token
        )
        token_weights = torch.softmax(self.token_importance(phrase_tokens), dim=1)
        return embedding, {
            "phrase_tokens": phrase_tokens,
            "phrase_attention": frame_attention.mean(dim=1),
            "phrase_query_weights": token_weights.squeeze(2),
            "wavlm_layer_weights": self.wavlm.normalized_layer_weights(),
            "clinical_gate": clinical_gate.squeeze(1),
        }


class PathologyAwareAudioClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        embedding_dim: int = 192,
        token_dim: int = 192,
        num_evidence_tokens: int = 6,
        pretrained_audio_name: str = "microsoft/wavlm-base-plus",
        ecapa_channels: int = 256,
        ecapa_output_channels: int = 384,
        wavlm_unfreeze_layers: int = 2,
        wavlm_batch_size: int = 2,
        local_files_only: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.config = {
            "num_classes": int(num_classes),
            "embedding_dim": int(embedding_dim),
            "token_dim": int(token_dim),
            "num_evidence_tokens": int(num_evidence_tokens),
            "pretrained_audio_name": str(pretrained_audio_name),
            "ecapa_channels": int(ecapa_channels),
            "ecapa_output_channels": int(ecapa_output_channels),
            "wavlm_unfreeze_layers": int(wavlm_unfreeze_layers),
            "wavlm_batch_size": int(wavlm_batch_size),
            "local_files_only": bool(local_files_only),
            "dropout": float(dropout),
        }
        self.encoder = PathologyAwareAudioEncoder(**{
            key: value for key, value in self.config.items() if key != "num_classes"
        })
        self.classifier = nn.Linear(embedding_dim, num_classes, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def configure_wavlm_unfreeze(self, top_layers: int):
        self.encoder.configure_wavlm_unfreeze(top_layers)

    def selected_wavlm_parameters(self):
        return self.encoder.wavlm.selected_backbone_parameters()

    def task_parameters(self):
        backbone_ids = {id(parameter) for parameter in self.selected_wavlm_parameters()}
        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in backbone_ids
        ]

    def forward(
        self,
        phrase_mel: torch.Tensor,
        waveform_chunks: torch.Tensor,
        chunk_lengths: torch.Tensor,
        chunk_valid: torch.Tensor,
        audio_quality: torch.Tensor | None = None,
        clinical_features: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        del phrase_mel
        embedding, details = self.encoder(
            waveform_chunks,
            chunk_lengths,
            chunk_valid,
            audio_quality,
            clinical_features,
        )
        normalized_embedding = F.normalize(embedding, dim=1)
        prototypes = F.normalize(self.classifier.weight, dim=1)
        logits = self.logit_scale.exp().clamp(5.0, 30.0) * (
            normalized_embedding @ prototypes.t()
        )
        probability = torch.softmax(logits, dim=1)
        sorted_probability = probability.sort(dim=1, descending=True).values
        output = {
            "logits": logits,
            "probability": probability,
            "embedding": normalized_embedding,
            "class_prototypes": prototypes,
            "entropy": -(probability * probability.clamp_min(1e-8).log()).sum(dim=1),
            "margin": sorted_probability[:, 0] - sorted_probability[:, 1],
        }
        output.update(details)
        if audio_quality is not None:
            output["audio_quality"] = audio_quality.reshape(-1)
        return output

    def compact_state_dict(self):
        compact = {}
        model_prefix = "encoder.wavlm.model."
        for name, tensor in self.state_dict().items():
            if not name.startswith(model_prefix):
                compact[name] = tensor.detach().cpu()
                continue
            model_key = name[len(model_prefix) :]
            if self.encoder.wavlm.is_adapted_model_key(model_key):
                compact[name] = tensor.detach().cpu()
        return compact

    def load_compact_state_dict(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        missing = [name for name in missing if not name.startswith("encoder.wavlm.model.")]
        if missing or unexpected:
            raise RuntimeError(
                "Audio checkpoint mismatch: "
                f"missing={missing[:12]}, unexpected={unexpected[:12]}"
            )


def load_pathology_audio_checkpoint(checkpoint_path, device="cpu", local_files_only=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_variant") not in {MODEL_VARIANT, *LEGACY_MODEL_VARIANTS}:
        raise ValueError(f"Not a pathology-aware audio checkpoint: {checkpoint_path}")
    config = dict(checkpoint["model_config"])
    if local_files_only is not None:
        config["local_files_only"] = bool(local_files_only)
    model = PathologyAwareAudioClassifier(**config)
    model.load_compact_state_dict(checkpoint["model_state_dict"])
    return model.to(device), checkpoint






