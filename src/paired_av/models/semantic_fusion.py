import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from paired_av.models.semantic_decoder import SemanticFusionDecoder


class LoRALinear(nn.Module):
    """Frozen linear layer with a trainable low-rank residual."""

    def __init__(self, base_layer, rank=8, alpha=16.0, dropout=0.05):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear can only wrap torch.nn.Linear.")
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def set_trainable(self, enabled):
        self.lora_A.requires_grad = bool(enabled)
        self.lora_B.requires_grad = bool(enabled)

    def forward(self, inputs):
        base = self.base_layer(inputs)
        # LoRA weights stay in fp32 for stable small-data optimization.
        residual = F.linear(self.dropout(inputs).float(), self.lora_A)
        residual = F.linear(residual, self.lora_B) * self.scaling
        return base + residual.to(dtype=base.dtype)


def _parent_and_leaf(root, module_name):
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_qwen_lora(decoder, rank, alpha, dropout, last_layers, targets):
    """Insert LoRA into selected attention projections of the last Qwen blocks."""

    layer_count = int(getattr(decoder.config, "num_hidden_layers", 0))
    first_layer = max(0, layer_count - int(last_layers))
    target_names = set(targets)
    selected = []
    for name, module in list(decoder.named_modules()):
        if not isinstance(module, nn.Linear) or name.rsplit(".", 1)[-1] not in target_names:
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        if match is None or int(match.group(1)) < first_layer:
            continue
        parent, leaf = _parent_and_leaf(decoder, name)
        setattr(parent, leaf, LoRALinear(module, rank, alpha, dropout))
        selected.append(name)
    if not selected:
        raise RuntimeError(
            "No Qwen attention projections matched LoRA targets. "
            f"targets={sorted(target_names)}, last_layers={last_layers}"
        )
    return selected


class PairedAudioVisualFusion(SemanticFusionDecoder):
    """Patient-level semantic fusion with trainable Qwen LoRA adapters."""

    def __init__(
        self,
        *args,
        lora_rank=8,
        lora_alpha=16.0,
        lora_dropout=0.05,
        lora_last_layers=4,
        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_last_layers = int(lora_last_layers)
        self.lora_targets = tuple(lora_targets)
        self.lora_module_names = []
        self._lora_trainable = False
        if self.decoder_backend == "qwen":
            self.lora_module_names = inject_qwen_lora(
                self.decoder,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                dropout=self.lora_dropout,
                last_layers=self.lora_last_layers,
                targets=self.lora_targets,
            )
            self.set_lora_trainable(False)
        self.config.update(
            {
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "lora_last_layers": self.lora_last_layers,
                "lora_targets": list(self.lora_targets),
            }
        )

    def lora_parameters(self):
        if self.decoder_backend != "qwen":
            return []
        parameters = []
        for module in self.decoder.modules():
            if isinstance(module, LoRALinear):
                parameters.extend([module.lora_A, module.lora_B])
        return parameters

    def fusion_parameters(self):
        return [
            parameter
            for name, parameter in self.named_parameters()
            if not name.startswith("decoder.") and parameter.requires_grad
        ]

    def set_lora_trainable(self, enabled):
        enabled = bool(enabled) and self.decoder_backend == "qwen"
        self._lora_trainable = enabled
        for module in self.decoder.modules():
            if isinstance(module, LoRALinear):
                module.set_trainable(enabled)

    def train(self, mode=True):
        # Keep the pretrained Qwen backbone deterministic while allowing LoRA dropout.
        nn.Module.train(self, mode)
        if self.decoder_backend == "qwen":
            self.decoder.eval()
            for module in self.decoder.modules():
                if isinstance(module, LoRALinear):
                    module.train(mode)
        return self

    def _class_text_hidden(self, device):
        if self.decoder_backend != "qwen":
            return super()._class_text_hidden(device)
        # LoRA changes Qwen's semantic geometry, so stale cached anchors are invalid.
        output = self.decoder(
            input_ids=self.class_text_ids.to(device),
            attention_mask=self.class_text_mask.to(device),
            use_cache=False,
            return_dict=True,
        )
        indices = self.class_text_mask.sum(dim=1).to(device) - 1
        return output.last_hidden_state[
            torch.arange(self.num_classes, device=device), indices
        ]

    @staticmethod
    def _is_lora_parameter(name):
        return name.endswith(".lora_A") or name.endswith(".lora_B")

    def compact_state_dict(self):
        """Save task modules and LoRA deltas without duplicating frozen Qwen weights."""

        state = self.state_dict()
        return {
            name: tensor.detach().cpu()
            for name, tensor in state.items()
            if not name.startswith("decoder.") or self._is_lora_parameter(name)
        }

    def load_compact_state_dict(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        missing = [
            name
            for name in missing
            if not (name.startswith("decoder.") and not self._is_lora_parameter(name))
        ]
        if missing or unexpected:
            raise RuntimeError(
                "Compact fusion checkpoint mismatch: "
                f"missing={missing[:12]}, unexpected={unexpected[:12]}"
            )

    def lora_parameter_count(self):
        return sum(parameter.numel() for parameter in self.lora_parameters())







