import math

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_PROMPT = (
    "Task: diagnose one patient from asynchronously acquired laryngoscopy video evidence "
    "and outpatient speech acoustic evidence. Candidate diagnoses are high-risk lesion, "
    "low-risk lesion, and no lesion. Integrate both modalities and produce diagnostic evidence."
)

DEFAULT_CLASS_DESCRIPTIONS = (
    "High-risk laryngeal lesion with a high priority for further clinical assessment.",
    "Low-risk laryngeal lesion with a lower estimated malignant risk.",
    "No evident laryngeal lesion.",
)


class ResamplerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.source_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(
            dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(
            dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries, source, source_valid):
        normalized_queries = self.query_norm(queries)
        normalized_source = self.source_norm(source)
        update, _ = self.cross_attention(
            normalized_queries,
            normalized_source,
            normalized_source,
            key_padding_mask=~source_valid,
            need_weights=False,
        )
        queries = queries + update
        normalized_queries = self.self_norm(queries)
        update, _ = self.self_attention(
            normalized_queries,
            normalized_queries,
            normalized_queries,
            need_weights=False,
        )
        queries = queries + update
        return queries + self.ffn(self.ffn_norm(queries))


class QueryResampler(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim=256,
        num_queries=6,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )
        self.queries = nn.Parameter(torch.randn(num_queries, output_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [ResamplerBlock(output_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, source, source_valid):
        source = self.input_projection(source.float())
        source_valid = source_valid.bool()
        empty = ~source_valid.any(dim=1)
        if empty.any():
            source = source.clone()
            source_valid = source_valid.clone()
            source[empty, 0] = 0.0
            source_valid[empty, 0] = True
        queries = self.queries.unsqueeze(0).expand(source.size(0), -1, -1)
        for block in self.blocks:
            queries = block(queries, source, source_valid)
        return self.output_norm(queries)


class TinySemanticBackbone(nn.Module):
    """Small trainable decoder used for dry runs and a matched non-LLM baseline."""

    def __init__(self, hidden_size=128, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        key_padding_mask = None if attention_mask is None else ~attention_mask.bool()
        hidden = self.encoder(inputs_embeds, src_key_padding_mask=key_padding_mask)
        return self.output_norm(hidden)


class SemanticFusionDecoder(nn.Module):
    """Patient-level feature-token fusion with a frozen language semantic decoder."""

    def __init__(
        self,
        video_input_dim=521,
        audio_input_dim=192,
        num_classes=3,
        bridge_dim=256,
        semantic_dim=256,
        num_video_queries=6,
        num_audio_queries=6,
        resampler_layers=2,
        resampler_heads=4,
        interaction_layers=1,
        decoder_backend="qwen",
        decoder_name="Qwen/Qwen3-0.6B",
        decoder_dtype="auto",
        decoder_local_files_only=False,
        tiny_hidden_size=128,
        tiny_layers=2,
        dropout=0.15,
        prompt=DEFAULT_PROMPT,
        class_descriptions=DEFAULT_CLASS_DESCRIPTIONS,
    ):
        super().__init__()
        if num_classes != 3:
            raise ValueError("This model expects exactly three classes.")
        if decoder_backend not in ("qwen", "transformer"):
            raise ValueError("decoder_backend must be 'qwen' or 'transformer'.")

        self.num_classes = int(num_classes)
        self.decoder_backend = decoder_backend
        self.decoder_name = decoder_name
        self.prompt = str(prompt)
        self.class_descriptions = tuple(class_descriptions)
        self.video_resampler = QueryResampler(
            video_input_dim,
            bridge_dim,
            num_video_queries,
            resampler_layers,
            resampler_heads,
            dropout,
        )
        self.audio_resampler = QueryResampler(
            audio_input_dim,
            bridge_dim,
            num_audio_queries,
            resampler_layers,
            resampler_heads,
            dropout,
        )
        if interaction_layers > 0:
            interaction_layer = nn.TransformerEncoderLayer(
                d_model=bridge_dim,
                nhead=resampler_heads,
                dim_feedforward=bridge_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.patient_interaction = nn.TransformerEncoder(
                interaction_layer, num_layers=interaction_layers
            )
        else:
            self.patient_interaction = nn.Identity()
        self.video_bridge_type = nn.Parameter(torch.randn(bridge_dim) * 0.02)
        self.audio_bridge_type = nn.Parameter(torch.randn(bridge_dim) * 0.02)

        self.tokenizer = None
        self.decoder = None
        if decoder_backend == "qwen":
            self.decoder, self.tokenizer, decoder_hidden = self._build_qwen_decoder(
                decoder_name, decoder_dtype, decoder_local_files_only
            )
            prompt_tokens = self.tokenizer(
                self.prompt, add_special_tokens=False, return_tensors="pt"
            )
            class_tokens = self.tokenizer(
                list(self.class_descriptions),
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            )
            self.register_buffer("prompt_ids", prompt_tokens["input_ids"], persistent=False)
            self.register_buffer(
                "prompt_mask", prompt_tokens["attention_mask"].bool(), persistent=False
            )
            self.register_buffer("class_text_ids", class_tokens["input_ids"], persistent=False)
            self.register_buffer(
                "class_text_mask", class_tokens["attention_mask"].bool(), persistent=False
            )
            self.register_buffer(
                "cached_class_text_hidden", torch.empty(0, decoder_hidden), persistent=False
            )
            self.tiny_prompt = None
            self.tiny_class_anchors = None
        else:
            decoder_hidden = int(tiny_hidden_size)
            self.decoder = TinySemanticBackbone(
                hidden_size=decoder_hidden,
                num_layers=tiny_layers,
                num_heads=resampler_heads,
                dropout=dropout,
            )
            self.tiny_prompt = nn.Parameter(torch.randn(8, decoder_hidden) * 0.02)
            self.tiny_class_anchors = nn.Parameter(
                torch.randn(num_classes, decoder_hidden) * 0.02
            )

        self.decoder_hidden_size = int(decoder_hidden)
        self.video_to_decoder = nn.Sequential(
            nn.LayerNorm(bridge_dim), nn.Linear(bridge_dim, decoder_hidden)
        )
        self.audio_to_decoder = nn.Sequential(
            nn.LayerNorm(bridge_dim), nn.Linear(bridge_dim, decoder_hidden)
        )
        self.video_type = nn.Parameter(torch.randn(decoder_hidden) * 0.02)
        self.audio_type = nn.Parameter(torch.randn(decoder_hidden) * 0.02)
        self.missing_video = nn.Parameter(torch.randn(decoder_hidden) * 0.02)
        self.missing_audio = nn.Parameter(torch.randn(decoder_hidden) * 0.02)
        self.diagnosis_query = nn.Parameter(torch.randn(decoder_hidden) * 0.02)

        self.semantic_projection = nn.Sequential(
            nn.LayerNorm(decoder_hidden),
            nn.Linear(decoder_hidden, semantic_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(semantic_dim, semantic_dim),
            nn.LayerNorm(semantic_dim),
        )
        self.video_semantic_projection = nn.Sequential(
            nn.LayerNorm(bridge_dim), nn.Linear(bridge_dim, semantic_dim), nn.LayerNorm(semantic_dim)
        )
        self.audio_semantic_projection = nn.Sequential(
            nn.LayerNorm(bridge_dim), nn.Linear(bridge_dim, semantic_dim), nn.LayerNorm(semantic_dim)
        )
        self.joint_classifier = nn.Linear(semantic_dim, num_classes)
        self.video_residual_head = nn.Linear(semantic_dim, num_classes)
        self.audio_residual_head = nn.Linear(semantic_dim, num_classes)
        self.video_residual_logit = nn.Parameter(torch.tensor(-2.0))
        self.audio_residual_logit = nn.Parameter(torch.tensor(-2.0))
        self.anchor_logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        self.anchor_mix_logit = nn.Parameter(torch.tensor(-2.0))

        self.config = {
            "video_input_dim": int(video_input_dim),
            "audio_input_dim": int(audio_input_dim),
            "num_classes": int(num_classes),
            "bridge_dim": int(bridge_dim),
            "semantic_dim": int(semantic_dim),
            "num_video_queries": int(num_video_queries),
            "num_audio_queries": int(num_audio_queries),
            "resampler_layers": int(resampler_layers),
            "resampler_heads": int(resampler_heads),
            "interaction_layers": int(interaction_layers),
            "decoder_backend": decoder_backend,
            "decoder_name": decoder_name,
            "decoder_dtype": decoder_dtype,
            "decoder_local_files_only": bool(decoder_local_files_only),
            "tiny_hidden_size": int(tiny_hidden_size),
            "tiny_layers": int(tiny_layers),
            "dropout": float(dropout),
            "prompt": self.prompt,
            "class_descriptions": list(self.class_descriptions),
        }

    @staticmethod
    def _resolve_decoder_dtype(name):
        if name == "float32":
            return torch.float32
        if name == "float16":
            return torch.float16
        if name == "bfloat16":
            return torch.bfloat16
        if name != "auto":
            raise ValueError(f"Unsupported decoder dtype: {name}")
        if not torch.cuda.is_available():
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    @classmethod
    def _build_qwen_decoder(cls, model_name, dtype_name, local_files_only):
        from transformers import AutoModel, AutoTokenizer

        dtype = cls._resolve_decoder_dtype(dtype_name)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only, use_fast=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        decoder = AutoModel.from_pretrained(
            model_name,
            dtype=dtype,
            use_safetensors=True,
            local_files_only=local_files_only,
        )
        decoder.config.use_cache = False
        for parameter in decoder.parameters():
            parameter.requires_grad = False
        decoder.eval()
        hidden_size = int(getattr(decoder.config, "hidden_size"))
        return decoder, tokenizer, hidden_size

    def train(self, mode=True):
        super().train(mode)
        if self.decoder_backend == "qwen":
            self.decoder.eval()
        return self

    def trainable_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def adapter_state_dict(self):
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }

    def load_adapter_state_dict(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if self.decoder_backend == "qwen":
            missing = [name for name in missing if not name.startswith("decoder.")]
        if missing or unexpected:
            raise RuntimeError(
                f"Adapter checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

    def _class_text_hidden(self, device):
        if self.decoder_backend == "transformer":
            return self.tiny_class_anchors
        if self.cached_class_text_hidden.numel() == 0:
            with torch.no_grad():
                output = self.decoder(
                    input_ids=self.class_text_ids.to(device),
                    attention_mask=self.class_text_mask.to(device),
                    use_cache=False,
                    return_dict=True,
                )
                indices = self.class_text_mask.sum(dim=1).to(device) - 1
                hidden = output.last_hidden_state[
                    torch.arange(self.num_classes, device=device), indices
                ]
                self.cached_class_text_hidden = hidden.detach()
        return self.cached_class_text_hidden

    def _prompt_embeddings(self, batch_size, device):
        if self.decoder_backend == "transformer":
            return self.tiny_prompt.unsqueeze(0).expand(batch_size, -1, -1)
        ids = self.prompt_ids.to(device).expand(batch_size, -1)
        return self.decoder.get_input_embeddings()(ids)

    def _decode(self, video_tokens, audio_tokens):
        batch_size = video_tokens.size(0)
        device = video_tokens.device
        prompt = self._prompt_embeddings(batch_size, device)
        diagnosis = self.diagnosis_query.view(1, 1, -1).expand(batch_size, -1, -1)
        sequence = torch.cat([prompt, video_tokens, audio_tokens, diagnosis], dim=1)
        attention_mask = torch.ones(sequence.shape[:2], dtype=torch.bool, device=device)
        if self.decoder_backend == "qwen":
            decoder_dtype = next(self.decoder.parameters()).dtype
            output = self.decoder(
                inputs_embeds=sequence.to(decoder_dtype),
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
        else:
            output = self.decoder(sequence, attention_mask=attention_mask)
        return output[:, -1].float()

    @staticmethod
    def _route_tokens(tokens, available, missing_token):
        available = available.float().view(-1, 1, 1)
        missing = missing_token.view(1, 1, -1).expand_as(tokens)
        return available * tokens + (1.0 - available) * missing

    def forward(
        self,
        video_tokens,
        video_valid,
        audio_tokens,
        audio_valid,
        video_base_logits,
        audio_base_logits,
        has_video,
        has_audio,
        audio_quality=None,
        route_has_video=None,
        route_has_audio=None,
    ):
        has_video = has_video.float().view(-1)
        has_audio = has_audio.float().view(-1)
        route_video = has_video if route_has_video is None else has_video * route_has_video.float().view(-1)
        route_audio = has_audio if route_has_audio is None else has_audio * route_has_audio.float().view(-1)

        video_bridge = self.video_resampler(video_tokens, video_valid)
        audio_bridge = self.audio_resampler(audio_tokens, audio_valid)
        joint_source = torch.cat(
            [
                video_bridge + self.video_bridge_type,
                audio_bridge + self.audio_bridge_type,
            ],
            dim=1,
        )
        interacted = self.patient_interaction(joint_source)
        video_interacted = interacted[:, : video_bridge.size(1)]
        audio_interacted = interacted[:, video_bridge.size(1) :]
        paired_bridge = (route_video * route_audio).view(-1, 1, 1)
        video_joint_bridge = video_bridge + paired_bridge * (video_interacted - video_bridge)
        audio_joint_bridge = audio_bridge + paired_bridge * (audio_interacted - audio_bridge)
        video_decoder_tokens = self.video_to_decoder(video_joint_bridge) + self.video_type
        audio_decoder_tokens = self.audio_to_decoder(audio_joint_bridge) + self.audio_type
        video_decoder_tokens = self._route_tokens(
            video_decoder_tokens, route_video, self.missing_video
        )
        audio_decoder_tokens = self._route_tokens(
            audio_decoder_tokens, route_audio, self.missing_audio
        )

        diagnosis_hidden = self._decode(video_decoder_tokens, audio_decoder_tokens)
        joint_semantic = F.normalize(self.semantic_projection(diagnosis_hidden), dim=1)
        class_text_hidden = self._class_text_hidden(joint_semantic.device).float()
        class_anchors = F.normalize(self.semantic_projection(class_text_hidden), dim=1)
        anchor_scale = self.anchor_logit_scale.exp().clamp(1.0, 30.0)
        anchor_logits = anchor_scale * (joint_semantic @ class_anchors.t())
        anchor_mix = 0.5 * torch.sigmoid(self.anchor_mix_logit)
        joint_logits = self.joint_classifier(joint_semantic) + anchor_mix * anchor_logits

        video_semantic = F.normalize(
            self.video_semantic_projection(video_bridge.mean(dim=1)), dim=1
        )
        audio_semantic = F.normalize(
            self.audio_semantic_projection(audio_bridge.mean(dim=1)), dim=1
        )
        video_correction = torch.tanh(self.video_residual_head(video_semantic))
        audio_correction = torch.tanh(self.audio_residual_head(audio_semantic))
        video_scale = torch.sigmoid(self.video_residual_logit)
        audio_scale = torch.sigmoid(self.audio_residual_logit)
        video_logits = video_base_logits.float() + video_scale * video_correction
        audio_logits = audio_base_logits.float() + audio_scale * audio_correction
        video_anchor_logits = anchor_scale * (video_semantic @ class_anchors.t())
        audio_anchor_logits = anchor_scale * (audio_semantic @ class_anchors.t())

        both = (route_video * route_audio).view(-1, 1)
        video_only = (route_video * (1.0 - route_audio)).view(-1, 1)
        audio_only = ((1.0 - route_video) * route_audio).view(-1, 1)
        neither = ((1.0 - route_video) * (1.0 - route_audio)).view(-1, 1)
        logits = (
            both * joint_logits
            + video_only * video_logits
            + audio_only * audio_logits
            + neither * torch.zeros_like(joint_logits)
        )
        return {
            "logits": logits,
            "joint_logits": joint_logits,
            "video_logits": video_logits,
            "audio_logits": audio_logits,
            "anchor_logits": anchor_logits,
            "video_anchor_logits": video_anchor_logits,
            "audio_anchor_logits": audio_anchor_logits,
            "joint_semantic": joint_semantic,
            "video_semantic": video_semantic,
            "audio_semantic": audio_semantic,
            "class_anchors": class_anchors,
            "video_resampled_tokens": video_bridge,
            "audio_resampled_tokens": audio_bridge,
            "anchor_mix": anchor_mix,
            "video_residual_scale": video_scale,
            "audio_residual_scale": audio_scale,
            "route_has_video": route_video,
            "route_has_audio": route_audio,
        }






