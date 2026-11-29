"""Evaluate one or more paired audio-visual checkpoints."""

from pathlib import Path

from paired_av.data.cache_builder import (
    SelectivePathologyAudioEncoder,
    audio_processor_from_checkpoint,
    create_or_load_test_cache,
)
from paired_av.engine import fusion_evaluation


PROJECT_ROOT = Path(__file__).resolve().parents[3]

fusion_evaluation.MODEL_VARIANT = "paired_av_qwen_lora"
fusion_evaluation.VERSION_LABEL = "PairedAV"
fusion_evaluation.OUTPUT_PREFIX = "paired_av"
fusion_evaluation.DEFAULT_CHECKPOINT_DIRECTORY = "outputs/fusion"
fusion_evaluation.DEFAULT_RESULTS_DIRECTORY = "outputs/evaluation"
fusion_evaluation.AudioCheckpointEncoder = SelectivePathologyAudioEncoder
fusion_evaluation.audio_processor_from_checkpoint = audio_processor_from_checkpoint
fusion_evaluation.create_or_load_token_cache = create_or_load_test_cache


def build_argparser():
    parser = fusion_evaluation.build_argparser()
    parser.description = "Evaluate paired audio-visual checkpoints at patient level."
    parser.set_defaults(
        data_root=str(PROJECT_ROOT / "data" / "frames" / "test"),
        split_file=str(PROJECT_ROOT / "splits" / "test.txt"),
        mask_root=str(PROJECT_ROOT / "data" / "masks"),
        audio_root=str(PROJECT_ROOT / "data" / "audio"),
        audio_cache_dir=str(PROJECT_ROOT / "outputs" / "audio_cache"),
        video_checkpoint=str(PROJECT_ROOT / "weights" / "padsnet.pth"),
        audio_checkpoint=str(PROJECT_ROOT / "weights" / "audio_encoder.pth"),
        checkpoint_dir=str(PROJECT_ROOT / "outputs" / "fusion"),
        save_dir=str(PROJECT_ROOT / "outputs" / "evaluation"),
        feature_cache=str(PROJECT_ROOT / "outputs" / "feature_cache" / "test_tokens.pt"),
    )
    return parser


def main() -> None:
    fusion_evaluation.test(build_argparser().parse_args())


if __name__ == "__main__":
    main()





