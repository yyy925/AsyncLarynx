"""Train the paired Qwen-LoRA fusion model."""

from pathlib import Path

from paired_av.data.cache_builder import (
    SelectivePathologyAudioEncoder,
    audio_processor_from_checkpoint,
    prepare_training_records,
)
from paired_av.engine import fusion_training


PROJECT_ROOT = Path(__file__).resolve().parents[3]

fusion_training.MODEL_VARIANT = "paired_av_qwen_lora"
fusion_training.VERSION_LABEL = "PairedAV"
fusion_training.OUTPUT_PREFIX = "paired_av"
fusion_training.DEFAULT_SAVE_DIRECTORY = "outputs/fusion"
fusion_training.AudioCheckpointEncoder = SelectivePathologyAudioEncoder
fusion_training.audio_processor_from_checkpoint = audio_processor_from_checkpoint
fusion_training.prepare_records = prepare_training_records


def build_argparser():
    parser = fusion_training.build_argparser()
    parser.description = "Train paired audio-visual fusion with Qwen and LoRA adapters."
    parser.set_defaults(
        data_root=str(PROJECT_ROOT / "data" / "frames" / "train"),
        train_split_file=str(PROJECT_ROOT / "splits" / "train.txt"),
        mask_root=str(PROJECT_ROOT / "data" / "masks"),
        audio_root=str(PROJECT_ROOT / "data" / "audio"),
        audio_cache_dir=str(PROJECT_ROOT / "outputs" / "audio_cache"),
        video_checkpoint=str(PROJECT_ROOT / "weights" / "padsnet.pth"),
        audio_checkpoint=str(PROJECT_ROOT / "weights" / "audio_encoder.pth"),
        save_dir=str(PROJECT_ROOT / "outputs" / "fusion"),
        feature_cache_dir=str(PROJECT_ROOT / "outputs" / "feature_cache"),
        audio_unfreeze_scope="heads",
    )
    return parser


def main() -> None:
    fusion_training.train(build_argparser().parse_args())


if __name__ == "__main__":
    main()





