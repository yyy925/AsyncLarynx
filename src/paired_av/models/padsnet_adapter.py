"""Import the external PADSNet implementation used by the video branch."""

from __future__ import annotations

import os
import sys
from pathlib import Path


PADSNET_REPOSITORY = "https://github.com/yyy925/PADSNet.git"
PADSNET_COMMIT = "37d55d17cdc66577d7a5112d0d64a95da5f7ef29"


def _add_configured_checkout() -> None:
    candidates = []
    configured = os.environ.get("PADSNET_ROOT")
    if configured:
        candidates.append(Path(configured).expanduser())
    repository_root = Path(__file__).resolve().parents[3]
    candidates.append(repository_root / "third_party" / "PADSNet")

    for candidate in candidates:
        if (candidate / "padsnet" / "__init__.py").is_file():
            sys.path.insert(0, str(candidate.resolve()))
            return


try:
    from padsnet import LaryngealRecognitionModel
    from padsnet.data.video_dataset import FramesDataset
    from padsnet.data.vocal_fold_features import mask_preprocessing
except ImportError:
    _add_configured_checkout()
    try:
        from padsnet import LaryngealRecognitionModel
        from padsnet.data.video_dataset import FramesDataset
        from padsnet.data.vocal_fold_features import mask_preprocessing
    except ImportError as error:
        raise ImportError(
            "PADSNet is required. Clone the pinned repository into "
            "third_party/PADSNet or set PADSNET_ROOT to its checkout directory."
        ) from error


__all__ = ["FramesDataset", "LaryngealRecognitionModel", "mask_preprocessing"]






