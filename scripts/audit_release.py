"""Fail when a release tree contains likely private or generated artifacts."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".pth", ".pt", ".ckpt", ".bin", ".safetensors", ".onnx"}
FORBIDDEN_DIRECTORIES = {
    "data",
    "weights",
    "outputs",
    "checkpoints",
    "results",
    "feature_cache",
    "audio_cache",
    "build",
    "dist",
    "__pycache__",
}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".ps1", ".sh"}
PRIVATE_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\(?:Users|YWF)\\", re.IGNORECASE),
    re.compile(r"/home/[^/]+/(?:data|patients|clinical)/", re.IGNORECASE),
)


def audit(root: Path = ROOT) -> list[str]:
    findings = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.is_dir():
            blocked_root = len(relative.parts) == 1 and path.name in FORBIDDEN_DIRECTORIES
            generated_metadata = path.name.endswith(".egg-info")
            if path.name == "__pycache__" or blocked_root or generated_metadata:
                findings.append(f"forbidden directory: {relative}")
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(f"model or cache artifact: {relative}")
        if "patient_predictions" in path.name.lower():
            findings.append(f"patient-level prediction file: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(f"non-UTF8 text file: {relative}")
            continue
        for pattern in PRIVATE_PATH_PATTERNS:
            if pattern.search(text):
                findings.append(f"private absolute path in: {relative}")
                break
    return sorted(set(findings))


def main() -> int:
    findings = audit()
    if findings:
        print("Release audit failed:")
        for finding in findings:
            print(f"  - {finding}")
        return 1
    print("Release audit passed: no blocked data, weights, predictions, or private paths found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

