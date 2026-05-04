"""HuggingFace ↔ internal weight conversion + offline fallback.

Skill: primitive-hf-bridge. V1: stub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class HFBridgeError(RuntimeError):
    """Base error for HF bridge failures."""


class NetworkUnavailable(HFBridgeError):
    """Hub is unreachable; offline procedure required."""


class HFBridge:
    """Bidirectional bridge between HF transformers format and curryTrain format."""

    def __init__(self, *, curry_model_class: Any, hf_arch: str) -> None:
        self.curry_model_class = curry_model_class
        self.hf_arch = hf_arch

    def import_from_hf(self, source: str | Path) -> dict[str, Any]:
        """Load weights from an HF source (Hub path or local snapshot).

        Raises NetworkUnavailable when source is a Hub path and the network
        is unreachable. The skill documents the offline-recovery procedure.
        """
        raise NotImplementedError(
            "HFBridge.import_from_hf is a V1 stub. "
            "On NetworkUnavailable, surface the manual download "
            "instructions documented in skills/primitive-hf-bridge."
        )

    def export_to_hf(self, model: Any, output_dir: str | Path, tokenizer: Any | None = None) -> None:
        raise NotImplementedError(
            "HFBridge.export_to_hf is a V1 stub. "
            "Reference: huggingface safetensors save."
        )


def offline_download_instructions(model_id: str) -> str:
    """Return the human-readable instructions for manual download."""
    return (
        f"HF Hub unreachable. To proceed offline:\n"
        f"  1. From a machine with internet:\n"
        f"     huggingface-cli download {model_id} \\\n"
        f"       --local-dir ./{Path(model_id).name} \\\n"
        f"       --local-dir-use-symlinks False\n"
        f"  2. Copy ./{Path(model_id).name} to this machine.\n"
        f"  3. Re-run, passing the local path:\n"
        f"     bridge.import_from_hf('/abs/path/to/{Path(model_id).name}')\n"
        f"\n"
        f"Required files: config.json, model*.safetensors, tokenizer.json."
    )
