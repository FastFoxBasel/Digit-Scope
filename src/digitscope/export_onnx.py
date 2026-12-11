"""Export DigitScope models to self-contained ONNX files for browser inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from digitscope.models import BaselineCNN, GlassBoxWrapper, load_baseline_model

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_CANDIDATES = (
    REPO_ROOT / "artifacts" / "baseline.pt",
    REPO_ROOT / "baseline.pt",
)
DEFAULT_ONNX_PATH = REPO_ROOT / "web" / "models" / "baseline.onnx"
DEFAULT_GLASSBOX_ONNX_PATH = REPO_ROOT / "web" / "models" / "hardened_glassbox.onnx"


def resolve_baseline_checkpoint(checkpoint_path: str | Path | None = None) -> Path:
    """Return an existing baseline checkpoint path."""
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_CHECKPOINT_CANDIDATES)
    raise FileNotFoundError(f"No baseline checkpoint found. Searched: {searched}")


def _run_torch_onnx_export(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output: Path,
    *,
    opset_version: int,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    try:
        # Legacy TorchScript exporter guarantees a single self-contained ONNX file
        # with inline weights (no external .data sidecar for onnxruntime-web).
        torch.onnx.export(model, dummy_input, str(output), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(output), **export_kwargs)
    return output


def export_baseline_onnx(
    model: BaselineCNN,
    output_path: str | Path = DEFAULT_ONNX_PATH,
    opset_version: int = 17,
) -> Path:
    """Export a BaselineCNN in eval mode to a single-file ONNX graph."""
    model = model.to("cpu").eval()
    dummy_input = torch.randn(1, 1, 28, 28, dtype=torch.float32)
    return _run_torch_onnx_export(
        model,
        dummy_input,
        Path(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )


def export_glassbox_onnx(
    wrapper: GlassBoxWrapper,
    output_path: str | Path = DEFAULT_GLASSBOX_ONNX_PATH,
    opset_version: int = 17,
) -> Path:
    """Export multi-output GlassBoxWrapper to a single self-contained ONNX graph."""
    wrapper = wrapper.to("cpu").eval()
    dummy_input = torch.randn(1, 1, 28, 28, dtype=torch.float32)
    output_names = [
        "calibrated_probs",
        "ood_score",
        "umap_xy",
        "conv1_top8",
        "conv2_top8",
        "conv3_top8",
        "conv1_energy",
        "conv2_energy",
        "conv3_energy",
        "embedding",
        "conv1_maps",
        "conv2_maps",
        "conv3_maps",
        "fc1_spatial",
    ]
    dynamic_axes = {"input": {0: "batch_size"}}
    for name in output_names:
        dynamic_axes[name] = {0: "batch_size"}

    return _run_torch_onnx_export(
        wrapper,
        dummy_input,
        Path(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BaselineCNN checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to baseline.pt (defaults to artifacts/baseline.pt or ./baseline.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ONNX_PATH,
        help="Destination ONNX file path.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    args = parser.parse_args()

    ckpt_path = resolve_baseline_checkpoint(args.checkpoint)
    model = load_baseline_model(ckpt_path, device="cpu")
    onnx_path = export_baseline_onnx(model, output_path=args.output, opset_version=args.opset)
    size_kb = onnx_path.stat().st_size / 1024
    print(f"Exported {ckpt_path} -> {onnx_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
