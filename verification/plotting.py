"""Графики контрольных прогнозов для отчёта верификации."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_comparison(
    path: Path,
    points: torch.Tensor,
    reference: torch.Tensor,
    prediction: torch.Tensor,
    history: dict[str, list[float]],
    axes: tuple[str, ...],
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(axes) == 1:
        figure, (comparison, losses) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        comparison.plot(points[:, 0], reference[:, 0], label="Reference")
        comparison.plot(points[:, 0], prediction[:, 0], "--", label="Prediction")
        comparison.set(xlabel=axes[0], ylabel="Value")
        comparison.legend()
    else:
        figure, (exact_axes, model_axes, losses) = plt.subplots(
            1, 3, figsize=(12, 3.5), layout="constrained"
        )
        low = min(reference.min().item(), prediction.min().item())
        high = max(reference.max().item(), prediction.max().item())
        for panel, values, label in (
            (exact_axes, reference, "Reference"),
            (model_axes, prediction, "Prediction"),
        ):
            image = panel.pcolormesh(
                points[..., 1].numpy(),
                points[..., 0].numpy(),
                values[..., 0].numpy(),
                vmin=low,
                vmax=high,
                shading="nearest",
            )
            panel.set(xlabel=axes[1], ylabel=axes[0], title=label)
        figure.colorbar(image, ax=[exact_axes, model_axes], label="Value")

    offset = 0
    for stage, values in history.items():
        losses.semilogy(range(offset + 1, offset + len(values) + 1), values, label=stage)
        offset += len(values)
    losses.set(xlabel="Loss evaluations", ylabel="Loss")
    losses.legend()
    figure.suptitle(title)
    figure.savefig(path, dpi=120)
    plt.close(figure)
