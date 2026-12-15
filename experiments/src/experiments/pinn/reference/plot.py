"""Графики эталонных полей и исследования сходимости."""

import matplotlib.pyplot as plt
import numpy as np


def plot_reference(data, path):
    names = data.metadata["problem"]["components"]
    figure, panels = plt.subplots(
        len(names),
        3,
        figsize=(12, 3.5 * len(names)),
        squeeze=False,
        layout="constrained",
    )
    selections = np.unique(np.linspace(0, len(data.t) - 1, min(7, len(data.t)), dtype=int))
    for i, (initial, field, slices) in enumerate(panels):
        values = data.q[..., i]
        for panel, index in [(initial, 0), *((slices, j) for j in selections)]:
            if data.x_edges is None:
                panel.plot(data.x, values[index], label=f"t={data.t[index]:.3g}")
            else:
                panel.stairs(values[index], data.x_edges, label=f"t={data.t[index]:.3g}")
        initial.set(title="Начальное условие", xlabel="x", ylabel=names[i])
        image = field.pcolormesh(data.x, data.t, values, shading="nearest")
        figure.colorbar(image, ax=field, label=names[i])
        field.set(title="Эталонное решение", xlabel="x", ylabel="t")
        slices.set(title="Временные сечения", xlabel="x", ylabel=names[i])
        slices.legend(fontsize=7)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_study(coarse, fine, path):
    figure, panels = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    data = fine.convergence
    for i, name in enumerate(("h", "q")):
        comparison, profile, integrals = panels[i]
        for metric, label in (
            ("restricted", "Осреднение"),
            ("piecewise_constant", "Общая мелкая сетка"),
        ):
            comparison.loglog(
                [row["coarse"] for row in data["spatial"]],
                [row[metric]["global"][i]["relative_l2"] for row in data["spatial"]],
                "o-",
                label=label,
            )
        comparison.set(xlabel="Ячеек на грубой сетке", ylabel=f"Отн. L2 ({name})")
        comparison.legend(fontsize=7)
        for run in (coarse, fine):
            profile.stairs(run.q[-1, :, i], run.x_edges, label=f"{len(run.x)} ячеек")
        profile.set(xlabel="x", ylabel=name, title=f"t={fine.t[-1]:g}")
        profile.legend()
        history = np.asarray(data["conservation"][-1]["mass_momentum_energy"])
        series = (i,) if i == 0 else (1, 2)
        for j in series:
            integrals.plot(
                fine.t, history[:, j] - history[0, j], label=("Масса", "Импульс", "Энергия")[j]
            )
        integrals.set(xlabel="t", ylabel="Изменение интеграла")
        integrals.legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)
