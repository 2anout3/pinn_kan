"""Измерения для узлов оптимизации и накопление результатов одной модели."""

import os
import platform
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import torch
from torch import nn, optim

from pinn_networks.kan.model import KANModel


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type != "cpu":
        backend = torch.get_device_module(device)
        if hasattr(backend, "synchronize"):
            backend.synchronize(device)


class MeasuredHistory(list[float]):
    """Стандартная история потерь с измерениями одного вызова тренера."""

    def __init__(self, optimizer: optim.Optimizer):
        super().__init__()
        parameter = optimizer.param_groups[0]["params"][0]
        self._device = parameter.device
        self._start = 0.0
        self.training_time = 0.0
        self.elapsed = 0.0
        self.grid_update_time = 0.0
        self.grid_update_count = 0
        self.grid_update_applied_count = 0
        self.steps = 0
        self.iterations = 0
        self.closure_calls = 0
        self.stop_reason = "optimizer"
        self._times: list[float] = []
        self._components: dict[tuple[str, torch.device], list[tuple[int, torch.Tensor]]] = (
            defaultdict(list)
        )

    @contextmanager
    def measure(self, model: nn.Module) -> Iterator[None]:
        observer = (
            model.observeGridUpdates(self._measureGridUpdate)
            if isinstance(model, KANModel)
            else nullcontext()
        )
        _synchronize(self._device)
        self._start = perf_counter()
        with observer:
            optimizer_start = perf_counter()
            yield
            _synchronize(self._device)
            self.elapsed = perf_counter() - optimizer_start
        self.training_time = perf_counter() - self._start

    def _measureGridUpdate(self, device: torch.device, update: Callable[[], bool]) -> None:
        _synchronize(device)
        start = perf_counter()
        applied = update()
        _synchronize(device)
        self.grid_update_time += perf_counter() - start
        self.grid_update_count += 1
        self.grid_update_applied_count += int(applied)

    def record(self, loss: float, components: dict[str, torch.Tensor]) -> None:
        index = len(self)
        self._times.append(perf_counter() - self._start)
        self.append(loss)
        for name, tensor in components.items():
            self._components[name, tensor.device].append((index, tensor.detach()))

    def rows(self, optimizer: str, elapsed_offset: float, evaluation_offset: int) -> list[dict]:
        # Передаём значения компонент на CPU после измеряемого интервала.
        components: list[dict[str, float]] = [{} for _ in self]
        for (name, _), column in self._components.items():
            indices, tensors = zip(*column, strict=True)
            values = torch.stack(tensors).cpu().tolist()
            for index, value in zip(indices, values, strict=True):
                components[index][name] = value
        return [
            {
                "step": step,
                "elapsed_time": elapsed_offset + elapsed,
                "optimizer": optimizer,
                "loss": loss,
                "components": parts,
                "loss_evaluations": evaluation_offset + step,
            }
            for step, (elapsed, loss, parts) in enumerate(
                zip(self._times, self, components, strict=True), start=1
            )
        ]


def _cpuModel() -> str:
    try:
        with Path("/proc/cpuinfo").open() as info:
            for line in info:
                key, _, value = line.partition(":")
                if key.strip() in {"model name", "Hardware"} and value.strip():
                    return value.strip()
    except OSError:
        pass
    return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()


def _environment(parameter: nn.Parameter) -> dict[str, Any]:
    device = parameter.device
    gpu = None
    if device.type in {"cuda", "xpu"}:
        gpu = torch.get_device_module(device).get_device_name(device)
    elif device.type == "mps":
        gpu = torch.backends.mps.get_name()
    return {
        "device": str(device),
        "dtype": str(parameter.dtype),
        "cpu": _cpuModel(),
        "gpu": gpu,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "hip_version": torch.version.hip,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def trainingMetadata(
    source: dict[str, Any],
    model: nn.Module,
    optimizer: optim.Optimizer,
    history: MeasuredHistory,
    trainer: dict[str, Any],
    condition: dict[str, Any],
) -> dict[str, Any]:
    """Добавляет измеренную стадию, сохраняя метаданные предыдущего артефакта."""
    previous = {} if source.get("training_from_checkpoint") else source.get("training", {})
    totals = previous.get("training_statistics", {})
    name = type(optimizer).__name__
    optimizers = dict(totals.get("optimizer_statistics", {}))
    stage_stats = {
        "elapsed_time": history.elapsed,
        "steps": history.steps,
        "iterations": history.iterations,
        "closure_calls": history.closure_calls,
    }
    prior_optimizer = optimizers.get(name, {})
    optimizers[name] = {
        key: prior_optimizer.get(key, 0) + value for key, value in stage_stats.items()
    }
    elapsed_offset = totals.get("training_time", 0.0)
    evaluation_offset = totals.get("loss_evaluations", 0)
    grid_time = totals.get("grid_update_time", 0.0) + history.grid_update_time
    grid_count = totals.get("grid_update_count", 0) + history.grid_update_count
    stage = {
        "name": trainer.get("stageName"),
        "optimizer": name,
        "optimizer_config": optimizer.defaults.copy(),
        "stopping": {key: trainer[key] for key in ("epochs", "lossThreshold") if key in trainer},
        "stop_reason": history.stop_reason,
        "log_interval": trainer.get("logInterval"),
        "condition": {key: condition[key] for key in ("weights", "samples") if key in condition},
        **stage_stats,
        "loss_evaluations": len(history),
        "backward_calls": len(history),
        "grid_update_time": history.grid_update_time,
        "grid_update_count": history.grid_update_count,
        "grid_update_applied_count": history.grid_update_applied_count,
        "history": history.rows(name, elapsed_offset, evaluation_offset),
    }
    if not previous:
        previous = {
            "run_id": uuid4().hex,
            "environment": _environment(optimizer.param_groups[0]["params"][0]),
            "model": {
                "architecture": type(model).__name__,
                "label": trainer.get("modelName"),
                "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "configuration": source.get("configuration", {}),
            },
            "seed": torch.initial_seed(),
        }
    return previous | {
        "stages": [*previous.get("stages", ()), stage],
        "training_statistics": {
            "training_time": elapsed_offset + history.training_time,
            "adam_time": optimizers.get("Adam", {}).get("elapsed_time", 0.0),
            "adam_steps": optimizers.get("Adam", {}).get("steps", 0),
            "lbfgs_time": optimizers.get("LBFGS", {}).get("elapsed_time", 0.0),
            "lbfgs_steps": optimizers.get("LBFGS", {}).get("steps", 0),
            "lbfgs_iterations": optimizers.get("LBFGS", {}).get("iterations", 0),
            "closure_calls": optimizers.get("LBFGS", {}).get("closure_calls", 0),
            "optimizer_statistics": optimizers,
            "loss_evaluations": evaluation_offset + len(history),
            "backward_calls": totals.get("backward_calls", 0) + len(history),
            "grid_update_time": grid_time,
            "grid_update_count": grid_count,
            "grid_update_mean_time": grid_time / grid_count if grid_count else None,
            "grid_update_applied_count": totals.get("grid_update_applied_count", 0)
            + history.grid_update_applied_count,
        },
    }
