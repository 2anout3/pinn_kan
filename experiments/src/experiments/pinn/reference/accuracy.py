"""Узел оценки модели на общей с эталоном контрольной сетке."""

import json
import logging
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from experiments.pinn.reference.data import ReferenceData, metric_values, quadrature
from pinn_platform.core import Artifact, Operation
from pinn_platform.operation.evaluator import ModelEvaluator

log = logging.getLogger(__name__)
METRICS = ("mae", "mse", "rmse", "relative_l1", "relative_l2", "max_abs_error")
MOMENTUM_NAMES = {"q", "m", "hv"}


@dataclass(frozen=True)
class AccuracyOptions:
    metrics: tuple[str, ...] = METRICS
    batch_size: int | None = 8192
    quadrature_order: int = 8
    temporal: bool = True
    intervals: dict[str, list[float]] = field(default_factory=dict)
    split_at_breaking: bool = True
    model_components: tuple[str, ...] | None = None
    save_predictions: bool = False
    save_errors: bool = False
    reference_ratio_threshold: float = 0.1
    zero_norm_tolerance: float = float(np.finfo(float).eps)

    def __post_init__(self):
        if (
            not self.metrics
            or len(set(self.metrics)) != len(self.metrics)
            or set(self.metrics) - set(METRICS)
        ):
            raise ValueError(f"metrics must be a nonempty selection from {METRICS}")
        if self.batch_size is not None and (
            type(self.batch_size) is not int or self.batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer or null")
        if type(self.quadrature_order) is not int or self.quadrature_order < 1:
            raise ValueError("quadrature_order must be a positive integer")
        for name, bounds in self.intervals.items():
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError(f"invalid interval {name!r}")
        if self.split_at_breaking and {"before_breaking", "after_breaking"} & self.intervals.keys():
            raise ValueError("before_breaking and after_breaking are reserved interval names")
        for value in (self.reference_ratio_threshold, self.zero_norm_tolerance):
            if not np.isfinite(value) or value < 0:
                raise ValueError("accuracy thresholds must be finite and nonnegative")


class Statistics:
    """Суммирует ошибки, нормы эталона и максимум в float64."""

    def __init__(self, components):
        self.count = 0
        self.sums = np.zeros((4, components), dtype=np.float64)
        self.maximum = np.zeros(components, dtype=np.float64)

    def update(self, prediction, reference):
        prediction, reference = (
            np.asarray(item, dtype=np.float64) for item in (prediction, reference)
        )
        if prediction.shape != reference.shape or prediction.ndim != 2:
            raise ValueError(
                "predictions and reference must have matching (samples, components) shapes"
            )
        if not (np.isfinite(prediction).all() and np.isfinite(reference).all()):
            raise ValueError("predictions and reference must be finite")
        difference = abs(prediction - reference)
        self.count += len(difference)
        with np.errstate(over="ignore"):
            self.sums += [
                np.sum(difference, axis=0),
                np.sum(difference**2, axis=0),
                np.sum(abs(reference), axis=0),
                np.sum(reference**2, axis=0),
            ]
        if not np.isfinite(self.sums).all():
            raise ValueError("overflow while accumulating accuracy statistics")
        self.maximum = np.maximum(self.maximum, difference.max(axis=0))
        return difference

    def merge(self, other):
        self.count += other.count
        self.sums += other.sums
        self.maximum = np.maximum(self.maximum, other.maximum)

    def summarize(self, names, options):
        if not self.count:
            return None
        if not np.isfinite(self.sums).all():
            raise ValueError("overflow while accumulating accuracy statistics")
        metrics = {}
        for i, name in enumerate(names):
            values = metric_values(
                *self.sums[:, i] / self.count, self.maximum[i], options.zero_norm_tolerance
            )
            selected = {key: values[key] for key in options.metrics}
            reasons = {
                key: "reference_norm_at_or_below_tolerance"
                for key, value in selected.items()
                if value is None
            }
            metrics[name] = selected | ({"undefined": reasons} if reasons else {})
        return metrics


def _canonical(name):
    return "q" if name in MOMENTUM_NAMES else name


def _component_order(source, target):
    source, target = (tuple(map(_canonical, names)) for names in (source, target))
    if (
        len(set(source)) != len(source)
        or len(set(target)) != len(target)
        or not (
            set(source) == set(target)
            or {frozenset(source), frozenset(target)}
            == {frozenset(("h", "q")), frozenset(("h", "v"))}
        )
    ):
        raise ValueError("incompatible model and reference components")
    return source, target


def _convert(values, source, target):
    if values.shape[-1] != len(source):
        raise ValueError("model output width does not match its component names")
    if not np.isfinite(values).all():
        raise ValueError("model predictions must be finite")
    if set(source) == set(target):
        return values[..., [source.index(name) for name in target]]
    h = values[..., source.index("h")]
    if "v" in source:
        converted = h * values[..., source.index("v")]
    else:
        if np.any(h <= 0):
            raise ValueError(
                "positive predicted depth is required to convert discharge to velocity"
            )
        converted = values[..., source.index("q")] / h
    return np.stack([h if name == "h" else converted for name in target], axis=-1)


def _axis(axis, lower, upper):
    axis = np.asarray(axis, dtype=np.float64)
    if (
        axis.ndim != 1
        or not len(axis)
        or not np.isfinite(axis).all()
        or np.any(np.diff(axis) <= 0)
        or axis[0] < lower
        or axis[-1] > upper
    ):
        raise ValueError(
            "control coordinates must be nonempty, finite, increasing and in the domain"
        )
    return axis


class EvaluationGrid(Operation):
    def __init__(self, problem, time_samples, space_samples, times=None):
        if any(type(n) is not int or n < 2 for n in (time_samples, space_samples)):
            raise ValueError("evaluation grid needs at least two samples per dimension")
        start, end = problem["start"], problem["end"]
        self.axes = (
            _axis(
                np.linspace(start[0], end[0], time_samples) if times is None else times,
                start[0],
                end[0],
            ),
            np.linspace(start[1], end[1], space_samples),
        )

    def run(self, inputs):
        return {"control": Artifact(self.axes, {"coordinates": ["t", "x"]})}


class ReferenceSource(Operation):
    def __init__(self, case, path):
        self.case, self.path = case, path

    def run(self, inputs):
        if self.path is not None:
            data = ReferenceData.load(self.path, expected_problem=self.case.problem)
            return {"reference": Artifact(data, data.metadata)}
        if self.case.solve is None:
            raise ValueError("a numerical problem requires a stored reference_path")
        return {
            "reference": Artifact(
                self.case,
                {
                    "problem": self.case.problem,
                    "representation": "point",
                    "method": self.case.method,
                    "breaking_time": _breaking_time(self.case.details, self.case.start[0]),
                },
            )
        }


def _breaking_time(details, start):
    time = details.get("breaking_time")
    return None if time is None else start + time


class SolutionEvaluation(Operation):
    """Потребляет model, reference и, для функции, control=(t,x)."""

    def __init__(self, problem, label, options=None, output=None):
        self.problem, self.label, self.output = problem, label, output
        self.options = options if options is not None else AccuracyOptions()
        self.evaluator = ModelEvaluator(self.options.batch_size)

    def _inputs(self, inputs):
        reference = inputs["reference"]
        source = reference.value
        stored = isinstance(source, ReferenceData)
        metadata = source.metadata if stored else reference.meta
        model = inputs["model"]
        if (
            metadata.get("problem") != self.problem
            or model.meta.get("problem", self.problem) != self.problem
        ):
            raise ValueError("model and reference describe different physical configurations")
        if stored:
            axes = (source.t, source.x)
            if "control" in inputs:
                given = inputs["control"].value
                if len(given) != 2 or any(
                    not np.array_equal(a, b) for a, b in zip(axes, given, strict=True)
                ):
                    raise ValueError("control coordinates do not match the stored reference axes")
            estimate = source.error_estimate
            breaking = metadata.get("breaking_time", source.convergence.get("breaking_time"))
            if breaking is None:
                breaking = _breaking_time(source.solver_config, self.problem["start"][0])
        else:
            if (
                not callable(source)
                or metadata.get("representation") != "point"
                or "control" not in inputs
            ):
                raise ValueError("a callable point reference requires control coordinates")
            axes = inputs["control"].value
            estimate, breaking = metadata.get("error_estimate"), metadata.get("breaking_time")
        if len(axes) != 2:
            raise ValueError("control must provide time and space axes")
        t, x = (
            _axis(a, low, high)
            for a, low, high in zip(axes, self.problem["start"], self.problem["end"], strict=True)
        )
        edges = source.x_edges if stored else None
        if edges is not None:
            _axis(edges, self.problem["start"][1], self.problem["end"][1])
        if breaking is not None and not np.isfinite(breaking):
            raise ValueError("breaking time must be finite")
        return model, source, t, x, edges, metadata, estimate, breaking

    def _intervals(self, times, breaking):
        masks = {
            name: (times >= lo) & (times <= hi) for name, (lo, hi) in self.options.intervals.items()
        }
        if self.options.split_at_breaking and breaking is not None:
            initially_discontinuous = self.problem.get(
                "initial_discontinuous", False
            ) or self.problem.get("profile") in {
                "stepInitial",
                "damBreakInitial",
                "hydraulicJumpInitial",
            }
            if not initially_discontinuous and breaking > self.problem["start"][0]:
                masks["before_breaking"] = times < breaking
            masks["after_breaking"] = times > breaking
        return masks

    def _predict(self, model, points, device, dtype):
        domain = Artifact(torch.as_tensor(points, device=device, dtype=dtype), {})
        return self.evaluator.run({"domain": domain, "model": model})["values"].value.cpu().numpy()

    def run(self, inputs):
        model, reference, t, x, edges, metadata, estimate, breaking = self._inputs(inputs)
        config = self.options
        names = tuple(self.problem["components"])
        components = _component_order(config.model_components or names, names)
        if (
            edges is not None
            and self.problem.get("equation") == "shallow_water"
            and set(components[1]) != {"h", "q"}
        ):
            raise ValueError("shallow-water cell averages must contain depth and discharge")
        parameters = tuple(chain(model.value.parameters(), model.value.buffers()))
        floating = next((p for p in parameters if p.is_floating_point()), None)
        dtype = floating.dtype if floating is not None else torch.float64
        device = (
            floating.device
            if floating is not None
            else (parameters[0].device if parameters else torch.device("cpu"))
        )
        representation = metadata["representation"]
        total, per_time = Statistics(len(names)), []
        masks = self._intervals(t, breaking)
        grouped = {name: Statistics(len(names)) for name in masks}
        arrays = self._arrays(t, x, edges, len(names))
        quadrature_x, weights = (
            quadrature(edges, config.quadrature_order) if edges is not None else (x, None)
        )
        width = len(x)
        if config.batch_size is not None:
            width = max(
                1, config.batch_size // (config.quadrature_order if edges is not None else 1)
            )
        modes = [(module, module.training) for module in model.value.modules()]
        try:
            model.value.eval()
            for i, time in enumerate(t):
                current = Statistics(len(names))
                for start in range(0, len(x), width):
                    part = slice(start, start + width)
                    xx = quadrature_x[part]
                    points = np.stack((np.full_like(xx, time), xx), axis=-1)
                    predicted = _convert(self._predict(model, points, device, dtype), *components)
                    if weights is not None:
                        predicted = np.einsum("nkc,k->nc", predicted, weights, dtype=np.float64)
                    expected = (
                        reference.q[i, part]
                        if isinstance(reference, ReferenceData)
                        else reference(points)
                    )
                    difference = current.update(predicted, expected)
                    for key, value in (
                        ("predictions", predicted),
                        ("reference", expected),
                        ("absolute_errors", difference),
                    ):
                        if key in arrays:
                            arrays[key][i, part] = value
                total.merge(current)
                for key, mask in masks.items():
                    if mask[i]:
                        grouped[key].merge(current)
                if config.temporal:
                    per_time.append(current.summarize(names, config))
        finally:
            for module, training in modes:
                module.training = training
        result_metadata = {
            "equation": self.problem["equation"],
            "problem": self.problem,
            "model": self.label,
            "components": list(names),
            "representation": representation,
            "samples": total.count,
            "breaking_time": breaking,
            "evaluation_config": vars(config),
            "reference_method": metadata.get("method"),
            "prediction_dtype": str(dtype),
        }
        relative_config = AccuracyOptions(
            metrics=("relative_l2",), zero_norm_tolerance=config.zero_norm_tolerance
        )
        result = {
            "metadata": result_metadata,
            "metrics": total.summarize(names, config),
            "temporal_metrics": self._temporal(t, names, per_time) if config.temporal else None,
            "interval_metrics": {
                key: {"samples": value.count, "metrics": value.summarize(names, config)}
                for key, value in grouped.items()
            },
            "reference_accuracy": self._reference_accuracy(
                estimate,
                total.summarize(names, relative_config),
                representation,
            ),
        }
        if arrays:
            result["arrays"] = arrays
        if self.output is not None:
            save_accuracy(result, Path(self.output))
        return {"accuracy": Artifact(result, result_metadata)}

    def _arrays(self, t, x, edges, width):
        config = self.options
        if not (config.save_predictions or config.save_errors):
            return {}
        shape = (len(t), len(x), width)
        arrays = {"t": t, "x": x, "reference": np.empty(shape)}
        if edges is not None:
            arrays["x_edges"] = edges
        if config.save_predictions:
            arrays["predictions"] = np.empty(shape)
        if config.save_errors:
            arrays["absolute_errors"] = np.empty(shape)
        return arrays

    def _temporal(self, times, names, slices):
        maximum = {}
        for name in names:
            maximum[name] = {}
            for metric in self.options.metrics:
                available = [
                    (row[name][metric], float(time))
                    for time, row in zip(times, slices, strict=True)
                    if row[name][metric] is not None
                ]
                maximum[name][metric] = (
                    dict(
                        zip(
                            ("value", "time"), max(available, key=lambda pair: pair[0]), strict=True
                        )
                    )
                    if available
                    else None
                )
        return {"t": times.tolist(), "metrics": slices, "final": slices[-1], "maximum": maximum}

    def _reference_accuracy(self, estimate, metrics, representation):
        if estimate is None:
            return {"status": "unavailable", "reason": "reference has no error estimate"}
        overall = estimate.get("overall")
        if not isinstance(overall, dict) or any(
            overall.get(key) != value
            for key, value in {
                "metric": "relative_l2",
                "normalization": "equal_samples",
                "scope": "all_samples",
                "representation": representation,
            }.items()
        ):
            return {
                "status": "incomparable",
                "estimate": estimate,
                "reason": "no overall relative L2 estimate with matching normalization and scope",
            }
        comparison = {}
        for name, measured in metrics.items():
            ref = overall.get("components", {}).get(name)
            pinn = measured["relative_l2"]
            if ref is None or pinn is None:
                comparison[name] = {
                    "status": "unavailable",
                    "reference_error": ref,
                    "pinn_error": pinn,
                }
                continue
            if not np.isfinite(ref) or ref < 0:
                raise ValueError("reference error estimates must be finite and nonnegative")
            ratio = ref / pinn if pinn > 0 else None
            adequate = ref <= self.options.reference_ratio_threshold * pinn
            comparison[name] = {
                "reference_error": ref,
                "pinn_error": pinn,
                "ratio": ratio,
                "adequate": adequate,
                "reason": "zero_pinn_error" if pinn == 0 else None,
            }
            if not adequate:
                log.warning(
                    "%s/%s: reference error exceeds the threshold relative to PINN error",
                    self.label,
                    name,
                )
        return {
            "status": "available",
            "estimate": estimate,
            "components": comparison,
            "threshold": self.options.reference_ratio_threshold,
            "empirical": True,
        }


def save_accuracy(result, path):
    arrays = result.get("arrays")
    array_path = path.with_suffix(".h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or (arrays and array_path.exists()):
        raise FileExistsError(f"accuracy report already exists: {path}")
    summary = {key: value for key, value in result.items() if key != "arrays"}
    if arrays:
        summary["arrays_file"] = array_path.name
    content = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    with TemporaryDirectory(prefix=".accuracy-", dir=path.parent) as directory:
        staged_report = Path(directory) / "summary.json"
        staged_report.write_text(content + "\n", encoding="utf-8")
        if arrays:
            staged_arrays = Path(directory) / "arrays.h5"
            with h5py.File(staged_arrays, "x") as file:
                for key, value in arrays.items():
                    file.create_dataset(key, data=value)
            array_path.hardlink_to(staged_arrays)
        try:
            path.hardlink_to(staged_report)
        except BaseException:
            if arrays:
                array_path.unlink()
            raise
