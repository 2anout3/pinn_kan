"""Подбирает архитектуру PINN, сид и бюджеты обучения по проверочным потерям."""

import copy
import logging
from typing import Any, override

import hydra
import optuna
import torch
from omegaconf import DictConfig, open_dict

from experiments.pinn import nodes
from experiments.pinn.__main__ import pickDevice as pickDevice
from experiments.pinn.build import (
    ROOT,
    Built,
    buildPipeline,
    make,
    makeTrainer,
    place,
    placeConditions,
    placeSampleSources,
    replace,
    seedTraining,
    setup,
)
from pinn_platform.core import Artifact, OpArg, Operation, PipelineNode

log = logging.getLogger(__name__)


class ValidationScore(Operation):
    """Вычисляет общие проверочные потери с градиентами по координатам для PDE."""

    @override
    def run(self, inputs: OpArg) -> OpArg:
        condition = inputs["condition"].value
        with torch.enable_grad():
            score = condition(inputs["model"].value).item()
        return {"score": Artifact(value=score, meta={"kind": "validation_loss"})}


def _addValidation(built: Built, cfg: DictConfig, lastTrainer: PipelineNode) -> PipelineNode:
    pipe = built.pipe
    parts = pipe.getNode(ROOT / "data" / "parts")
    pde = pipe.getNode(ROOT / "problem" / "pde")
    loss = pipe.getNode(ROOT / "problem" / "loss")
    settings = cfg.tune_config.validation
    counts = {
        "initial": settings.get("initial_count"),
        "boundary": settings.get("boundary_count"),
        "pde": settings.count,
    }
    samplers = {
        name: nodes.validateSample(count=count, seed=settings.seed)
        for name, count in counts.items()
    }
    validationRoot = ROOT / "validation"
    with pipe.group(validationRoot):
        with pipe.group(validationRoot / "data"):
            sources = placeSampleSources(pipe, parts, samplers)
        conditions = placeConditions(pipe, cfg, sources, pde, loss)
        combined = place(
            pipe,
            "condition",
            nodes.weightedCondition(dict.fromkeys(conditions, 1.0)),
            **{name: (node, "condition") for name, node in conditions.items()},
        )
        return place(
            pipe,
            "score",
            ValidationScore(),
            condition=(combined, "condition"),
            model=(lastTrainer, "model"),
        )


def prepareStudyConfig(cfg: DictConfig, label: str) -> DictConfig:
    """Копирует конфигурацию и оставляет одну модель для исследования."""
    cfg = copy.deepcopy(cfg)
    if label not in cfg.models:
        raise ValueError(f"study model {label!r} is not selected: {list(cfg.models)}")
    if label in cfg.checkpoint.load:
        raise ValueError(f"study requires training {label!r}; remove it from checkpoint.load")

    with open_dict(cfg.models):
        for name in list(cfg.models):
            if name != label:
                del cfg.models[name]
    cfg.checkpoint.load = []
    cfg.checkpoint.save = False
    cfg.plotDir = None
    if "accuracy" in cfg:
        cfg.accuracy.enabled = False
    for plot in cfg.plots.values():
        plot.show = False
    return cfg


def _replaceTraining(trial: optuna.Trial, built: Built, cfg: DictConfig, label: str) -> None:
    """Применяет пробный сид и заменяет узлы со случайным отбором и тренерами."""
    settings = cfg.tune_config
    seed = trial.suggest_int("seed", settings.seed.low, settings.seed.high)
    seedTraining(cfg, label, seed)
    setup(cfg)

    for name in ("initial", "boundary", "pde"):
        current = built.pipe.getNode(ROOT / "data" / name)
        replace(built, current, make(cfg.samples[name]))

    trainers = built.trainers[label]
    for stage, field, name in (
        ("adam", "epochs", "adam_epochs"),
        ("lbfgs", "maxIter", "lbfgs_maxiter"),
    ):
        if stage not in trainers:
            continue
        trainer = cfg.stages[stage].trainer
        if field in trainer:
            bounds = settings[name]
            trainer[field] = trial.suggest_int(name, bounds.low, bounds.high)
            replace(built, trainers[stage], makeTrainer(trainer, label, stage))


def _modelSearchSpace(settings: DictConfig, label: str) -> DictConfig:
    profiles = settings.model
    if not isinstance(profiles, DictConfig):
        raise ValueError(
            "Use tune_config.model_name to select a model. tune_config.model must be a mapping."
        )
    modelSettings = profiles.get(label, profiles.get("default"))
    if modelSettings is None:
        raise ValueError(f"no tuning settings for {label!r} in tune_config.model")
    return modelSettings


def _runTrainingTrial(
    trial: optuna.Trial,
    built: Built,
    cfg: DictConfig,
    label: str,
    modelParameters: dict[str, Any],
    validation: PipelineNode,
) -> float:
    trialCfg = copy.deepcopy(cfg)
    modelCfg = trialCfg.models[label]
    modelCfg.update(modelParameters)
    _replaceTraining(trial, built, trialCfg, label)
    replace(built, built.models[label], make(modelCfg, **built.env))
    built.pipe.commit()
    built.pipe.run()
    return validation.results["score"].value


def tune_config(cfg: DictConfig) -> optuna.Study:
    label = cfg.tune_config.model_name
    cfg = prepareStudyConfig(cfg, label)
    settings = cfg.tune_config
    modelSettings = _modelSearchSpace(settings, label)
    built = buildPipeline(cfg)
    lastTrainer = built.trainers[label][cfg.schedule[-1]]
    validation = _addValidation(built, cfg, lastTrainer)

    features = cfg.models[label].features

    def objective(trial: optuna.Trial) -> float:
        nFeatures = [features[0]]
        countLayers = trial.suggest_int(
            "countLayers", modelSettings.count_layers.min, modelSettings.count_layers.max
        )

        for i in range(countLayers):
            width = trial.suggest_int(
                f"width_{i}", modelSettings.width.min, modelSettings.width.max
            )
            nFeatures.append(width)
        nFeatures.append(features[-1])
        return _runTrainingTrial(trial, built, cfg, label, {"features": nFeatures}, validation)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=settings.n_trials)
    return study


@hydra.main(version_base=None, config_path="conf", config_name="transport")
def main(cfg: DictConfig) -> None:
    study = tune_config(cfg)

    if any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        log.info("Best validation loss %.6e with %s", study.best_value, study.best_params)
    else:
        log.warning("No tuning trial completed")


if __name__ == "__main__":
    main()
