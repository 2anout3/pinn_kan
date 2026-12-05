"""Исследует важность гиперпараметров по последовательности Соболя."""

import argparse
import fcntl
import gc
import hashlib
import json
import logging
import math
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import optuna
from hydra import compose, initialize_config_module
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from optuna.importance import (
    BaseImportanceEvaluator,
    FanovaImportanceEvaluator,
    PedAnovaImportanceEvaluator,
)
from optuna.trial import FrozenTrial, TrialState
from yaml import YAMLError

from experiments.pinn.build import buildPipeline
from experiments.pinn.tune import (
    _addValidation,
    _modelSearchSpace,
    _runTrainingTrial,
    prepareStudyConfig,
)
from pinn_networks.kan.initial.initialization import SCHEMES

log = logging.getLogger(__name__)
SEED = 42
FIRST_MILESTONE = 129
MILESTONE_STEP = 128
LAST_MILESTONE = 1025
FINISHED = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)
EVALUATORS = ("fanova", "pedanova")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS qmc_importance (
    study_name TEXT NOT NULL,
    task TEXT NOT NULL,
    model_name TEXT NOT NULL,
    n_trials INTEGER NOT NULL,
    n_complete INTEGER NOT NULL,
    evaluator TEXT NOT NULL,
    evaluator_settings TEXT NOT NULL,
    importances TEXT NOT NULL,
    PRIMARY KEY (study_name, n_trials, evaluator, evaluator_settings)
);

CREATE VIEW IF NOT EXISTS qmc_parameter_importance AS
SELECT study_name, task, model_name, n_trials, n_complete, evaluator, evaluator_settings,
       parameter.key AS parameter, parameter.value AS importance
FROM qmc_importance, json_each(qmc_importance.importances) AS parameter;
"""


def analyze_importance(
    study: optuna.Study,
    evaluator: BaseImportanceEvaluator,
    *,
    trials: list[FrozenTrial],
    database: sqlite3.Connection,
    task: str,
    model_name: str,
    method: str,
    settings: str,
) -> dict[str, float]:
    """Считает важность по завершённым испытаниям рубежа и сохраняет снимок."""
    complete = [
        trial
        for trial in trials
        if trial.state == TrialState.COMPLETE
        and trial.value is not None
        and math.isfinite(trial.value)
    ]
    importances: dict[str, float] = {}
    if len({trial.value for trial in complete}) >= 2:
        # При возобновлении в основном study уже могут быть испытания после этого рубежа.
        snapshot = optuna.create_study(direction=study.direction)
        snapshot.add_trials(complete)
        raw = evaluator.evaluate(snapshot)
        total = sum(raw.values())
        if total > 0:
            importances = {parameter: float(value / total) for parameter, value in raw.items()}

    with database:
        database.execute(
            """
            INSERT INTO qmc_importance
                (study_name, task, model_name, n_trials, n_complete, evaluator,
                 evaluator_settings, importances)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (study_name, n_trials, evaluator, evaluator_settings)
            DO UPDATE SET n_complete = excluded.n_complete, importances = excluded.importances
            """,
            (
                study.study_name,
                task,
                model_name,
                len(trials),
                len(complete),
                method,
                settings,
                json.dumps(importances, allow_nan=False),
            ),
        )
    return importances


def _studyConfiguration(cfg: DictConfig, label: str, model: DictConfig) -> dict[str, Any]:
    """Фиксирует настройки, определяющие точки поиска и результат испытания."""
    sections = ("domain", "pde", "initial", "boundary", "loss", "samples")
    architecture = OmegaConf.to_container(model, resolve=True)
    if not architecture.get("initializer"):
        architecture.pop("initializer", None)
    return {
        "objective": "uniform_width",
        "sampler": {"qmc_type": "sobol", "scramble": True, "seed": SEED},
        "dtype": cfg.dtype,
        "device": cfg.device,
        "deterministic": cfg.deterministic,
        "pipeline": {name: OmegaConf.to_container(cfg[name], resolve=True) for name in sections},
        "schedule": list(cfg.schedule),
        "stages": {
            stage: OmegaConf.to_container(cfg.stages[stage], resolve=True) for stage in cfg.schedule
        },
        "model": OmegaConf.to_container(cfg.models[label], resolve=True),
        "architecture": architecture,
        "search": {
            name: OmegaConf.to_container(cfg.tune_config[name], resolve=True)
            for name in ("seed", "adam_epochs", "lbfgs_maxiter", "validation")
        },
    }


def _buildObjective(
    cfg: DictConfig, label: str, model: DictConfig
) -> Callable[[optuna.Trial], float]:
    modelCfg = cfg.models[label]
    initializer = model.get("initializer") or {}
    supported = {"initScheme", "initAlpha", "initBeta"} & modelCfg.keys()
    unknown = initializer.keys() - supported
    if unknown:
        raise ValueError(f"{label}: unsupported initializer parameters {sorted(unknown)}")
    schemes = initializer.get("initScheme")
    if schemes is not None and (not schemes or set(schemes) - set(SCHEMES)):
        raise ValueError(f"{label}: initScheme must contain choices from {SCHEMES}")
    powerLaw = (
        "power_law" in schemes if schemes is not None else modelCfg.get("initScheme") == "power_law"
    )
    exponents = {
        name: initializer[name]
        for name in ("initAlpha", "initBeta")
        if powerLaw and name in initializer
    }

    built = buildPipeline(cfg, withPlots=False)
    lastTrainer = built.trainers[label][cfg.schedule[-1]]
    validation = _addValidation(built, cfg, lastTrainer)
    oldFeatures = modelCfg.features
    countLayers = model.count_layers
    widths = model.width

    def objective(trial: optuna.Trial) -> float:
        n_layers = trial.suggest_int("n_layers", countLayers.min, countLayers.max)
        width = trial.suggest_int("width", widths.min, widths.max)
        modelParameters: dict[str, Any] = {
            "features": [oldFeatures[0]] + [width] * n_layers + [oldFeatures[-1]]
        }
        if schemes is not None:
            modelParameters["initScheme"] = trial.suggest_categorical("initScheme", list(schemes))
        # Одни и те же параметры присутствуют в каждом испытании Sobol.
        for name, bounds in exponents.items():
            modelParameters[name] = trial.suggest_float(name, bounds.low, bounds.high)
        score = _runTrainingTrial(trial, built, cfg, label, modelParameters, validation)
        if not math.isfinite(score):
            raise optuna.TrialPruned(f"non-finite validation loss: {score}")
        return score

    return objective


def _optimizePair(
    *,
    task: str,
    cfg: DictConfig,
    label: str,
    storage: optuna.storages.RDBStorage,
    database: sqlite3.Connection,
    milestones: list[int],
    evaluators: dict[str, tuple[BaseImportanceEvaluator, str]],
) -> None:
    cfg = prepareStudyConfig(cfg, label)
    if not cfg.schedule:
        raise ValueError(f"{task}/{label}: an importance study requires a training stage")
    model = _modelSearchSpace(cfg.tune_config, label)
    configuration = _studyConfiguration(cfg, label, model)
    # Диапазоны QMC остаются фиксированными, даже если исходный YAML ссылается на seed.
    for name, value in configuration["search"].items():
        cfg.tune_config[name] = value
    serialized = json.dumps(configuration, sort_keys=True, allow_nan=False)
    fingerprint = hashlib.sha256(serialized.encode()).hexdigest()[:16]
    study = optuna.create_study(
        study_name=f"qmc:{task}:{label}:{fingerprint}",
        direction="minimize",
        storage=storage,
        sampler=optuna.samplers.QMCSampler(
            qmc_type="sobol",
            scramble=True,
            seed=SEED,
            independent_sampler=optuna.samplers.RandomSampler(seed=SEED),
        ),
        load_if_exists=True,
    )
    saved = study.user_attrs.get("configuration")
    if saved is None:
        study.set_user_attr("configuration", configuration)
    elif saved != configuration:
        raise ValueError(f"{study.study_name}: saved configuration does not match")

    # Эта команда держит эксклюзивную блокировку файла на протяжении исследования.
    # RUNNING после перезапуска остались от оборванного процесса.
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)

    savedMilestones = set(
        database.execute(
            "SELECT n_trials, evaluator, evaluator_settings FROM qmc_importance WHERE study_name=?",
            (study.study_name,),
        )
    )
    trials = study.get_trials(deepcopy=False, states=FINISHED)
    objective = None
    for milestone in milestones:
        remaining = milestone - len(trials)
        if remaining > 0:
            if objective is None:
                objective = _buildObjective(cfg, label, model)
            log.info("%s: optimizing %d trials to reach %d", study.study_name, remaining, milestone)
            study.optimize(objective, n_trials=remaining, n_jobs=1)
            trials = study.get_trials(deepcopy=False, states=FINISHED)
        for method, (evaluator, settings) in evaluators.items():
            if (milestone, method, settings) in savedMilestones:
                continue
            scores = analyze_importance(
                study,
                evaluator,
                trials=trials[:milestone],
                database=database,
                task=task,
                model_name=label,
                method=method,
                settings=settings,
            )
            log.info("%s: %d trials, %s importance %s", study.study_name, milestone, method, scores)


@dataclass
class _RunConfig:
    tasks: list[str] = field(default_factory=lambda: ["transport"])
    models: list[str] | None = None
    database: str = "outputs/importance.sqlite3"
    evaluators: list[str] = field(default_factory=lambda: ["pedanova"])
    target_quantile: float = 0.25
    max_trials: int = LAST_MILESTONE
    pipeline: dict[str, Any] = field(default_factory=dict)
    overrides: list[str] = field(default_factory=list)


def _parseConfig() -> tuple[DictConfig, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="путь к YAML исследования")
    parser.add_argument("--tasks", nargs="+", help="имена YAML задач")
    parser.add_argument("--models", nargs="+", help="метки моделей, по умолчанию все для задачи")
    parser.add_argument("--database", help="путь к SQLite")
    parser.add_argument("--evaluators", nargs="+", choices=EVALUATORS)
    parser.add_argument("--target-quantile", type=float, help="доля для PED-ANOVA")
    parser.add_argument("--max-trials", type=int, help="лимит испытаний для пары задача–модель")
    parser.add_argument("overrides", nargs="*", help="переопределения Hydra после --")
    args = parser.parse_args()
    settings = OmegaConf.structured(_RunConfig)
    if args.config is not None:
        try:
            settings = OmegaConf.merge(settings, OmegaConf.load(args.config.expanduser()))
        except (OSError, OmegaConfBaseException, YAMLError) as exc:
            parser.error(f"{args.config}: {exc}")

    for name in ("tasks", "models", "database", "evaluators", "target_quantile", "max_trials"):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    settings.overrides.extend(args.overrides)
    if not settings.tasks:
        parser.error("tasks must contain at least one task")
    if not settings.evaluators or set(settings.evaluators) - set(EVALUATORS):
        parser.error(f"evaluators must contain one or both of {EVALUATORS}")
    if not 2 <= settings.max_trials <= LAST_MILESTONE:
        parser.error(f"--max-trials must be between 2 and {LAST_MILESTONE}")
    if not 0 < settings.target_quantile <= 1:
        parser.error("--target-quantile must be in (0, 1]")
    return settings, parser


def main() -> None:
    settings, parser = _parseConfig()
    if find_spec("scipy") is None:
        parser.error("Sobol requires SciPy. Run uv sync --package experiments")
    if "fanova" in settings.evaluators and find_spec("sklearn") is None:
        parser.error(
            "fANOVA requires scikit-learn. Run uv sync --package experiments --extra fanova"
        )

    logging.basicConfig(level=logging.INFO, format="[%(name)s][%(levelname)s] %(message)s")
    evaluators: dict[str, tuple[BaseImportanceEvaluator, str]] = {}
    for method in dict.fromkeys(settings.evaluators):
        if method == "fanova":
            evaluators[method] = (FanovaImportanceEvaluator(seed=SEED), json.dumps({"seed": SEED}))
        else:
            evaluators[method] = (
                PedAnovaImportanceEvaluator(target_quantile=settings.target_quantile),
                json.dumps({"target_quantile": settings.target_quantile}),
            )

    milestones = list(range(FIRST_MILESTONE, settings.max_trials + 1, MILESTONE_STEP))
    if not milestones or milestones[-1] != settings.max_trials:
        milestones.append(settings.max_trials)
    pairs: list[tuple[str, DictConfig, str]] = []
    with initialize_config_module(config_module="experiments.pinn.conf", version_base=None):
        overrides = OmegaConf.to_container(settings.overrides, resolve=False)
        if settings.pipeline:
            ConfigStore.instance().store(
                group="importance_overrides",
                name="pipeline",
                package="_global_",
                node=settings.pipeline,
            )
            overrides.insert(0, "+importance_overrides=pipeline")
        for task in dict.fromkeys(settings.tasks):
            cfg = compose(config_name=task, overrides=[*overrides, "checkpoint.load=[]"])
            labels = list(dict.fromkeys(settings.models or cfg.models))
            unknown = set(labels) - set(cfg.models)
            if unknown:
                parser.error(
                    f"{task}: unknown models {sorted(unknown)}, available: {list(cfg.models)}"
                )
            pairs.extend((task, cfg, label) for label in labels)

    path = Path(settings.database).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another importance run is using {path}")
        storage = optuna.storages.RDBStorage(f"sqlite:///{path}")
        with closing(sqlite3.connect(path)) as database:
            database.executescript(_SCHEMA)
            for task, cfg, label in pairs:
                _optimizePair(
                    task=task,
                    cfg=cfg,
                    label=label,
                    storage=storage,
                    database=database,
                    milestones=milestones,
                    evaluators=evaluators,
                )
                # Группы графа образуют циклы и могут удерживать тензоры до сборки мусора.
                gc.collect()


if __name__ == "__main__":
    main()
