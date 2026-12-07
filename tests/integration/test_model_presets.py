import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.pinn.build import buildPipeline, make, seedTraining, trainerConfig
from experiments.pinn.tune import prepareStudyConfig

PRESETS = {
    "transport": [
        ("imp_mlp", 7, 65, 49941, 2880, 2571, None, None),
        ("imp_cheby", 11, 23, 43536, 839, 2530, "glorot", 0.8620086833834648),
    ],
    "burgers": [
        ("imp_mlp", 7, 48, 753, 1318, 2823, None, None),
        ("imp_cheby", 5, 20, 30857, 2214, 2754, "default", 0.9658707631751895),
    ],
    "shallow": [
        ("imp_mlp", 7, 65, 49941, 2880, 2571, None, None),
        ("imp_cheby", 1, 24, 27496, 744, 723, "default", 0.823684343136847),
    ],
    "dam_break": [
        ("imp_cheby", 12, 4, 1988, 2985, 2681, "glorot", 0.7634277306497097),
    ],
}


@pytest.mark.parametrize("task", PRESETS)
def test_task_presets_keep_their_own_architectures_and_trainer_settings(task):
    presets = PRESETS[task]
    overrides = ["device=cpu", "checkpoint.load=[]", "checkpoint.dir=checkpoints", "plotDir=null"]
    with initialize_config_module(config_module="experiments.pinn.conf", version_base=None):
        config = compose(task, overrides=overrides)
    base_models = {"mlp", "kan_spline"}
    if task != "burgers":
        base_models.add("kan_cheby")
    assert set(config.models) == base_models | {p[0] for p in presets}
    sample_config = OmegaConf.to_container(config.samples, resolve=True)
    built = buildPipeline(config)
    shared_condition = built.trainers["mlp"]["adam"].inputs["condition"]
    outputs = 2 if task in {"shallow", "dam_break"} else 1
    for label, depth, width, seed, epochs, iterations, scheme, beta in presets:
        model = config.models[label]
        assert list(model.features) == [2, *([width] * depth), outputs]
        assert config.model_presets[label].seed == seed
        if scheme is not None:
            assert model.initScheme == scheme and model.initBeta == beta
        assert set(built.trainers[label]) == set(config.schedule)
        assert trainerConfig(config, label, "adam").epochs == epochs
        assert trainerConfig(config, label, "lbfgs").maxIter == iterations
        assert trainerConfig(config, label, "warmup").epochs == config.stages.warmup.trainer.epochs

        study = prepareStudyConfig(config, label)
        seedTraining(study, label, seed)
        assert model.seed == study.models[label].seed
        built.models[label].execute()
        original = built.models[label].results["model"].value
        expected = make(study.models[label], **built.env).run({})["model"].value
        torch.testing.assert_close(original.state_dict(), expected.state_dict(), atol=0, rtol=0)
        assert built.trainers[label]["adam"].inputs["condition"] == shared_condition
        assert trainerConfig(study, label, "adam").epochs == epochs
        study.stages.adam.trainer.epochs = 3
        assert trainerConfig(study, label, "adam").epochs == 3
        assert trainerConfig(config, label, "adam").epochs == epochs
    assert trainerConfig(config, "mlp", "adam").epochs == config.stages.adam.trainer.epochs
    assert OmegaConf.to_container(config.samples, resolve=True) == sample_config
