"""Сравнение эталона с обученными моделями через штатный ModelEvaluator."""

import numpy as np
import torch

from experiments.pinn.build import environment, make
from experiments.pinn.reference.data import cell_average, errors, node_weights
from pinn_platform.core import Artifact
from pinn_platform.operation.checkpoint import LoadModelCheckpoint
from pinn_platform.operation.evaluator import ModelEvaluator


def evaluate_models(cfg, reference, checkpoints, quadrature_order):
    evaluator = ModelEvaluator(batchSize=65536)
    env = environment(cfg)
    weights = (
        node_weights(reference.t)[:, None]
        * (
            np.diff(reference.x_edges)
            if reference.x_edges is not None
            else node_weights(reference.x)
        )[None, :]
    )
    results = {}
    for label, path in checkpoints.items():
        model = make(cfg.models[label], **env).run({})["model"]
        loaded = LoadModelCheckpoint(path).run({"model": model})["model"]

        def predict(points, loaded=loaded):
            domain = Artifact(torch.as_tensor(points, **env), {})
            return evaluator.run({"domain": domain, "model": loaded})["values"].value.cpu().numpy()

        quadrature_difference, resolved = None, None
        if reference.x_edges is None:
            points = np.stack(np.meshgrid(reference.t, reference.x, indexing="ij"), axis=-1)
            prediction = predict(points)
        else:
            coarse = cell_average(predict, reference.t, reference.x_edges, quadrature_order)
            prediction = cell_average(predict, reference.t, reference.x_edges, 2 * quadrature_order)
            quadrature_difference = errors(coarse, prediction, weights)
        metrics = errors(prediction, reference.q, weights)
        if quadrature_difference is not None:
            resolved = [
                q["absolute_l2"] <= 0.1 * m["absolute_l2"]
                for q, m in zip(quadrature_difference, metrics, strict=True)
            ]
        results[label] = {
            "checkpoint": str(path),
            "metrics": dict(zip(reference.metadata["problem"]["components"], metrics, strict=True)),
            "quadrature_order": 2 * quadrature_order if reference.x_edges is not None else None,
            "quadrature_difference": quadrature_difference,
            "quadrature_under_tenth_of_model_error": resolved,
        }
    return results
