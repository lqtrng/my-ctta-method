"""Adapting: one adaptation step per image (steps [2] to [7] of ARCHITECTURE.md)."""

from __future__ import annotations

import random

import numpy as np
import torch

from adaptation.learning import Learning, default_learning
from adaptation.supervision import SupervisionGenerator
from modeling.models import Model


class Adapting:
    """Holds the target model, adapts it on each image and returns its prediction.

    The supervision generator, the learning and the optimizer state are kept across the whole
    stream; nothing is ever reset. It sees ``image`` and ``full`` only, never the label.
    ``seed`` is set once, here at the start, and never again.
    """

    def __init__(self, supervision_generator: SupervisionGenerator, target_model: Model,
                 learning: Learning | None = None, seed: int = 0) -> None:
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.supervision_generator = supervision_generator
        self.target_model = target_model
        # Default: the Learning for as many supervisions as the generator returns.
        self.learning = learning or default_learning(supervision_generator.SUPERVISIONS)
        # What the last adaptation step did: the generator's info (e.g. crops), loss and consensus.
        self.last: dict = {}

    def __call__(self, image: torch.Tensor, full: torch.Tensor) -> torch.Tensor:
        """image: (1, 3, S, S); full: (1, 3, H, W). Returns class probabilities (C, S, S)."""
        supervisions, info = self.supervision_generator.generate(image, full)               # [2]-[5]
        outcome = self.learning.step(self.target_model, image, *supervisions)                # [6]
        self.target_model.eval()
        with torch.no_grad():
            prediction = self.target_model(image)[0]                                         # [7]
        self.last = {**outcome, **info}
        return prediction
