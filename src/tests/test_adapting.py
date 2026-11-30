import copy

import torch

from adaptation.adapting import Adapting
from adaptation.learning import CropTeachLearning, OneSupervisionLearning
from adaptation.supervision import OneTeacher, SupervisionGenerator, TwoTeacher
from helpers import FixedModel, TinyModel, blob_probabilities

S = 128


def build(target: TinyModel | None = None, **arguments) -> Adapting:
    full_model = FixedModel(blob_probabilities(S, [(10, 10, 20, 20), (80, 70, 30, 30)]))
    crop_model = FixedModel(blob_probabilities(S, [(40, 40, 50, 50)], value=0.8))
    return Adapting(TwoTeacher(full_model, crop_model), target or TinyModel(2), **arguments)


class FixedSupervision(SupervisionGenerator):
    """Always returns the same two supervisions, and records what it was given."""

    SUPERVISIONS = 2

    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        self.calls.append((image, full))
        supervision_1 = blob_probabilities(S, [(30, 30, 40, 40)])
        return (supervision_1, supervision_1[:, 1:].clamp(1e-6, 1 - 1e-6)), {"note": "fixed"}


def test_the_default_learning_is_the_current_method():
    assert type(build().learning) is CropTeachLearning


def test_one_step_runs_the_pipeline_and_returns_the_clean_prediction():
    torch.manual_seed(0)
    adapting = build()
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    prediction = adapting(image, full)
    assert prediction.shape == (2, S, S) and not prediction.requires_grad
    assert torch.allclose(prediction.sum(0), torch.ones(S, S), atol=1e-5)
    assert adapting.last == {"crops": 2, "loss": adapting.last["loss"], "consensus": adapting.last["consensus"]}
    assert adapting.last["loss"] > 0 and 0 <= adapting.last["consensus"] <= 1
    # [7] the prediction is the updated target model's, on the clean image, in eval mode.
    assert not adapting.target_model.training
    with torch.no_grad():
        assert torch.equal(prediction, adapting.target_model(image)[0])


def test_any_supervision_generator_can_be_used():
    torch.manual_seed(0)
    generator = FixedSupervision()
    adapting = Adapting(generator, TinyModel(2))
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    adapting(image, full)
    assert len(generator.calls) == 1 and generator.calls[0][0] is image and generator.calls[0][1] is full
    assert adapting.last["note"] == "fixed" and {"loss", "consensus"} <= set(adapting.last)


def test_the_target_model_is_updated_every_step_and_never_reset():
    torch.manual_seed(0)
    adapting = build()
    states = [copy.deepcopy(adapting.target_model.state_dict())]
    for _ in range(2):
        adapting(torch.rand(1, 3, S, S), torch.rand(1, 3, S, S))
        states.append(copy.deepcopy(adapting.target_model.state_dict()))
    assert not torch.equal(states[0]["conv.weight"], states[1]["conv.weight"])
    assert not torch.equal(states[1]["conv.weight"], states[2]["conv.weight"])
    assert next(iter(adapting.learning.optimizer.state.values()))["step"] == 2


def stream(seed: int) -> list[torch.Tensor]:
    """Predictions on a fixed three-image stream, from the same initial models."""
    generator = torch.Generator().manual_seed(7)
    images = [torch.rand(1, 3, S, S, generator=generator) for _ in range(3)]
    torch.manual_seed(99)                      # the same initial target model every time
    target = TinyModel(2)
    adapting = build(target, seed=seed)
    return [adapting(image, image) for image in images]


def test_the_seed_fixes_the_random_draws_of_the_stream():
    assert build().seed == 0 and build(seed=3).seed == 3
    first, again, other = stream(1), stream(1), stream(2)
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert not all(torch.equal(a, b) for a, b in zip(first, other))


def test_the_default_learning_follows_the_generator():
    full_model = FixedModel(blob_probabilities(S, [(10, 10, 20, 20)]))
    crop_model = FixedModel(blob_probabilities(S, [(40, 40, 50, 50)], value=0.8))
    adapting = Adapting(OneTeacher(full_model, crop_model), TinyModel(2))
    assert type(adapting.learning) is OneSupervisionLearning
    adapting(torch.rand(1, 3, S, S), torch.rand(1, 3, S, S))
    assert set(adapting.last) == {"crops", "loss"}
