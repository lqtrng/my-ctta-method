import copy

import torch

from adaptation.fusion import MostForeground
from adaptation.region_proposal import PerRegionSquare, UnionSquare
from adaptation.supervision import AverageTeachers, AverageTeachersThreeCandidate, OneTeacher, OneTeacherSam, OneTeacherThreeCandidate, TwoTeacher, TwoTeacherThreeCandidate
from core.problem import structure_probabilities
from helpers import FixedModel, TinyModel, blob_probabilities

S = 128


def build(kind=TwoTeacher, **strategies) -> TwoTeacher | OneTeacher:
    full_model = FixedModel(blob_probabilities(S, [(10, 10, 20, 20), (80, 70, 30, 30)]))
    crop_model = FixedModel(blob_probabilities(S, [(40, 40, 50, 50)], value=0.8))
    return kind(full_model, crop_model, **strategies)


def test_defaults_are_the_components_of_the_current_method():
    generator = build()
    assert type(generator.region_proposal) is PerRegionSquare
    assert type(generator.fusion) is MostForeground


def test_generate_runs_the_teachers_and_returns_both_supervisions():
    generator = build()
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    (supervision_1, supervision_2), info = generator.generate(image, full)
    # [2] the full-image model saw the stretched image; supervision_1 is its output, untouched.
    assert len(generator.full_model.seen) == 1 and generator.full_model.seen[0] is image
    assert supervision_1 is generator.full_model.probabilities
    # [4] the crop model saw one S x S crop per region; [5] the fusion gave supervision_2.
    assert [tuple(crop.shape) for crop in generator.crop_model.seen] == [(1, 3, S, S)] * 2
    assert supervision_2.shape == (1, 1, S, S) and not supervision_2.requires_grad
    assert supervision_2.min() >= 1e-6 and supervision_2.max() <= 1 - 1e-6
    assert info == {"crops": 2}


def test_the_two_teachers_are_frozen():
    generator = TwoTeacher(TinyModel(2), TinyModel(2))
    before = [copy.deepcopy(model.state_dict()) for model in (generator.full_model, generator.crop_model)]
    torch.manual_seed(0)
    (supervision_1, supervision_2), _ = generator.generate(torch.rand(1, 3, S, S), torch.rand(1, 3, S, S))
    assert not supervision_1.requires_grad and not supervision_2.requires_grad
    for model, state in zip((generator.full_model, generator.crop_model), before):
        assert not model.training
        assert not any(parameter.requires_grad for parameter in model.parameters())
        assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())


def test_a_strategy_can_be_swapped():
    generator = build(region_proposal=UnionSquare())
    _, info = generator.generate(torch.rand(1, 3, S, S), torch.rand(1, 3, S, S))
    assert info == {"crops": 1}


def test_one_teacher_returns_only_the_fusion_output():
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    (expected_1, expected_2), expected_info = build().generate(image, full)
    supervisions, info = build(OneTeacher).generate(image, full)
    assert len(supervisions) == 1 and torch.equal(supervisions[0], expected_2)
    assert info == expected_info == {"crops": 2}


def test_three_candidates_keep_one_crop_per_region():
    generator = build(TwoTeacherThreeCandidate)
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    (supervision_1, supervision_2), info = generator.generate(image, full)
    assert [tuple(crop.shape) for crop in generator.crop_model.seen] == [(1, 3, S, S)] * 6   # 2 regions x 3
    assert info["crops"] == 2 and 1.5 <= info["scale"] <= 2.5
    assert supervision_1 is generator.full_model.probabilities
    assert supervision_2.shape == (1, 1, S, S)


def test_the_candidate_with_the_highest_consensus_is_chosen():
    # SAM: one 50 x 50 square, so the boxes are 75 -> 96 (the minimum), 100 and 125 px. Crop model:
    # foreground on the crop's centre third, a square of side box / 3 in the S frame (32, 33, 42 px):
    # the 2.5x candidate is closest to SAM's 50 px.
    sam = blob_probabilities(S, [(39, 39, 50, 50)])
    crop = blob_probabilities(S, [(S // 3, S // 3, S - 2 * (S // 3), S - 2 * (S // 3))])
    generator = TwoTeacherThreeCandidate(FixedModel(sam), FixedModel(crop))
    (_, supervision_2), info = generator.generate(torch.rand(1, 3, S, S), torch.rand(1, 3, S, S))
    assert info == {"crops": 1, "scale": 2.5}
    # The same choice made by hand: supervision_2 is the plain fusion of the 2.5x candidate.
    region = generator.region_proposal.propose(sam, torch.rand(1, 3, S, S), 2.5)[0]
    expected, _ = generator.fusion.fuse([crop], [region], S)
    assert torch.equal(supervision_2, expected)


def test_one_teacher_three_candidate_returns_only_the_fusion_output():
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    (_, expected_2), expected_info = build(TwoTeacherThreeCandidate).generate(image, full)
    generator = build(OneTeacherThreeCandidate)
    supervisions, info = generator.generate(image, full)
    assert generator.SUPERVISIONS == 1
    assert len(supervisions) == 1 and torch.equal(supervisions[0], expected_2)
    assert info == expected_info


def test_one_teacher_sam_returns_only_the_full_image_models_structures():
    probabilities = blob_probabilities(S, [(10, 10, 20, 20)], 3)
    generator = OneTeacherSam(FixedModel(probabilities))
    image = torch.rand(1, 3, S, S)
    supervisions, info = generator.generate(image, torch.rand(1, 3, 2 * S, 3 * S))
    assert generator.SUPERVISIONS == 1 and info == {}
    assert generator.full_model.seen[0] is image and not generator.full_model.training
    assert len(supervisions) == 1 and torch.equal(supervisions[0], structure_probabilities(probabilities))




def test_average_teachers_is_the_mean_of_both_supervisions():
    image, full = torch.rand(1, 3, S, S), torch.rand(1, 3, 2 * S, 3 * S)
    for two, average in ((TwoTeacher, AverageTeachers), (TwoTeacherThreeCandidate, AverageTeachersThreeCandidate)):
        (supervision_1, supervision_2), expected_info = build(two).generate(image, full)
        generator = build(average)
        (supervision,), info = generator.generate(image, full)
        assert generator.SUPERVISIONS == 1 and info == expected_info
        assert torch.allclose(supervision, (structure_probabilities(supervision_1) + supervision_2) / 2)
