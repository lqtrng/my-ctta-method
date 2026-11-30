"""SupervisionGenerator interface: an image -> the supervisions the Learning trains on.

A SupervisionGenerator owns everything before the supervisions exist: the frozen teacher models
and the strategies that combine them (steps [2] to [5] of ARCHITECTURE.md).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F

from adaptation.fusion import Fusion, MostForeground
from adaptation.region_proposal import PerRegionSquare, RegionProposal
from core.problem import structure_probabilities
from modeling.models import Model


class SupervisionGenerator(ABC):
    SUPERVISIONS: int  # how many supervisions generate returns; picks Adapting's default Learning

    @abstractmethod
    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        """image: (1, 3, S, S); full: (1, 3, H, W), the same image at original resolution.
        Returns (supervisions, each (1, C, S, S) class or (1, K, S, S) nested structure
        probabilities; info: what this generation did, for the evaluator)."""


class CropTeachers(SupervisionGenerator):
    """Shared by OneTeacher and TwoTeacher: a frozen full-image model gives supervision_1; the
    region proposal cuts crops from the full-resolution image around it, a frozen crop model
    predicts each crop and the fusion pastes them back into supervision_2."""

    def __init__(self, full_model: Model, crop_model: Model, region_proposal: RegionProposal | None = None,
                 fusion: Fusion | None = None) -> None:
        self.full_model = full_model.requires_grad_(False).eval()
        self.crop_model = crop_model.requires_grad_(False).eval()
        self.region_proposal = region_proposal or PerRegionSquare()
        self.fusion = fusion or MostForeground()

    @torch.no_grad()
    def teach(self, image: torch.Tensor, full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """(supervision_1: class probabilities, supervision_2: nested structure probabilities, crop count)."""
        supervision_1 = self.full_model(image)                                   # [2]
        regions = self.region_proposal.propose(supervision_1, full)              # [3]
        predictions = [self.crop_model(region.crop) for region in regions]       # [4]
        supervision_2, _ = self.fusion.fuse(predictions, regions, image.shape[-1])  # [5]
        return supervision_1, supervision_2, len(regions)


class TwoTeacher(CropTeachers):
    """Crop-Teach's supervision: (supervision_1 from the full-image model, supervision_2 from the fusion)."""

    SUPERVISIONS = 2

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        supervision_1, supervision_2, crops = self.teach(image, full)
        return (supervision_1, supervision_2), {"crops": crops}


class OneTeacher(CropTeachers):
    """The fusion's output only: the full-image model just places the crops."""

    SUPERVISIONS = 1

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        _, supervision_2, crops = self.teach(image, full)
        return (supervision_2,), {"crops": crops}


class TwoTeacherThreeCandidate(TwoTeacher):
    """TwoTeacher, but each region is cut at three box scales (1.5x, 2x, 2.5x its extent). The crop
    model predicts all three; per region, only the candidate with the highest consensus with the
    full-image model is kept, and the fusion merges the kept ones into supervision_2, as in TwoTeacher.

    Consensus of a candidate: its prediction pasted alone into the S frame (as the fusion does, so
    background outside its box), thresholded at 0.5, Dice with the full-image model's mask per
    structure, averaged over structures. Both are compared inside the union of the three boxes only,
    so the other regions do not count. Ties go to the smaller box.
    Returns {"crops": regions, "scale": the mean chosen scale} as info."""

    SCALES = (1.5, 2.0, 2.5)
    THRESHOLD = 0.5

    @torch.no_grad()
    def teach(self, image: torch.Tensor, full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        supervision_1, supervision_2, _, crops = self.teach_with_scales(image, full)
        return supervision_1, supervision_2, crops

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        supervision_1, supervision_2, scales, crops = self.teach_with_scales(image, full)
        return (supervision_1, supervision_2), {"crops": crops, "scale": sum(scales) / len(scales)}

    @torch.no_grad()
    def teach_with_scales(self, image: torch.Tensor, full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[float], int]:
        size = image.shape[-1]
        supervision_1 = self.full_model(image)                                                  # [2]
        sam_mask = structure_probabilities(supervision_1) > self.THRESHOLD
        per_scale = [self.region_proposal.propose(supervision_1, full, scale) for scale in self.SCALES]  # [3]
        chosen, predictions, scales = [], [], []
        for candidates in zip(*per_scale, strict=True):                                       # one region
            window = torch.zeros(size, size, dtype=torch.bool, device=sam_mask.device)
            for candidate in candidates:
                top, left, height, width = candidate.box
                window[top: top + height, left: left + width] = True
            outputs = [self.crop_model(candidate.crop) for candidate in candidates]           # [4]
            agreements = [self.consensus(self.fusion.fuse([output], [candidate], size)[0] > self.THRESHOLD,
                                         sam_mask, window)
                          for output, candidate in zip(outputs, candidates)]
            best = max(range(len(candidates)), key=lambda index: (agreements[index], -index))
            chosen.append(candidates[best]); predictions.append(outputs[best]); scales.append(self.SCALES[best])
        supervision_2, _ = self.fusion.fuse(predictions, chosen, size)                         # [5]
        return supervision_1, supervision_2, scales, len(chosen)

    @staticmethod
    def consensus(crop_mask: torch.Tensor, sam_mask: torch.Tensor, window: torch.Tensor) -> float:
        """Dice of two (1, K, S, S) masks inside window (S, S), averaged over the K structures."""
        crop_mask, sam_mask = crop_mask[0][:, window].float(), sam_mask[0][:, window].float()
        intersection = (crop_mask * sam_mask).sum(1)
        return float(((2.0 * intersection + 1e-6) / (crop_mask.sum(1) + sam_mask.sum(1) + 1e-6)).mean())


class OneTeacherThreeCandidate(TwoTeacherThreeCandidate):
    """TwoTeacherThreeCandidate's fusion output only, as OneTeacher is TwoTeacher's: the full-image
    model places the crops and picks each region's candidate, but is not a supervision itself."""

    SUPERVISIONS = 1

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        (_, supervision_2), info = super().generate(image, full)
        return (supervision_2,), info


class OneTeacherSam(SupervisionGenerator):
    """The full-image model's (SAM head's) output only, no crop model: (structure_probabilities(sup1),),
    the nested structure probabilities a one-supervision Learning takes."""

    SUPERVISIONS = 1

    def __init__(self, full_model: Model) -> None:
        self.full_model = full_model.requires_grad_(False).eval()

    @torch.no_grad()
    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        return (structure_probabilities(self.full_model(image)),), {}






class AverageTeachers(TwoTeacher):
    """One supervision: the mean of the two teachers' nested structure probabilities,
    (structure_probabilities(supervision_1) + supervision_2) / 2. Outside every crop box the crop
    teacher is ~0, so a pixel there is foreground only if the full-image model is near-certain.

    Why: the full-image model (SAM features, stretched S x S view) and the crop teacher (native
    resolution, local view) fail on different images: their per-image DSC correlate at only
    0.47 to 0.59 on OD/OC, and the mean beat both teachers on half the images (sources A, E)."""

    SUPERVISIONS = 1

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        (supervision_1, supervision_2), info = super().generate(image, full)
        return ((structure_probabilities(supervision_1) + supervision_2) / 2,), info


class AverageTeachersThreeCandidate(TwoTeacherThreeCandidate):
    """AverageTeachers with TwoTeacherThreeCandidate's crop teacher (best of three box scales)."""

    SUPERVISIONS = 1

    def generate(self, image: torch.Tensor, full: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], dict]:
        (supervision_1, supervision_2), info = super().generate(image, full)
        return ((structure_probabilities(supervision_1) + supervision_2) / 2,), info
