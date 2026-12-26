"""The cuts of a picture that DINOv2 studies (#443)."""

import pytest
import torch
from finetuned_detector.study_cuts import MEAN, REGION, SPREAD, Cuts, together
from torchvision.io import write_png
from torchvision.transforms import v2


@pytest.fixture
def picture(tmp_path):
    """640 x 512, where red is the column and green the row, each divided by 4."""
    rows, columns = torch.meshgrid(torch.arange(512), torch.arange(640), indexing="ij")
    image = torch.stack([columns // 4, rows // 4, torch.zeros_like(rows)])
    path = tmp_path / "picture.png"
    write_png(image.to(torch.uint8), str(path))
    return path


@pytest.mark.parametrize("camera", ["rgb", "thermal"])
def test_all_cuts_come_from_one_region_at_the_detectors_scale(picture, camera):
    torch.manual_seed(0)
    cuts = Cuts([picture], camera)
    cuts.colours = v2.Compose([v2.Identity()])
    for _ in range(20):
        large, small = cuts[0]
        assert [c.shape[-1] for c in large + small] == [224] * 2 + [98] * 8
        spans = []
        for channel in (0, 1):
            values = [
                c[channel] * SPREAD[channel] + MEAN[channel] for c in large + small
            ]
            low = min(float(v.min()) for v in values) * 255 * 4
            high = max(float(v.max()) for v in values) * 255 * 4
            spans.append(high - low)
        assert max(spans) <= REGION[camera] + 8
        assert max(spans) > REGION[camera] / 2


def test_a_batch_lists_every_first_cut_before_every_second():
    def row(k):
        cut = [torch.full((3, 2, 2), 10.0 * k + j) for j in range(8)]
        return cut[:2], cut

    large, small = together([row(1), row(2)])
    assert large[:, 0, 0, 0].tolist() == [10, 20, 11, 21]
    assert small[:4, 0, 0, 0].tolist() == [10, 20, 11, 21]
    assert len(small) == 16
