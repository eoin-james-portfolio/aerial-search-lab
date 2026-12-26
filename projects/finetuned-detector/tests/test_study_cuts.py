"""The cuts of a picture that DINOv2 studies (#443)."""

import pytest
import torch
from finetuned_detector.study_cuts import MEAN, SPREAD, Cuts, region_size, together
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
        assert max(spans) <= region_size(camera, 640) + 8
        assert max(spans) > region_size(camera, 640) / 2


def test_a_batch_lists_every_first_cut_before_every_second():
    def row(k):
        cut = [torch.full((3, 2, 2), 10.0 * k + j) for j in range(8)]
        return cut[:2], cut

    large, small = together([row(1), row(2)])
    assert large[:, 0, 0, 0].tolist() == [10, 20, 11, 21]
    assert small[:4, 0, 0, 0].tolist() == [10, 20, 11, 21]
    assert len(small) == 16


@pytest.mark.parametrize(
    ("camera", "width", "size"),
    [
        ("rgb", 640, 320),
        ("rgb", 1920, 320),
        ("rgb", 3840, 320),
        ("rgb", 4096, 320),
        ("rgb", 5472, 640),
        ("thermal", 640, 160),
        ("thermal", 1280, 320),
    ],
)
def test_the_region_grows_with_pictures_that_show_people_larger(camera, width, size):
    assert region_size(camera, width) == size


@pytest.mark.parametrize("camera", ["rgb", "thermal"])
def test_a_cut_with_no_changes_is_the_picture_as_the_detector_gets_it(tmp_path, camera):
    """One flat colour stays that colour through cutting: channels, scale, norms."""
    flat = torch.tensor([200, 100, 50], dtype=torch.uint8).view(3, 1, 1)
    write_png(flat.expand(3, 512, 640).contiguous(), str(tmp_path / "flat.png"))
    cuts = Cuts([tmp_path / "flat.png"], camera)
    cuts.colours = v2.Compose([v2.Identity()])
    wanted = [
        (c / 255 - m) / s for c, m, s in zip((200, 100, 50), MEAN, SPREAD, strict=True)
    ]
    for cut in [c for kind in cuts[0] for c in kind]:
        assert cut.mean((1, 2)).tolist() == pytest.approx(wanted, abs=0.02)


@pytest.mark.parametrize("camera", ["rgb", "thermal"])
def test_warm_stays_brighter_than_cold(camera):
    cuts = Cuts([], camera)
    torch.manual_seed(0)
    region = torch.full((3, 64, 64), 60, dtype=torch.uint8)
    region[:, :32] = 180
    for _ in range(40):
        changed = cuts.colours(region).float()
        assert changed[:, :32].mean() > changed[:, 32:].mean() + 20


def test_the_first_large_cut_is_always_blurred(picture, monkeypatch):
    cuts = Cuts([picture], "rgb")
    asked = []
    real = cuts.cut
    monkeypatch.setattr(cuts, "cut", lambda *a: asked.append((a[1], a[3])) or real(*a))
    blurred = []
    blur = cuts.blur
    cuts.blur = lambda x: blurred.append(x.shape[-1]) or blur(x)  # ty: ignore[invalid-assignment]
    large, _ = cuts[0]
    assert asked == [(224, 1.0), (224, 0.1)] + [(98, 0.5)] * 8
    assert blurred[0] == 224
    assert len(large) == 2


def test_the_region_is_taken_by_the_size_of_the_picture_itself(tmp_path, monkeypatch):
    write_png(torch.zeros(3, 1024, 1280, dtype=torch.uint8), str(tmp_path / "wide.png"))
    cuts = Cuts([tmp_path / "wide.png"], "thermal")
    regions = []
    real = cuts.cut
    monkeypatch.setattr(
        cuts, "cut", lambda *a: regions.append(tuple(a[0].shape[1:])) or real(*a)
    )
    cuts[0]
    assert set(regions) == {(320, 320)}


def test_heat_is_brightened_or_dimmed_by_a_fifth_at_most():
    torch.manual_seed(0)
    cuts = Cuts([], "thermal")
    flat = torch.full((3, 32, 32), 128, dtype=torch.uint8)
    levels = [float(cuts.colours(flat).float().mean()) for _ in range(80)]
    assert 101 <= min(levels) < 115
    assert 141 < max(levels) <= 155
