"""What the model sees, and which of its weights are trained."""

import torch
from second_look.model import Lora, SecondLook
from second_look.recipe import Recipe


def test_pixels_reach_the_tower_from_minus_one_to_one(tiny_tower):
    model = SecondLook(tiny_tower(), "frozen", Recipe())
    pixels = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    seen = model.tower(pixel_values=(pixels / 255 - 0.5) / 0.5).pooler_output
    torch.testing.assert_close(model(pixels), model.head(seen)[:, 0])


def test_lora_starts_as_the_frozen_tower_and_trains_only_its_own_weights(tiny_tower):
    pixels = torch.randint(0, 255, (2, 3, 224, 224), dtype=torch.uint8)
    towers = [
        SecondLook(tiny_tower(Recipe()), arm, Recipe()).tower
        for arm in ("frozen", "lora")
    ]
    frozen, lora = (
        t(pixel_values=pixels.float() / 127.5 - 1).pooler_output for t in towers
    )
    assert torch.equal(frozen, lora)
    assert not [n for n, p in towers[0].named_parameters() if p.requires_grad]
    trained = {n for n, p in towers[1].named_parameters() if p.requires_grad}
    assert len(trained) == 8  # down and up, for four projections in one layer
    assert all(n.endswith(("down", "up")) for n in trained)
    layer = Lora(torch.nn.Linear(3, 2), rank=1, alpha=4)
    torch.nn.init.ones_(layer.up)
    x = torch.ones(1, 3)
    torch.testing.assert_close(
        layer(x) - layer.base(x), 4 * layer.down.sum() * torch.ones(1, 2)
    )
