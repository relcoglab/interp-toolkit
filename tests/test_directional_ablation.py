import pytest
import torch

from src.interp_toolkit import directional_ablation_hook_fn


def test_ablation_normalizes_direction():
    activation = torch.tensor([[[3.0, 4.0], [1.0, 2.0]]])
    direction = torch.tensor([2.0, 0.0])

    result = directional_ablation_hook_fn(activation, direction, coefficient=0.5)

    torch.testing.assert_close(result, torch.tensor([[[1.5, 4.0], [0.5, 2.0]]]))
    torch.testing.assert_close(direction, torch.tensor([2.0, 0.0]))


def test_ablation_rejects_zero_direction():
    with pytest.raises(ValueError, match="direction must be nonzero"):
        directional_ablation_hook_fn(torch.tensor([1.0, 2.0]), torch.zeros(2), 1.0)
