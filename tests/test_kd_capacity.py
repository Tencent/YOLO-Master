"""Check frozen teacher caching and scope isolation on an actual sparse block."""

import pytest
import torch

from scripts.compare_kd_capacity import GROUPS, cache_features, fit
from ultralytics.nn.modules.moe.modules import ES_MOE


@pytest.mark.parametrize("arm", GROUPS)
def test_parameter_scope_and_cache(arm):
    torch.manual_seed(42)
    block = ES_MOE(16, num_experts=3, top_k=None).eval()
    original = {k: v.clone() for k, v in block.state_dict().items()}
    images = torch.randint(256, (4, 16, 8, 8), dtype=torch.uint8)
    inputs, targets = cache_features(block, block, [{"img": images[:2]}, {"img": images[2:]}], "cpu")
    torch.testing.assert_close(inputs, images.float() / 255)
    torch.testing.assert_close(targets, block(inputs))
    assert not targets.requires_grad
    student, stats = fit(block, inputs, targets, [torch.arange(4)], arm, 2)
    assert stats["routing"]["sample_expert_pairs"].count(4) <= 2
    assert sum(stats["routing"]["sample_expert_pairs"]) == 8
    assert all(torch.equal(v, original[k]) for k, v in block.state_dict().items())
    for key, value in student.state_dict().items():
        if (
            key.startswith("norm.")
            or (key.startswith("routing.") and arm == "experts")
            or (key.startswith("experts.") and arm == "router")
        ):
            assert torch.equal(value, original[key])
    assert any(not torch.equal(v, original[k]) for k, v in student.state_dict().items())
