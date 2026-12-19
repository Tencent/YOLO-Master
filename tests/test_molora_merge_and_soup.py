"""Unit tests for lossless MoLoRA checkpoint merging, MobileCLIP2-S4 WiSE-FT/Soup, and Ultra-v7 joint manifest."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.build_super18k_openground_joint import build_joint_manifest
from scripts.merge_molora_checkpoint import has_molora_keys, merge_molora_checkpoint, merge_molora_state_dict
from scripts.wise_ft_soup import soup_state_dicts
from ultralytics.nn.peft.molora import MoLoRAConfig, get_peft_molora_model


class _MiniFastViTStub(nn.Module):
    """Tiny Conv2d+Linear stub mimicking MobileCLIP2Backbone Stage 3-4 FFN structure."""

    def __init__(self) -> None:
        super().__init__()
        self.stem_0 = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
        self.stages_2 = nn.Module()
        self.stages_2.mlp = nn.Module()
        self.stages_2.mlp.fc1 = nn.Conv2d(8, 16, 1, bias=True)
        self.stages_2.mlp.fc2 = nn.Conv2d(16, 8, 1, bias=True)
        self.proj = nn.Linear(8, 8, bias=True)


def _make_molora_stub(seed: int = 0) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    mod = _MiniFastViTStub()
    cfg = MoLoRAConfig(
        r=4,
        alpha=8,
        num_experts=4,
        top_k=2,
        router_type="linear",
        target_modules=["stages_2.mlp.fc1", "stages_2.mlp.fc2", "proj"],
        use_rslora=True,
    )
    get_peft_molora_model(mod, cfg)
    # Populate non-zero lora_B and non-uniform _usage_ema so merge math is genuinely exercised
    for m in mod.modules():
        if hasattr(m, "experts") and hasattr(m, "_usage_ema"):
            for e in m.experts:
                nn.init.normal_(e.lora_B.weight, std=0.05)
            m._usage_ema.copy_(torch.tensor([0.45, 0.30, 0.15, 0.10]))
    sd = {k: v.clone() for k, v in mod.state_dict().items()}
    return mod, sd


@pytest.mark.parametrize("mode", ["ema", "uniform"])
def test_merge_molora_state_dict_matches_layer_merge_weights(mode: str) -> None:
    """State-dict merge must match ``MoLoRALayer.merge_weights(mode=...)`` bit-for-bit within float tolerance."""
    mod, raw_sd = _make_molora_stub(seed=42)
    assert has_molora_keys(raw_sd)

    merged_sd, stats = merge_molora_state_dict(raw_sd, mode=mode, alpha_mult=2.0, use_rslora=True)
    assert not has_molora_keys(merged_sd)
    assert stats["layers_merged"] == 3
    assert stats["mean_delta_rel_norm"] > 0.0

    # Compare against in-place MoLoRALayer.merge_weights on the actual module
    for m in mod.modules():
        if hasattr(m, "merge_weights"):
            m.merge_weights(mode=mode)

    plain = _MiniFastViTStub()
    missing, unexpected = plain.load_state_dict(merged_sd, strict=True)
    assert not missing and not unexpected

    torch.testing.assert_close(plain.stages_2.mlp.fc1.weight, mod.stages_2.mlp.fc1.base_layer.weight, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(plain.stages_2.mlp.fc2.weight, mod.stages_2.mlp.fc2.base_layer.weight, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(plain.proj.weight, mod.proj.base_layer.weight, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(plain.stages_2.mlp.fc1.bias, mod.stages_2.mlp.fc1.base_layer.bias)


def test_merge_molora_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Checkpoint merger folds both ema and model branches, drops criterion.*, and updates args."""
    _, raw_sd = _make_molora_stub(seed=7)
    raw_sd["criterion.dummy"] = torch.ones(2)
    in_pt = tmp_path / "molora.pt"
    out_pt = tmp_path / "plain.pt"
    torch.save({"epoch": 6, "ema": raw_sd, "model": raw_sd, "args": {"backbone_molora": True}}, in_pt)

    meta = merge_molora_checkpoint(in_pt, out_pt, mode="ema")
    assert meta["branches"]["ema"]["layers_merged"] == 3
    assert meta["branches"]["model"]["layers_merged"] == 3

    loaded = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert loaded["epoch"] == 6
    assert loaded["args"]["backbone_molora"] is False
    assert not has_molora_keys(loaded["ema"])
    assert "criterion.dummy" not in loaded["ema"]


def test_wise_ft_soup_heterogeneous_molora_and_s4_key_remap() -> None:
    """Model Soup auto-merges mixed MoLoRA+plain ckpts and remaps MobileCLIP2-S4 stem./stages. keys."""
    _, molora_sd = _make_molora_stub(seed=1)
    prefixed_molora = {f"model.0.backbone.{k}": v for k, v in molora_sd.items()}
    prefixed_molora["model.23.prototypes"] = torch.randn(9318, 8)

    plain_mod = _MiniFastViTStub()
    prefixed_plain = {f"model.0.backbone.{k}": v for k, v in plain_mod.state_dict().items()}
    prefixed_plain["model.23.prototypes"] = torch.randn(18126, 8)

    anchor_sd = {
        "visual.trunk.stem.0.0.weight": torch.ones_like(plain_mod.stem_0[0].weight) * 2.0,
        "visual.trunk.stages.2.mlp.fc1.weight": torch.ones_like(plain_mod.stages_2.mlp.fc1.weight) * 3.0,
    }

    merged, stats = soup_state_dicts(
        [prefixed_molora, prefixed_plain],
        [0.4, 0.6],
        merge_molora="auto",
        anchor_sd=anchor_sd,
        anchor_alpha=0.2,
    )
    assert not has_molora_keys(merged)
    assert stats["molora_merged_layers"] == [3, 0]
    assert stats["backbone_wise_ft_tensors"] == 2
    assert "model.23.prototypes" in stats["skipped_float_keys"]

    # Also verify direct .base_layer. matching when merge_molora="never"
    _, stats_unmerged = soup_state_dicts(
        [prefixed_molora],
        [1.0],
        merge_molora="never",
        anchor_sd=anchor_sd,
        anchor_alpha=0.2,
    )
    assert stats_unmerged["backbone_wise_ft_tensors"] == 2


def test_build_super18k_openground_joint_dedup_and_purity(tmp_path: Path) -> None:
    """Joint manifest drops overlapping O365/OI entries from Super18K and blocks COCO/LVIS leakage."""
    og_txt = tmp_path / "openground.txt"
    og_txt.write_text(
        "/data/openground/images/00/oi_img1.jpg\n/data/openground/images/01/obj365_001.jpg\n",
        encoding="utf-8",
    )
    s18_txt = tmp_path / "super18k.txt"
    s18_txt.write_text(
        "/data/o365_v1/images/obj365_001.jpg\n"
        "/data/openimages_v7/images/oi_img1.jpg\n"
        "/data/goldg/flickr_001.jpg\n"
        "/data/v3det/v3det_001.jpg\n"
        "/data/egoobjects/ego_001.jpg\n",
        encoding="utf-8",
    )
    proto_pt = tmp_path / "proto.pt"
    torch.save({"names": ["person", "dog"], "embeddings": torch.randn(2, 512)}, proto_pt)

    yaml_path, stats = build_joint_manifest(og_txt, s18_txt, proto_pt, tmp_path / "out")
    assert yaml_path.exists()
    assert stats["openground_entries"] == 2
    assert stats["dropped_overlap_o365"] == 1
    assert stats["dropped_overlap_openimages"] == 1
    assert stats["kept_goldg"] == 1
    assert stats["kept_v3det"] == 1
    assert stats["kept_ego"] == 1
    assert stats["total_entries"] == 5

    # Purity check: injecting a coco2017 path must fail loudly
    s18_bad = tmp_path / "super18k_bad.txt"
    s18_bad.write_text("/data/coco2017/val2017/000001.jpg\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Zero-shot purity violation"):
        build_joint_manifest(og_txt, s18_bad, proto_pt, tmp_path / "out_bad")
