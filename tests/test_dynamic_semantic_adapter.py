"""Tests for LGVSC variable-length temporal shape planning."""

import pytest

from sgdjscc_lab.video.dynamic_semantic_adapter import DynamicSemanticAdapter


def test_variable_segments_select_different_latent_dimensions():
    adapter = DynamicSemanticAdapter(temporal_downsample_factor=4, min_model_frames=5)
    short = adapter.plan(5)
    long = adapter.plan(14)
    assert short.model_num_frames == 5
    assert short.latent_temporal_dim == 2
    assert long.model_num_frames == 17
    assert long.latent_temporal_dim == 5
    assert short.latent_temporal_dim != long.latent_temporal_dim
    assert short.parameters_reused is long.parameters_reused is True


def test_alignment_padding_and_bidirectional_mapping_preserve_endpoints():
    plan = DynamicSemanticAdapter().plan(7)
    assert plan.model_num_frames == 9
    assert plan.alignment_padding_frames == 2
    assert plan.map_target_offset(0, bidirectional=True) == 0
    assert plan.map_target_offset(6, bidirectional=True) == 8
    assert plan.map_target_offset(3, bidirectional=True) == 4
    assert plan.map_target_offset(3, bidirectional=False) == 3


def test_invalid_shape_contract_rejected():
    with pytest.raises(ValueError):
        DynamicSemanticAdapter(temporal_downsample_factor=0)
    with pytest.raises(ValueError):
        DynamicSemanticAdapter(temporal_downsample_factor=4, min_model_frames=6)
    with pytest.raises(ValueError):
        DynamicSemanticAdapter().plan(0)
