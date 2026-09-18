"""Variable-length temporal shape planning for LGVSC-style decoding.

LGVSC's Dynamic Semantic Adapter (DSA) changes the temporal latent dimension
to match each semantic segment while reusing the world-model parameters.  A
video VAE normally accepts only temporally aligned frame counts (Wan, for
example, uses ``1 + 4k`` frames).  This module makes that adaptation explicit,
validated and serialisable instead of hiding it in backend-specific rounding.

The adapter is a *shape adapter*, not a claim of a newly trained neural block:
it selects the smallest valid model/latent temporal dimensions for every
segment and records any alignment padding and target-frame mapping.  Model
parameters are deliberately reused across all plans, matching the architectural
role described for DSA in LGVSC.  Quality still has to be established by an
actual trained-backbone evaluation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional


DSA_PLAN_SCHEMA = "lgvsc_dynamic_semantic_adapter_v1"


@dataclass(frozen=True)
class DynamicSemanticAdapterPlan:
    """One segment-specific temporal shape plan."""

    segment_frames: int
    model_num_frames: int
    latent_temporal_dim: int
    temporal_downsample_factor: int
    min_model_frames: int
    alignment_padding_frames: int
    parameters_reused: bool = True
    schema: str = DSA_PLAN_SCHEMA

    def map_target_offset(self, offset: int, *, bidirectional: bool) -> int:
        """Map a source-segment offset onto the aligned generated clip.

        Bidirectional generation must keep the transmitted terminal keyframe at
        the generated clip's final position, so offsets are rescaled over the
        complete aligned clip.  Start-only generation preserves absolute
        offsets; any alignment-only tail remains unused.
        """

        offset = int(offset)
        if not 0 <= offset < self.segment_frames:
            raise ValueError(
                f"target offset {offset} is outside a {self.segment_frames}-frame segment"
            )
        if bidirectional and self.segment_frames > 1:
            fraction = offset / (self.segment_frames - 1)
            return int(round(fraction * (self.model_num_frames - 1)))
        return min(offset, self.model_num_frames - 1)

    def to_dict(self) -> Dict:
        value = asdict(self)
        value["mapping_policy"] = {
            "start_only": "absolute_offset",
            "bidirectional": "endpoint_preserving_rescale",
        }
        return value


class DynamicSemanticAdapter:
    """Plan variable temporal dimensions without changing model parameters.

    Parameters
    ----------
    temporal_downsample_factor:
        Temporal compression factor of the video VAE. Wan uses four.
    min_model_frames:
        Smallest frame count accepted by the generation backend. It must obey
        ``(min_model_frames - 1) % temporal_downsample_factor == 0``.
    """

    def __init__(self, temporal_downsample_factor: int = 4, min_model_frames: int = 5) -> None:
        factor = int(temporal_downsample_factor)
        minimum = int(min_model_frames)
        if factor < 1:
            raise ValueError("temporal_downsample_factor must be >= 1")
        if minimum < 1:
            raise ValueError("min_model_frames must be >= 1")
        if (minimum - 1) % factor != 0:
            raise ValueError(
                "min_model_frames must satisfy (min_model_frames - 1) % "
                "temporal_downsample_factor == 0"
            )
        self.temporal_downsample_factor = factor
        self.min_model_frames = minimum

    def plan(self, segment_frames: int) -> DynamicSemanticAdapterPlan:
        segment_frames = int(segment_frames)
        if segment_frames < 1:
            raise ValueError("segment_frames must be >= 1")

        factor = self.temporal_downsample_factor
        source_latent_dim = 1 + math.ceil((segment_frames - 1) / factor)
        minimum_latent_dim = 1 + ((self.min_model_frames - 1) // factor)
        latent_dim = max(source_latent_dim, minimum_latent_dim)
        model_num_frames = 1 + (latent_dim - 1) * factor
        return DynamicSemanticAdapterPlan(
            segment_frames=segment_frames,
            model_num_frames=model_num_frames,
            latent_temporal_dim=latent_dim,
            temporal_downsample_factor=factor,
            min_model_frames=self.min_model_frames,
            alignment_padding_frames=model_num_frames - segment_frames,
        )


def build_dynamic_semantic_adapter(config: Optional[Dict]) -> DynamicSemanticAdapter:
    """Build an adapter from a JSON/OmegaConf-compatible plain mapping."""

    config = dict(config or {})
    return DynamicSemanticAdapter(
        temporal_downsample_factor=int(config.get("temporal_downsample_factor", 4)),
        min_model_frames=int(config.get("min_model_frames", 5)),
    )
