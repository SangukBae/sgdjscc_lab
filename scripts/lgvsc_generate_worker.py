#!/usr/bin/env python
"""scripts/lgvsc_generate_worker.py – Out-of-process segment generation worker
(ETRI 후속 1단계 step 1B).

Scope note (read before touching this file)
--------------------------------------------
1A (``src/sgdjscc_lab/video/video_generator.py``) built the Rx-legal
GOP/segment-level generation *contract* (``SegmentGenerationRequest`` /
``SegmentGenerationResult`` / ``generate_segment()``) with mock in-process
backends only. 1B's job is to let a **real** video generation model (Open-Sora,
Wan, Stable Video Diffusion via ``diffusers``, or anything else) sit behind
that contract — without ever installing that model's (large, version-fragile)
dependencies into the ``ptest`` conda environment this repo's tests run in.

The split is: ``sgdjscc_lab.video.video_generator.ExternalSegmentWorkerGenerator``
(runs in ``ptest``, imports only stdlib + torch/torchvision/PIL, all of which
``ptest`` already has) launches *this* script as a **subprocess in a different
Python interpreter** (e.g. a separate ``lgvsc_gen`` conda env with
``diffusers``/``torch``/model weights installed) and exchanges data with it
purely through files: a JSON *manifest* + PNG keyframe images in, PNG frame
images + a JSON *result* (or *error*) out. Neither side needs to import the
other's package — this script does not import ``sgdjscc_lab`` at all, and can
be copied into (or referenced from) a completely separate environment.

Only the ``mock`` backend below is exercised by this repo's own ``ptest``
suite (no model weights, no GPU, no network — just PIL + numpy). The ``svd``
and ``wan`` backends are **reference wiring** for real diffusers pipelines —
see docs/lgvsc_1b_worker_readiness.md for exactly what has and hasn't been
verified against real weights/GPU in this repo before using either for a real
evaluation run:

- ``svd`` — ``diffusers.StableVideoDiffusionPipeline``. Image-only
  conditioning; the standard SVD pipeline has no text-prompt or second-image
  input, so captions/side-info/end-keyframe are accepted by the manifest but
  not used.
- ``wan`` — ``diffusers.WanImageToVideoPipeline`` (Wan2.1/2.2 image-to-video).
  The closer match to LGVSC's segment-decoder contract: genuinely conditions
  on the start keyframe (``image``), the end keyframe when present
  (``last_image`` — real bidirectional conditioning), and the caption
  (``prompt`` — real text conditioning). Versioned receiver-ledger state and
  legacy semantic-delta/motion ``side_infos`` are converted into deterministic
  positive/negative text conditioning; this is an explicit prompt bridge, not
  a learned optical-flow or latent adapter. Bidirectional (``last_image``)
  conditioning requires a Wan
  first-last-frame (FLF2V) checkpoint, NOT the plain start-only I2V
  checkpoint — see ``run_wan_backend``'s docstring and
  ``extra_json.bidirectional_model_id`` for how this script picks the right
  one per segment.

The ``callable`` backend is the recommended extension point for an actual
Open-Sora integration (or a Wan variant needing the experimental "modular
pipeline" API): point it at your own adapter function (see "callable backend
contract" below) written against whatever exact package version you install —
this script deliberately does not guess Open-Sora's API, since it isn't
installed anywhere in this repo and its API is not stable enough to hard-code
confidently.

IPC contract
------------
**Manifest (in, JSON)** — written by ``ExternalSegmentWorkerGenerator``,
mirrors ``SegmentGenerationRequest`` minus its tensors (which become PNG files
alongside the manifest, referenced by filename)::

    {
      "segment_id": int,
      "start_frame_index": int, "end_frame_index": int, "segment_length": int,
      "target_indices": [int, ...],
      "start_keyframe_index": int, "end_keyframe_index": int | null,
      "start_keyframe_image": "start_keyframe.png",
      "end_keyframe_image": "end_keyframe.png" | null,
      "fps": float | null,
      "captions": [str | null, ...],       # aligned with target_indices
      "packets": [dict | null, ...],       # aligned with target_indices
      "side_infos": [dict | null, ...],    # aligned with target_indices
      "run_config": {                      # PROVENANCE ONLY — CLI flags win when both are given
        "seed": int | null, "model_id": str | null, "device": str | null,
        "dtype": str | null, "height": int | null, "width": int | null
      }
    }

All pixel evidence is Rx-legal by construction: only reconstructed keyframes
(never the un-transmitted original target frame — ``SegmentGenerationRequest``
has no such field to leak in the first place; see
``video/video_generator.py``'s module docstring).

**Result (out, JSON, on success)** — ``<output-dir>/result.json``::

    {
      "status": "ok", "segment_id": int, "backend": "mock"|"svd"|"wan"|"callable",
      "model_id": str | null, "device": str, "seed": int | null,
      "duration_sec": float, "target_indices": [int, ...],
      "frames": {"<index>": "frame_00001.png", ...},     # relative to output-dir
      "metadata": {"<index>": {...GenerationMetadata-shaped dict...}, ...}
    }

**Error (out, JSON, on failure)** — ``<output-dir>/error.json``, and the
process exits non-zero::

    {"status": "error", "error_type": str, "message": str, "traceback": str}

``main()`` always writes exactly one of these two files before returning,
even when a backend raises — a caller (``ExternalSegmentWorkerGenerator``)
that sees a non-zero exit code with no ``error.json`` at all knows the worker
crashed too hard to self-report (segfault, OOM-killed, etc.) and should surface
the raw exit code + captured stdout/stderr instead.

callable backend contract
--------------------------
``--backend callable --backend-entrypoint "your.module:generate_segment"``
dynamically imports ``your.module`` (in *this* process — i.e. in whatever
environment ``python scripts/lgvsc_generate_worker.py`` is actually running
under) and calls::

    def generate_segment(manifest: dict, manifest_dir: pathlib.Path,
                          args: argparse.Namespace) -> dict:
        \"\"\"Return {"frames": {target_index: PIL.Image.Image | HWC numpy array
        in [0, 1] or [0, 255], ...}, "metadata": {target_index: dict, ...}}.
        Every target_index in manifest["target_indices"] must be a key in both.
        \"\"\"

This is the intended plug-in point for a real Open-Sora/Wan backend: write a
small adapter module in the environment that has that package installed,
implementing exactly this function, and pass its dotted path here. See
``scripts/lgvsc_example_callable_backend.py`` for a documented
template (also runnable as a smoke test via ``--backend callable`` — it just
falls back to the same deterministic blend as ``mock``, to prove the IPC path
works end-to-end without any real model).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Optional

# The worker normally runs from a separate model environment. Make the repo's
# dependency-light shape adapter importable even when the package has not been
# installed into that environment yet.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))


class WorkerBackendUnavailableError(RuntimeError):
    """Raised when a backend's dependency/weights/entrypoint cannot be used —
    always caught by ``main()`` and reported via ``error.json`` with a
    human-readable message, never left as a bare traceback with no context.
    """


SAVER_RECEIVER_CONDITION_SCHEMA = "saver_receiver_condition_v1"


def resolve_saver_receiver_condition(side_infos) -> dict:
    """Validate one segment-wide receiver condition, ignoring legacy extras.

    A Wan segment is generated in one pipeline call, so multiple different
    state snapshots cannot be represented faithfully. Such a manifest fails
    rather than silently picking one target's state for every generated frame.
    """

    candidates = [
        value for value in (side_infos or [])
        if isinstance(value, dict) and value.get("schema") == SAVER_RECEIVER_CONDITION_SCHEMA
    ]
    if not candidates:
        return {
            "used": False,
            "positive_prompt": "",
            "negative_prompt": "",
            "snapshot_fingerprint": None,
        }
    fingerprints = {value.get("snapshot_fingerprint") for value in candidates}
    if len(fingerprints) != 1:
        raise ValueError(
            "Wan segment contains multiple SAVER receiver snapshots; split the "
            "segment at state transitions before generation"
        )
    candidate = candidates[0]
    required = {
        "scene_epoch": int,
        "max_version": int,
        "positive_prompt": str,
        "negative_prompt": str,
        "snapshot_fingerprint": str,
    }
    for name, expected_type in required.items():
        if not isinstance(candidate.get(name), expected_type):
            raise ValueError(f"invalid SAVER receiver condition field {name!r}")
    fingerprint = candidate["snapshot_fingerprint"]
    if len(fingerprint) != 64 or any(ch not in "0123456789abcdef" for ch in fingerprint):
        raise ValueError("invalid SAVER receiver snapshot_fingerprint")
    if candidate["scene_epoch"] < 0 or candidate["max_version"] < -1:
        raise ValueError("invalid SAVER receiver epoch/version")
    positive = candidate["positive_prompt"].strip()
    negative = candidate["negative_prompt"].strip()
    if len(positive) > 4096 or len(negative) > 4096:
        raise ValueError("SAVER receiver prompt exceeds the 4096-character limit")
    return {
        "used": bool(positive or negative),
        "positive_prompt": positive,
        "negative_prompt": negative,
        "snapshot_fingerprint": fingerprint,
    }


def _semantic_label(value) -> str:
    """Best-effort compact label for packet object/relation records."""

    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("name", "label", "object", "class", "relation"):
            if value.get(key):
                return str(value[key]).strip()
    return str(value).strip()


def resolve_temporal_side_info_conditioning(side_infos) -> dict:
    """Convert receiver-available temporal deltas into Wan text conditioning.

    Wan's public pipeline has no generic numeric side-information input.  This
    adapter therefore turns receiver-available semantic delta and motion
    summaries into concise positive/negative text that is consumed by Wan's
    text encoder and cross-attention. Unlike the previous path, generic
    ``side_infos`` now affect the actual model call rather than metadata only.
    """

    added, removed, relations = set(), set(), set()
    scene_changed = False
    semantic_magnitudes = []
    motion_scores = []
    consumed_rows = 0

    for raw in side_infos or []:
        if not isinstance(raw, dict):
            continue
        legacy = raw.get("legacy_temporal_side_info", raw)
        if not isinstance(legacy, dict):
            continue
        delta = legacy.get("delta")
        if isinstance(delta, dict):
            for value in delta.get("new_objects") or []:
                label = _semantic_label(value)
                if label:
                    added.add(label)
            for value in delta.get("removed_objects") or []:
                label = _semantic_label(value)
                if label:
                    removed.add(label)
            for value in delta.get("changed_relations") or []:
                label = _semantic_label(value)
                if label:
                    relations.add(label)
            scene_changed = scene_changed or bool(delta.get("scene_changed", False))
            if delta.get("magnitude") is not None:
                semantic_magnitudes.append(float(delta["magnitude"]))
            consumed_rows += 1
        elif isinstance(delta, (int, float)):
            semantic_magnitudes.append(float(delta))
            consumed_rows += 1

        motion = legacy.get("motion")
        if isinstance(motion, dict):
            for key in ("block_max", "block_mean", "residual_energy"):
                if motion.get(key) is not None:
                    motion_scores.append(float(motion[key]))
            consumed_rows += 1
        if legacy.get("motion_score") is not None:
            motion_scores.append(float(legacy["motion_score"]))
            consumed_rows += 1

    positive_parts = []
    negative_parts = []
    if added:
        positive_parts.append("Preserve newly appearing entities: " + ", ".join(sorted(added)))
    if relations:
        positive_parts.append("Preserve changed interactions: " + ", ".join(sorted(relations)))
    if scene_changed:
        positive_parts.append("Render the provided scene transition clearly")
    if semantic_magnitudes:
        magnitude = max(semantic_magnitudes)
        level = "strong" if magnitude >= 0.6 else "moderate" if magnitude >= 0.25 else "subtle"
        positive_parts.append(f"Maintain temporal continuity through {level} semantic change")
    if motion_scores:
        motion = max(motion_scores)
        level = "strong" if motion >= 0.35 else "moderate" if motion >= 0.12 else "subtle"
        positive_parts.append(f"Maintain smooth {level} motion without flicker or position jumps")
    if removed:
        negative_parts.append(
            "Do not retain disappeared entities: " + ", ".join(sorted(removed))
        )

    positive = ". ".join(positive_parts)[:2048]
    negative = ". ".join(negative_parts)[:2048]
    return {
        "schema": "lgvsc_temporal_side_info_text_condition_v1",
        "used": bool(positive or negative),
        "positive_prompt": positive,
        "negative_prompt": negative,
        "consumed_rows": consumed_rows,
        "new_entities": sorted(added),
        "removed_entities": sorted(removed),
        "scene_changed": scene_changed,
        "max_semantic_magnitude": max(semantic_magnitudes) if semantic_magnitudes else None,
        "max_motion_score": max(motion_scores) if motion_scores else None,
    }


def _join_prompts(*values: str) -> str:
    return ". ".join(str(value).strip().rstrip(".") for value in values if str(value or "").strip())


# ── manifest / image IO (PIL + numpy only — no torch here on purpose, see
#    module docstring: this keeps the mock/callable paths runnable in any
#    Python environment that merely has Pillow + numpy installed) ────────────

def load_manifest(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_keyframe_image(path):
    """Return an HWC float32 numpy array in [0, 1]."""
    from PIL import Image
    import numpy as np
    img = Image.open(path).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0


def save_frame_image(image, path) -> None:
    """*image*: a PIL.Image, or an HWC numpy array (float in [0, 1], or uint8
    in [0, 255] — both accepted so a callable backend can return whichever is
    more natural for it)."""
    from PIL import Image
    import numpy as np
    if isinstance(image, Image.Image):
        image.save(path)
        return
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


# ── backends ──────────────────────────────────────────────────────────────────

def run_mock_backend(manifest: dict, manifest_dir: Path, args: argparse.Namespace) -> Dict:
    """Deterministic, dependency-free backend — proves the IPC round-trip
    (manifest → subprocess → result files) works with no model at all. This
    is the ONLY backend this repo's own test suite (``ptest``) exercises.

    Behaviour mirrors ``video/video_generator.py``'s
    ``BidirectionalInterpolationGenerator``/``CopyGenerator`` mocks: linear
    blend of the start/end keyframe images by relative position when an end
    keyframe is given, else a plain copy of the start keyframe. Captions/
    side-info are accepted and reflected in ``used_caption``/``used_side_info``
    metadata but do not affect the pixels (this is a structural stand-in, not
    a claim about generation quality — see the module docstring).
    """
    start_img = load_keyframe_image(manifest_dir / manifest["start_keyframe_image"])
    end_rel = manifest.get("end_keyframe_image")
    end_img = load_keyframe_image(manifest_dir / end_rel) if end_rel else None

    start_idx = int(manifest["start_keyframe_index"])
    end_idx = manifest.get("end_keyframe_index")
    end_idx = int(end_idx) if end_idx is not None else None

    target_indices = [int(i) for i in manifest["target_indices"]]
    n = len(target_indices)
    captions = manifest.get("captions") or [None] * n
    side_infos = manifest.get("side_infos") or [None] * n

    frames: Dict[int, object] = {}
    metadata: Dict[int, Dict] = {}
    bidirectional = end_img is not None and end_idx is not None and end_idx != start_idx
    for i, idx in enumerate(target_indices):
        caption = captions[i] if i < len(captions) else None
        side_info = side_infos[i] if i < len(side_infos) else None
        if bidirectional:
            a = min(max((idx - start_idx) / (end_idx - start_idx), 0.0), 1.0)
            frame = (1.0 - a) * start_img + a * end_img
            conditioning_mode = "bidirectional"
            relative_position = float(a)
        else:
            frame = start_img.copy()
            conditioning_mode = "start_only"
            relative_position = None
        frames[idx] = frame
        metadata[idx] = {
            "backend": "external_segment_worker:mock",
            "conditioning_mode": conditioning_mode,
            "source_keyframe_index": start_idx,
            "end_keyframe_index": end_idx if conditioning_mode == "bidirectional" else None,
            "target_indices": [idx],
            "relative_position": relative_position,
            "used_caption": bool(caption),
            "used_side_info": bool(side_info),
            "mock": True,
            "notes": (
                "external_segment_worker mock backend (ETRI 1B): deterministic "
                "blend of start/end keyframe images, produced via an actual "
                "out-of-process subprocess round-trip; not learned generation. "
                f"seed={args.seed!r} recorded for provenance only (mock output "
                "does not depend on it)."
            ),
        }
    return {"frames": frames, "metadata": metadata}


def run_svd_backend(manifest: dict, manifest_dir: Path, args: argparse.Namespace) -> Dict:
    """Best-effort reference wiring for ``diffusers``'
    ``StableVideoDiffusionPipeline`` — image-to-video, start-keyframe-only
    conditioning (the standard SVD pipeline has no text-prompt or
    second-image input, so captions/side-info/end-keyframe are accepted by
    the manifest but NOT used here).

    NOT verified against real weights/GPU by this repo (no GPU / diffusers
    install in this session) — read docs/lgvsc_1b_worker_readiness.md before
    trusting this path; confirm the exact call shape against your installed
    ``diffusers`` version first. Prefer ``--backend callable`` for a real
    Open-Sora/Wan integration that needs the full contract (captions,
    side-info, bidirectional conditioning).
    """
    try:
        import torch
        from diffusers import StableVideoDiffusionPipeline
        from PIL import Image
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            "backend=svd requires `torch` + `diffusers` (+ `transformers`/"
            "`accelerate`) installed in THIS worker's Python environment — "
            "these must NOT be installed into `ptest`; use a separate conda env "
            "(e.g. `lgvsc_gen`). Install with `pip install diffusers transformers "
            f"accelerate`. Original import error: {exc}"
        ) from exc

    model_id = args.model_id or "stabilityai/stable-video-diffusion-img2vid-xt"
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = dtype_map.get(args.dtype, torch.float16)

    try:
        pipe = StableVideoDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        pipe = pipe.to(args.device)
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            f"Could not load SVD pipeline {model_id!r} onto device {args.device!r}: "
            f"{exc}. Check: (1) Hugging Face auth — `huggingface-cli login` — and "
            "license acceptance for this gated model on huggingface.co; (2) enough "
            "free VRAM for the model + your requested resolution/frame count; "
            "(3) network access to download weights on first use."
        ) from exc

    start_arr = load_keyframe_image(manifest_dir / manifest["start_keyframe_image"])
    start_img = Image.fromarray((start_arr * 255.0).round().astype(np.uint8))
    output_size = start_img.size
    if args.height or args.width:
        h = args.height or start_img.height
        w = args.width or start_img.width
        start_img = start_img.resize((w, h))
    height, width = start_img.height, start_img.width

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=args.device).manual_seed(int(args.seed))

    target_indices = [int(i) for i in manifest["target_indices"]]
    # SVD checkpoints are trained/configured for a clip length (14 for SVD,
    # 25 for SVD-XT). Passing num_frames=1 for a one-target smoke test can fail
    # inside the pipeline's latent/image_latent concatenation. Generate at
    # least the model's native clip length, then map the requested target
    # indices onto the first generated frames below.
    model_num_frames = int(getattr(pipe.unet.config, "num_frames", 14))
    n_frames = max(len(target_indices), model_num_frames)
    try:
        out = pipe(
            start_img,
            height=height,
            width=width,
            num_frames=n_frames,
            num_inference_steps=args.num_inference_steps or 25,
            decode_chunk_size=args.decode_chunk_size or min(8, n_frames),
            generator=generator,
        )
        generated = out.frames[0]  # list[PIL.Image], expected length == n_frames
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            f"SVD pipeline call failed on device {args.device!r} (model={model_id!r}, "
            f"num_frames={n_frames}): {exc}. Common causes: out-of-memory (reduce "
            "--height/--width or num_frames), or a diffusers version whose "
            "StableVideoDiffusionPipeline signature differs from what this script "
            "assumes — check the installed `diffusers` version's own example code."
        ) from exc

    frames, metadata = {}, {}
    for i, idx in enumerate(target_indices):
        frame = generated[min(i, len(generated) - 1)]
        if frame.size != output_size:
            frame = frame.resize(output_size, Image.BICUBIC)
        frames[idx] = frame
        metadata[idx] = {
            "backend": f"external_segment_worker:svd:{model_id}",
            "conditioning_mode": "start_only",
            "source_keyframe_index": int(manifest["start_keyframe_index"]),
            "end_keyframe_index": None,
            "target_indices": [idx],
            "relative_position": None,
            "used_caption": False,
            "used_side_info": False,
            "mock": False,
            "notes": (
                "diffusers StableVideoDiffusionPipeline (image-conditioned only — "
                "no caption/side-info/end-keyframe support in the standard pipeline). "
                f"Generated an internal {n_frames}-frame SVD clip and mapped "
                f"target position {i} to this requested frame. "
                "Reference wiring, NOT verified against real GPU output by this repo "
                "— see docs/lgvsc_1b_worker_readiness.md."
            ),
        }
    return {"frames": frames, "metadata": metadata}


def run_wan_backend(manifest: dict, manifest_dir: Path, args: argparse.Namespace) -> Dict:
    """Reference wiring for ``diffusers``' ``WanImageToVideoPipeline`` (Wan2.1/
    2.2 image-to-video) — the closest off-the-shelf match to LGVSC's
    SKEM+DSA-style segment decoder available via a stable, documented
    diffusers pipeline class (as opposed to Wan2.2's still-experimental
    "modular pipeline" API, which this script deliberately does not use).

    Unlike ``run_svd_backend`` (image-only), Wan's I2V pipeline genuinely
    supports the fuller LGVSC segment contract:

    - ``image`` — the start keyframe (always used, Rx-legal).
    - ``last_image`` — the end keyframe, when the manifest has one
      (``conditioning_mode="bidirectional"``; real bidirectional
      conditioning, not a linear blend — this is what
      ``BidirectionalInterpolationGenerator``/``run_mock_backend`` only
      *simulate*).
    - ``prompt`` — the target frame's caption, when available (real text
      conditioning; ``used_caption`` reflects whether one was actually found
      and passed).

    Versioned ``saver_receiver_condition_v1`` state and generic legacy
    semantic-delta/motion ``side_infos`` are folded into deterministic prompt
    conditioning. This is a prompt-only bridge, not evidence of a learned
    spatial/temporal adapter or of the trainable SM-DiT path on Wan.

    NOT verified against real weights/GPU in every configuration by this
    repo — read docs/lgvsc_1b_worker_readiness.md before trusting this path
    for a real evaluation run. The smallest official Wan I2V checkpoint
    (Wan2.1-I2V-14B-480P) is ~90GB and VRAM-hungry; set
    ``video_generator.worker.extra_json`` to
    ``'{"offload_mode": "sequential"}'`` for a much lower (but much slower)
    VRAM footprint via ``enable_sequential_cpu_offload()``, or
    ``'{"offload_mode": "model"}'`` for the faster ``enable_model_cpu_offload()``.
    On a multi-GPU host, ``device_map="balanced"`` and an optional
    ``max_memory`` mapping load one pipeline across all visible GPUs. Device
    mapping and CPU offload are mutually exclusive placement strategies.

    Checkpoint choice for bidirectional (``last_image``) conditioning
    -------------------------------------------------------------------
    ``WanImageToVideoPipeline``'s ``last_image`` path only works with a
    checkpoint whose ``transformer/config.json`` has ``pos_embed_seq_len``
    set — that value drives a learned positional-embedding parameter
    (``WanImageEmbedding.pos_embed``) that reshapes the two-image (start+end)
    CLIP embedding batch into a single doubled-length sequence so it can be
    concatenated with the (batch-1) text embedding. The default
    ``Wan2.1-I2V-14B-480P`` checkpoint has **no** ``pos_embed_seq_len`` (it
    was only ever trained for single-image start-only conditioning) — asking
    it to use ``last_image`` skips that reshape and crashes downstream in
    ``transformer_wan.py`` with a batch-size-mismatch ``RuntimeError`` on
    ``torch.concat([encoder_hidden_states_image, encoder_hidden_states],
    dim=1)`` (confirmed by direct inspection of the diffusers source, not a
    diffusers version bug). Wan's official **first-last-frame** checkpoint,
    ``Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers``, does ship
    ``pos_embed_seq_len: 514`` and is the correct checkpoint for real
    bidirectional conditioning — but by the same reshape math it can ONLY do
    two-image conditioning (a single-image call reshapes a 257-token
    embedding into a 514-token buffer, which fails), so it cannot serve
    start-only segments (e.g. a video's last GOP, which has no end keyframe).

    Because a manifest's ``end_keyframe_image`` presence is decided per
    segment (by ``TemporalPipeline``, not by this script), a single worker
    invocation may be asked for either start-only or bidirectional
    generation depending on which GOP it's serving. This function therefore
    picks the model per-call: ``args.model_id`` (default
    ``Wan2.1-I2V-14B-480P``) for start-only segments, and
    ``extra_json["bidirectional_model_id"]`` (if set) for segments that do
    have an end keyframe — e.g. ``video_generator.worker.extra_json:
    '{"bidirectional_model_id": "Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers"}'``.
    If a checkpoint is loaded that doesn't match what the segment actually
    needs (missing ``pos_embed_seq_len`` for a bidirectional segment, or
    present for a start-only one), this raises ``WorkerBackendUnavailableError``
    immediately with that exact explanation, instead of letting the cryptic
    downstream tensor-shape error surface.
    """
    try:
        import torch
        from diffusers import WanImageToVideoPipeline
        from PIL import Image
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            "backend=wan requires `torch` + `diffusers` (+ `transformers`/"
            "`accelerate`) installed in THIS worker's Python environment — "
            "these must NOT be installed into `ptest`; use a separate conda env "
            "(e.g. `lgvsc_gen`, or this machine's `semantic-diffusers`). Install "
            "with `pip install diffusers transformers accelerate`. Original "
            f"import error: {exc}"
        ) from exc

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = dtype_map.get(args.dtype, torch.bfloat16)

    extra: Dict = {}
    if args.extra_json:
        try:
            extra = json.loads(args.extra_json)
        except (json.JSONDecodeError, TypeError):
            extra = {}
    offload_mode = extra.get("offload_mode")
    device_map = extra.get("device_map")
    raw_max_memory = extra.get("max_memory")
    bidirectional_model_id = extra.get("bidirectional_model_id")

    if device_map is not None and offload_mode is not None:
        raise WorkerBackendUnavailableError(
            "Wan worker extra_json cannot set both `device_map` and "
            "`offload_mode`; use device_map=balanced for multi-GPU sharding "
            "or offload_mode for single-GPU CPU offload."
        )
    max_memory = None
    if raw_max_memory is not None:
        if device_map is None:
            raise WorkerBackendUnavailableError(
                "Wan worker `max_memory` requires `device_map` in extra_json."
            )
        if not isinstance(raw_max_memory, dict):
            raise WorkerBackendUnavailableError(
                "Wan worker `max_memory` must be a JSON object such as "
                "{\"0\": \"8GiB\", \"1\": \"22GiB\", \"cpu\": \"40GiB\"}."
            )
        # JSON object keys are strings, while Accelerate expects GPU indices
        # as integers and the CPU key as the literal string "cpu".
        max_memory = {
            int(key) if str(key).isdigit() else key: value
            for key, value in raw_max_memory.items()
        }

    start_arr = load_keyframe_image(manifest_dir / manifest["start_keyframe_image"])
    start_img = Image.fromarray((start_arr * 255.0).round().astype(np.uint8))
    output_size = start_img.size

    end_rel = manifest.get("end_keyframe_image")
    end_img = None
    if end_rel:
        end_arr = load_keyframe_image(manifest_dir / end_rel)
        end_img = Image.fromarray((end_arr * 255.0).round().astype(np.uint8))

    # Pick the checkpoint BEFORE loading it: a segment with an end keyframe
    # needs a checkpoint with pos_embed_seq_len (see docstring); one without
    # needs the plain start-only checkpoint. Falls back to args.model_id if
    # no bidirectional_model_id is configured (matches the pre-existing
    # single-model_id behavior for configs that never set it).
    default_model_id = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
    if end_img is not None and bidirectional_model_id:
        model_id = bidirectional_model_id
    else:
        model_id = args.model_id or default_model_id

    try:
        load_kwargs = {"torch_dtype": torch_dtype}
        if device_map is not None:
            load_kwargs["device_map"] = device_map
            if max_memory is not None:
                load_kwargs["max_memory"] = max_memory
        pipe = WanImageToVideoPipeline.from_pretrained(model_id, **load_kwargs)
        if device_map is not None:
            # from_pretrained() has already placed every component according
            # to the map. Calling .to() or enabling offload would discard it.
            pass
        elif offload_mode == "sequential":
            pipe.enable_sequential_cpu_offload(device=args.device)
        elif offload_mode == "model":
            pipe.enable_model_cpu_offload(device=args.device)
        else:
            pipe = pipe.to(args.device)
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            f"Could not load Wan I2V pipeline {model_id!r} onto device "
            f"{args.device!r}: {exc}. Check: (1) enough disk space + network "
            "access to download weights on first use (the smallest official "
            "Wan I2V checkpoint is ~90GB); (2) enough VRAM — set "
            "video_generator.worker.extra_json='{\"offload_mode\": \"sequential\"}' "
            "for a much lower-VRAM (but much slower) CPU-offloaded run, or "
            "use device_map=balanced to shard across visible GPUs; "
            "(3) Hugging Face access if using a gated mirror."
        ) from exc

    pos_embed_seq_len = getattr(pipe.transformer.config, "pos_embed_seq_len", None)
    if end_img is not None and pos_embed_seq_len is None:
        raise WorkerBackendUnavailableError(
            f"Segment has an end keyframe (bidirectional conditioning requested) "
            f"but the loaded checkpoint {model_id!r} has no `pos_embed_seq_len` "
            "in its transformer config — it was only trained for single-image "
            "(start-only) conditioning and will crash inside "
            "transformer_wan.py's image/text embedding concat if used with "
            "`last_image`. Set video_generator.worker.extra_json to include "
            "'\"bidirectional_model_id\": \"Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers\"' "
            "(Wan's official first-last-frame checkpoint, which does have "
            "pos_embed_seq_len) so bidirectional segments load the right model."
        )
    if end_img is None and pos_embed_seq_len is not None:
        raise WorkerBackendUnavailableError(
            f"Segment has NO end keyframe (start-only conditioning requested) "
            f"but the loaded checkpoint {model_id!r} has `pos_embed_seq_len="
            f"{pos_embed_seq_len}` in its transformer config — this checkpoint "
            "(e.g. a Wan FLF2V first-last-frame variant) was trained to require "
            "TWO conditioning images and will fail to reshape a single-image "
            "embedding. Point --model-id / video_generator.worker.model_id at "
            "a plain start-only checkpoint (e.g. Wan-AI/Wan2.1-I2V-14B-480P-"
            "Diffusers) for segments without an end keyframe, and use "
            "extra_json.bidirectional_model_id for the FLF2V checkpoint instead "
            "of setting it as the primary model_id."
        )

    height = args.height or start_img.height
    width = args.width or start_img.width

    target_indices = [int(i) for i in manifest["target_indices"]]
    start_frame_index = int(manifest["start_frame_index"])
    end_frame_index = int(manifest["end_frame_index"])

    captions = manifest.get("captions") or [None] * len(target_indices)
    side_infos = manifest.get("side_infos") or [None] * len(target_indices)
    caption_prompt = next((c for c in captions if c), None)
    used_caption = caption_prompt is not None
    saver_condition = resolve_saver_receiver_condition(side_infos)
    temporal_condition = resolve_temporal_side_info_conditioning(side_infos)
    prompt = _join_prompts(
        caption_prompt,
        temporal_condition["positive_prompt"],
        saver_condition["positive_prompt"],
    )
    negative_prompt = _join_prompts(
        temporal_condition["negative_prompt"], saver_condition["negative_prompt"],
    )
    used_side_info = bool(saver_condition["used"] or temporal_condition["used"])

    conditioning_mode = "start_only"
    end_keyframe_index_raw = manifest.get("end_keyframe_index")
    bidirectional_end = None
    if end_img is not None:
        conditioning_mode = "bidirectional"
        if end_keyframe_index_raw is not None:
            bidirectional_end = int(end_keyframe_index_raw)

    # The generated clip's frame 0 is the start keyframe (segment offset 0).
    # In bidirectional mode, `last_image` conditions the clip's LAST frame to
    # be the end keyframe, so the clip spans exactly
    # [start_frame_index, end_keyframe_index] (inclusive). In start-only mode
    # there is no defined end, so the clip only needs to reach far enough to
    # cover every requested target's offset from the start keyframe.
    span_end = bidirectional_end if bidirectional_end is not None else end_frame_index
    span_end = max([span_end, start_frame_index] + target_indices)
    n_requested = max(span_end - start_frame_index + 1, 1)
    dsa_plan = None
    dsa_cfg = manifest.get("dynamic_semantic_adapter")
    if isinstance(dsa_cfg, dict) and bool(dsa_cfg.get("enabled", False)):
        from sgdjscc_lab.video.dynamic_semantic_adapter import build_dynamic_semantic_adapter

        dsa_plan = build_dynamic_semantic_adapter(dsa_cfg).plan(n_requested)
        n_frames = dsa_plan.model_num_frames
    else:
        # Legacy backend-local alignment, retained for configs that do not opt
        # into the explicit LGVSC DSA contract.
        remainder = (n_requested - 1) % 4
        n_frames = n_requested if remainder == 0 else n_requested + (4 - remainder)
        n_frames = max(n_frames, 5)

    def _clip_position(target_index: int) -> int:
        """Map an absolute target frame index to its position within the
        generated clip, using the target's actual temporal offset from the
        segment start (not its position in the target_indices list) — a
        non-contiguous target set like [1, 5, 8] must land on the clip
        frames at those relative offsets, not on generated[0]/[1]/[2]."""
        offset = target_index - start_frame_index
        if dsa_plan is not None:
            return dsa_plan.map_target_offset(
                offset, bidirectional=(bidirectional_end is not None),
            )
        if bidirectional_end is not None and bidirectional_end > start_frame_index:
            # Rescale into the (possibly-padded) generated clip so the
            # fraction of the way from start to end keyframe is preserved
            # even when n_frames was rounded up past the true span.
            frac = offset / (bidirectional_end - start_frame_index)
            pos = round(frac * (n_frames - 1))
        else:
            pos = offset
        return max(0, min(int(pos), n_frames - 1))

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(args.seed))

    call_kwargs = dict(
        image=start_img,
        prompt=prompt or "",
        height=height,
        width=width,
        num_frames=n_frames,
        num_inference_steps=args.num_inference_steps or 30,
        generator=generator,
    )
    if negative_prompt:
        call_kwargs["negative_prompt"] = negative_prompt
    if end_img is not None:
        call_kwargs["last_image"] = end_img

    try:
        out = pipe(**call_kwargs)
        generated = out.frames[0]  # list/array of frames, length == n_frames
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            f"Wan I2V pipeline call failed on device {args.device!r} (model="
            f"{model_id!r}, num_frames={n_frames}, height={height}, "
            f"width={width}): {exc}. Common causes: out-of-memory (reduce "
            "--height/--width, request fewer target frames, or set "
            "video_generator.worker.extra_json='{\"offload_mode\": \"sequential\"}'), "
            "or a diffusers version whose WanImageToVideoPipeline signature "
            "differs from what this script assumes."
        ) from exc

    end_keyframe_index = end_keyframe_index_raw if conditioning_mode == "bidirectional" else None
    notes_conditioning = "start-keyframe conditioned"
    if conditioning_mode == "bidirectional":
        notes_conditioning += (
            f" + end-keyframe (last_image) bidirectional conditioning — checkpoint "
            f"{model_id!r} genuinely used (pos_embed_seq_len={pos_embed_seq_len}, "
            "confirms this checkpoint's transformer was actually trained for "
            "two-image start+end conditioning, not a simulated/interpolated blend)"
        )
    notes_caption = (
        f", prompt includes caption ({caption_prompt[:60]!r})"
        if used_caption else ", no caption available"
    )
    notes_saver = ""
    if saver_condition["used"]:
        notes_saver = (
            ", SAVER receiver state used for positive/negative prompt conditioning "
            f"(snapshot={saver_condition['snapshot_fingerprint'][:12]})"
        )
    notes_temporal = ""
    if temporal_condition["used"]:
        notes_temporal = (
            ", receiver-available temporal side information consumed through Wan text "
            f"conditioning ({temporal_condition['schema']})"
        )
    notes_dsa = ""
    if dsa_plan is not None:
        notes_dsa = (
            ", dynamic semantic adapter selected temporal latent dimension "
            f"{dsa_plan.latent_temporal_dim} and num_frames={dsa_plan.model_num_frames} "
            f"for source span={dsa_plan.segment_frames} with shared parameters"
        )
    notes_placement = f", device_map={device_map}" if device_map is not None else ""

    frames_out, metadata = {}, {}
    for idx in target_indices:
        pos = _clip_position(idx)
        frame = generated[pos]
        if not isinstance(frame, Image.Image):
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            frame = Image.fromarray(arr)
        if frame.size != output_size:
            frame = frame.resize(output_size, Image.BICUBIC)
        frames_out[idx] = frame
        relative_position = (
            (idx - start_frame_index) / (bidirectional_end - start_frame_index)
            if bidirectional_end is not None and bidirectional_end > start_frame_index
            else None
        )
        frame_metadata = {
            "backend": f"external_segment_worker:wan:{model_id}",
            "conditioning_mode": conditioning_mode,
            "source_keyframe_index": int(manifest["start_keyframe_index"]),
            "end_keyframe_index": end_keyframe_index,
            "target_indices": [idx],
            "relative_position": relative_position,
            "used_caption": used_caption,
            "used_side_info": used_side_info,
            "mock": False,
            "notes": (
                f"diffusers WanImageToVideoPipeline — {notes_conditioning}{notes_caption}"
                f"{notes_saver}{notes_temporal}{notes_dsa}{notes_placement}. "
                f"Generated an internal {n_frames}-frame Wan clip (segment span "
                f"[{start_frame_index}, {span_end}]) and mapped target index {idx} "
                f"(segment offset {idx - start_frame_index}) to clip position "
                f"{pos}/{n_frames - 1} by its actual temporal position, not its "
                "position in target_indices. Reference "
                "wiring, NOT verified against real GPU output by this repo in every "
                "configuration — see docs/lgvsc_1b_worker_readiness.md."
            ),
        }
        if dsa_plan is not None:
            frame_metadata["dynamic_adapter"] = dsa_plan.to_dict()
        if temporal_condition["used"]:
            frame_metadata["side_info_conditioning"] = temporal_condition
        metadata[idx] = frame_metadata
    # Report the checkpoint ACTUALLY loaded (may differ from args.model_id —
    # see the per-segment selection above) so main()'s result.json envelope
    # doesn't echo a stale/wrong model_id for bidirectional segments.
    return {"frames": frames_out, "metadata": metadata, "model_id": model_id}


def run_callable_backend(manifest: dict, manifest_dir: Path, args: argparse.Namespace) -> Dict:
    """Dynamically import and call a user-supplied adapter function — the
    recommended extension point for a real Open-Sora/Wan backend (see module
    docstring's "callable backend contract")."""
    if not args.backend_entrypoint:
        raise ValueError(
            "backend=callable requires --backend-entrypoint 'module.path:function_name'."
        )
    module_name, sep, func_name = args.backend_entrypoint.partition(":")
    if not sep or not module_name or not func_name:
        raise ValueError(
            f"--backend-entrypoint={args.backend_entrypoint!r} must be in "
            "'module.path:function_name' form."
        )
    import importlib
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        raise WorkerBackendUnavailableError(
            f"Could not import --backend-entrypoint module {module_name!r} in this "
            f"worker's Python environment: {exc}. Make sure the module (and whatever "
            "it itself imports, e.g. your real backend's package) is importable here."
        ) from exc
    try:
        fn = getattr(module, func_name)
    except AttributeError as exc:
        raise ValueError(
            f"Module {module_name!r} has no attribute {func_name!r} "
            f"(--backend-entrypoint={args.backend_entrypoint!r})."
        ) from exc

    raw = fn(manifest, manifest_dir, args)
    if not isinstance(raw, dict) or "frames" not in raw or "metadata" not in raw:
        got = type(raw).__name__ if not isinstance(raw, dict) else sorted(raw.keys())
        raise ValueError(
            f"--backend-entrypoint {args.backend_entrypoint!r} must return a dict "
            f"with 'frames' and 'metadata' keys (see this script's module docstring's "
            f"\"callable backend contract\") — got: {got!r}."
        )
    # Normalise keys to int (a user adapter may return str keys from JSON-ish code).
    return {
        "frames": {int(k): v for k, v in raw["frames"].items()},
        "metadata": {int(k): v for k, v in raw["metadata"].items()},
    }


_BACKENDS = {
    "mock": run_mock_backend,
    "svd": run_svd_backend,
    "wan": run_wan_backend,
    "callable": run_callable_backend,
}


def generate(manifest: dict, manifest_dir: Path, args: argparse.Namespace) -> Dict:
    if args.backend not in _BACKENDS:
        raise ValueError(f"Unknown --backend={args.backend!r}; expected one of {sorted(_BACKENDS)}.")
    result = _BACKENDS[args.backend](manifest, manifest_dir, args)
    target_indices = {int(i) for i in manifest["target_indices"]}
    got_frames = set(result.get("frames", {}))
    got_metadata = set(result.get("metadata", {}))
    if got_frames != target_indices or got_metadata != target_indices:
        raise ValueError(
            f"backend={args.backend!r} returned frames for {sorted(got_frames)!r} and "
            f"metadata for {sorted(got_metadata)!r}, but manifest target_indices are "
            f"{sorted(target_indices)!r} — a backend must return exactly the requested "
            "frames, no more, no fewer."
        )
    return result


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LGVSC/ETRI 1B out-of-process segment generation worker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", required=True, help="Path to the JSON request manifest.")
    p.add_argument("--output-dir", required=True, help="Where to write frame PNGs + result.json/error.json.")
    p.add_argument("--backend", choices=sorted(_BACKENDS), default="mock")
    p.add_argument("--backend-entrypoint", default=None,
                    help="'module.path:function_name' — required for --backend callable.")
    p.add_argument("--model-id", default=None, help="HF model id / local path (backend-specific).")
    p.add_argument("--device", default="cpu", help="e.g. cpu, cuda:0.")
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--height", type=int, default=None, help="Override output frame height.")
    p.add_argument("--width", type=int, default=None, help="Override output frame width.")
    p.add_argument("--num-inference-steps", type=int, default=None, help="Backend-specific (e.g. svd).")
    p.add_argument("--decode-chunk-size", type=int, default=None, help="Backend-specific (svd VRAM knob).")
    p.add_argument("--extra-json", default=None,
                    help="JSON object string of extra backend-specific kwargs (forwarded as-is; "
                         "a callable backend can read it off `args.extra_json`).")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = _parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        manifest_path = Path(args.manifest)
        manifest = load_manifest(manifest_path)
        result = generate(manifest, manifest_path.parent, args)

        frame_files: Dict[str, str] = {}
        metadata_out: Dict[str, Dict] = {}
        for idx in sorted(result["frames"]):
            fp = output_dir / f"frame_{idx:05d}.png"
            save_frame_image(result["frames"][idx], fp)
            frame_files[str(idx)] = fp.name
            metadata_out[str(idx)] = result["metadata"][idx]

        result_json = {
            "status": "ok",
            "segment_id": manifest["segment_id"],
            "backend": args.backend,
            # Prefer the backend's own report of which checkpoint it actually
            # loaded (e.g. run_wan_backend may pick a different one than
            # args.model_id per segment) — fall back to the CLI arg for
            # backends that don't report this (mock/svd/callable).
            "model_id": result.get("model_id", args.model_id),
            "device": args.device,
            "seed": args.seed,
            "duration_sec": round(time.time() - t0, 3),
            "target_indices": [int(i) for i in manifest["target_indices"]],
            "frames": frame_files,
            "metadata": metadata_out,
        }
        (output_dir / "result.json").write_text(json.dumps(result_json, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:  # noqa: BLE001 — always report via error.json, never a bare crash
        error_json = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        (output_dir / "error.json").write_text(json.dumps(error_json, indent=2), encoding="utf-8")
        print(f"lgvsc_generate_worker: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
