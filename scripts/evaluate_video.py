#!/usr/bin/env python
"""evaluate_video.py – Phase 4-B keyframe/temporal evaluation CLI.

Processes an ordered frame sequence — either a folder of frames or a video file
(mp4/avi/…, unpacked via utils/video_io) — through the keyframe-oriented
temporal pipeline:

  scene-change detection → keyframe / inter-frame split → per-frame
  reconstruction (full inference at keyframes, keyframe-reuse + semantic
  delta + optional motion gate at inter-frames) → temporal metrics.

Outputs
-------
- keyframe / GOP structure JSON       (cfg.keyframe_json)
- GOP/segment records JSON             (cfg.segment_json)
- per-sequence temporal metrics CSV    (cfg.temporal_csv) — includes the ETRI
  1차 provisional time-axis metrics PTC / SFR / SDI
- per-frame log CSV                    (cfg.frame_log_csv) — includes the
  reuse/recompute gate decision + motion score per frame
- reconstructed frame folder           (cfg.video_io.recon_frames_dir)
- optional reconstructed mp4           (--save-video / cfg.video_io.save_recon_video)
- optional progress.json / profiling_summary.json (--profile / --profile-out; off
  by default — see --profile's help)

Usage
-----
python scripts/evaluate_video.py --config configs/recipes/video/composed_video.yaml \
    --input /path/to/ordered_frames/ --snr 5 --device cuda:0

# mp4 input + re-assembled mp4 output:
python scripts/evaluate_video.py --config configs/recipes/video/composed_video.yaml \
    --input /path/to/clip.mp4 --save-video --snr 5

# Dry run of the keyframe/delta logic without loading SGD-JSCC checkpoints:
python scripts/evaluate_video.py --config configs/recipes/video/composed_video.yaml \
    --input /path/to/frames/ --no-models
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from omegaconf import OmegaConf

from sgdjscc_lab.config import load_config, merge_cli_overrides

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sgdjscc_lab.evaluate_video")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="sgdjscc_lab Phase 4-B – keyframe / temporal evaluation CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", "-c", required=True, help="Path to YAML config file")
    p.add_argument(
        "--input", "-i", default=None,
        help="Folder of ordered frames, or a video file (mp4/avi/mov/mkv/webm) "
        "that is unpacked into ordered frames first (needs cv2 or ffmpeg).",
    )
    p.add_argument("--snr", type=float, default=None, help="AWGN SNR (dB)")
    p.add_argument("--device", default=None, help="Compute device override")
    p.add_argument(
        "--save-video", action="store_true",
        help="Assemble the reconstructed frames into an mp4 "
        "(cfg.video_io.recon_video; also enabled via cfg.video_io.save_recon_video). "
        "Uses the source fps for video inputs, else cfg.video_io.fps (default 24).",
    )
    p.add_argument(
        "--no-models", action="store_true",
        help="Skip SGD-JSCC model loading; dry run with identity reconstruction. "
        "Validates keyframe/delta/temporal orchestration. Packets are empty unless "
        "--captions is supplied (then semantic delta/metrics are meaningful too).",
    )
    p.add_argument(
        "--captions", default=None,
        help="Optional captions source for building packets without BLIP2: either a "
        ".txt file (one caption per line, aligned to sorted frames) or a directory "
        "with a '<frame_stem>.txt' file per frame.",
    )
    p.add_argument(
        "--diffusion-step", type=int, default=None,
        help="Override cfg.diffusion_step (denoising steps per patch). Lower values "
        "(e.g. 10) trade reconstruction fidelity for speed; see docs speed-experiment "
        "report before treating a non-50-step run as paper-comparable quality.",
    )
    p.add_argument(
        "--max-frames", type=int, default=None,
        help="Only process the first N loaded frames. For quick throughput estimation "
        "(profiling.json avg_frame_sec) before committing to a full-length real-model run; "
        "recon.mp4/temporal_metrics.csv from a truncated run describe a partial clip, not "
        "the full video.",
    )
    p.add_argument(
        "--no-clip", action="store_true",
        help="Skip building the CLIP evaluator even with real models: no scene probing, "
        "no CLIP-based object detection (falls back to caption nouns only), SRS/packet "
        "fields relying on CLIP similarity go unavailable. Faster but weakens semantic "
        "validation — see docs speed-experiment report.",
    )
    p.add_argument(
        "--force-interframe-reuse", action="store_true",
        help="Keyframe-only real-model validation: every inter-frame is forced to reuse "
        "its GOP keyframe's reconstruction (no diffusion call), so only n_keyframes frames "
        "ever invoke the diffusion model. Delta/motion are still computed and logged, only "
        "the reconstruction decision is overridden. WEAKER validation than the full "
        "per-frame pipeline (inter-frame drift/hallucination is not exercised) — see "
        "video/temporal_pipeline.py's force_interframe_reuse docstring.",
    )
    p.add_argument(
        "--recon-caption-mode", default="own", choices=["own", "skip"],
        help="Caption source for RECONSTRUCTED-frame packets (real-model runs only; "
        "orig-frame packets already use --captions when given). 'own' (default, "
        "unchanged behaviour): BLIP2 captions the recon image itself, needed to detect "
        "hallucination/drift honestly. 'skip': no BLIP2 call on the recon side (packet "
        "caption stays empty; objects fall back to CLIP-only detection when --no-clip is "
        "not also set). Speeds up runs with many recompute/generate frames at the cost of "
        "losing caption-derived recon objects/relations/attributes — do not treat 'skip' "
        "run hallucination/SRS numbers as equivalent to 'own'.",
    )
    p.add_argument(
        "--packet-cache-dir", default=None,
        help="Opt-in disk cache directory for ORIGINAL-frame packets (caption/objects/"
        "scene/relations), reused across repeated runs on the same video. Keyed by video "
        "path+mtime+size, frame index, caption source, CLIP model name and packet schema "
        "version, so a cache built for one config is never silently reused by an "
        "incompatible one (see guidance/packet_cache.py). Reconstructed-frame packets are "
        "never cached across runs (they depend on the stochastic diffusion output).",
    )
    p.add_argument(
        "--receiver-condition-manifest", default=None,
        help="Opt-in G3 receiver-state manifest from prepare_negative_semantics_g3.py. "
        "The input path basename selects its video row. Receiver snapshot changes "
        "force GOP boundaries so one Wan call never mixes different states. Oracle "
        "manifests are evaluation-only and are not rate-accounted.",
    )
    p.add_argument(
        "--profile", action="store_true",
        help="Enable frame-level diffusion/BLIP2/CLIP call-count + timing "
        "instrumentation: writes progress.json (streamed during the run) and "
        "profiling_summary.json, and adds elapsed_sec/diffusion_calls/blip2_calls/"
        "clip_calls columns to temporal_frames.csv. Off by default — a default run's "
        "output file set is unchanged from before this feature existed. "
        "--profile-out implies --profile.",
    )
    p.add_argument(
        "--profile-out", default=None,
        help="Path for the streaming progress JSON + final profiling summary "
        "(default: '<frame_log_csv dir>/progress.json' / 'profiling_summary.json'). "
        "Tail the progress file during a long run to see frame index, decision, "
        "diffusion/BLIP2/CLIP call counts and ETA. Implies --profile.",
    )
    return p.parse_args()


def _load_captions(captions_arg, files):
    """Return a list of captions aligned to *files*, or None if unavailable."""
    if captions_arg is None:
        return None
    path = Path(captions_arg)
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
        caps = [lines[i].strip() if i < len(lines) else "" for i in range(len(files))]
        return caps
    if path.is_dir():
        caps = []
        for f in files:
            side = path / f"{f.stem}.txt"
            caps.append(side.read_text(encoding="utf-8").strip() if side.exists() else "")
        return caps
    logger.warning("Captions path not found: %s", captions_arg)
    return None


def _load_receiver_conditions(path_arg, input_path: str, frame_count: int):
    if path_arg is None:
        return None
    path = Path(path_arg).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    videos = manifest.get("videos") or {}
    input_name = Path(input_path).stem if Path(input_path).suffix else Path(input_path).name
    if input_name in videos:
        video_id = input_name
    elif len(videos) == 1:
        video_id = next(iter(videos))
    else:
        raise ValueError(
            f"cannot select receiver condition for input={input_name!r}; "
            f"manifest videos={sorted(videos)}"
        )
    from sgdjscc_lab.guidance.saver_receiver_state import validate_g3_receiver_condition_manifest
    selected = dict(manifest)
    selected["videos"] = {video_id: videos[video_id]}
    return validate_g3_receiver_condition_manifest(
        selected, {video_id: int(frame_count)}
    )[video_id]


def _load_frames(cfg, input_path: str):
    """Load ordered frames from a folder OR a video file.

    Video inputs are unpacked into cfg.video_io.extracted_frames_dir/<stem>/ as
    ordered PNGs first, then fed through the same loader as a frame folder.

    Returns ``(files, frames, source_fps)`` — source_fps is None for folders.
    """
    from sgdjscc_lab.io import list_image_files, load_image_as_tensor
    from sgdjscc_lab.utils import video_io

    source_fps = None
    if video_io.is_video_file(input_path):
        if video_io.get_backend() is None:
            sys.exit(
                "Error: video input given but no video backend is available "
                "(install opencv-python or make ffmpeg/ffprobe available on PATH)."
            )
        frames_root = Path(OmegaConf.select(
            cfg, "video_io.extracted_frames_dir", default="../outputs/video_frames"))
        out_dir = frames_root / Path(input_path).stem
        extracted = video_io.extract_frames(input_path, out_dir)
        files = extracted["files"]
        source_fps = extracted["fps"]
    else:
        files = list_image_files(input_path)
    frames = [load_image_as_tensor(f) for f in files]
    return files, frames, source_fps


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, input_path=args.input, snr_db=args.snr, device=args.device)
    if args.diffusion_step is not None:
        cfg.diffusion_step = int(args.diffusion_step)

    # Phase 4-B requires the use_phase4 master switch.
    from sgdjscc_lab.phase_gates import phase4_enabled
    if not phase4_enabled(cfg):
        sys.exit(
            "Error: use_phase4 is false — Phase 4-B temporal/video evaluation "
            "requires 'use_phase4: true' in your config.\n"
            "Add it to configs/base/eval/default.yaml or your composed config, "
            "or use configs/recipes/inference/composed_phase5_full.yaml for the full Phase 4+5 stack."
        )

    logger.info("Video eval config: %s", args.config)
    logger.info("  input_path = %s", cfg.input_path)

    files, frames, source_fps = _load_frames(cfg, cfg.input_path)
    logger.info("Loaded %d ordered frames.", len(frames))

    captions = _load_captions(args.captions, files)
    if captions is not None:
        logger.info("Loaded %d captions from %s", len(captions), args.captions)

    receiver_condition_rows = _load_receiver_conditions(
        args.receiver_condition_manifest, cfg.input_path, len(frames)
    )
    if receiver_condition_rows is not None:
        logger.info(
            "Loaded %d receiver-only SAVER conditions from %s",
            len(receiver_condition_rows), args.receiver_condition_manifest,
        )

    if args.max_frames is not None and args.max_frames < len(frames):
        logger.warning(
            "--max-frames %d: truncating %d frames → recon.mp4/temporal_metrics.csv "
            "describe a PARTIAL clip, not the full video (throughput-estimation use only).",
            args.max_frames, len(frames),
        )
        files = files[: args.max_frames]
        frames = frames[: args.max_frames]
        if captions is not None:
            captions = captions[: args.max_frames]
        if receiver_condition_rows is not None:
            receiver_condition_rows = receiver_condition_rows[: args.max_frames]

    # ── Scene detector / keyframe extractor ──────────────────────────────────
    from sgdjscc_lab.video.scene_change_detector import SceneChangeDetector, SceneChangeConfig
    from sgdjscc_lab.video.keyframe_extractor import build_keyframe_extractor, build_caption_fn

    sc = OmegaConf.to_container(OmegaConf.select(cfg, "scene_change", default={}) or {}, resolve=True)
    scene_cfg = SceneChangeConfig(
        threshold=float(sc.get("threshold", 0.35)),
        hist_weight=float(sc.get("hist_weight", 1.0)),
        clip_weight=float(sc.get("clip_weight", 0.0)),
        lpips_weight=float(sc.get("lpips_weight", 0.0)),
        hist_bins=int(sc.get("hist_bins", 16)),
    )
    max_gop = int(OmegaConf.select(cfg, "keyframe.max_gop", default=12))
    reuse_threshold = float(OmegaConf.select(cfg, "temporal.reuse_threshold", default=0.2))
    # ETRI-plan alias: temporal.semantic_delta_threshold overrides reuse_threshold.
    _sdt = OmegaConf.select(cfg, "temporal.semantic_delta_threshold", default=None)
    if _sdt is not None:
        reuse_threshold = float(_sdt)
    # Motion gate (dual gate, ETRI 1차 step 3). Default None = disabled →
    # identical to the legacy semantic-delta-only reuse decision.
    motion_threshold = OmegaConf.select(cfg, "temporal.motion_threshold", default=None)
    motion_weight = float(OmegaConf.select(cfg, "temporal.motion_weight", default=0.5))
    motion_grid = int(OmegaConf.select(cfg, "temporal.motion_grid", default=8))
    if motion_threshold is not None:
        logger.info("Motion gate enabled: threshold=%.4g weight=%.2f grid=%d",
                    float(motion_threshold), motion_weight, motion_grid)

    # ── Start-only / bidirectional generate branch (ETRI 3차 step 5 + 4차 step 6;
    # gated, default OFF) ──────────────────────────────────────────────────────
    # Both use_video_gen (phase4-gated) and video_generator.enabled must be
    # true, mirroring the Phase 4-A packet-verifier dual-flag gate. Off by
    # default → TemporalPipeline never builds/calls a video_generator and the
    # 1~3차 reuse/recompute-only decisions are unchanged. conditioning_mode
    # defaults to start_only (3차 behaviour); bidirectional (4차) is opt-in.
    from sgdjscc_lab.phase_gates import effective_flag as _eff_video_gen
    enable_generate = _eff_video_gen(cfg, "use_video_gen", phase=4) and bool(
        OmegaConf.select(cfg, "video_generator.enabled", default=False)
    )
    video_generator = None
    conditioning_mode = str(OmegaConf.select(cfg, "video_generator.conditioning_mode", default="start_only"))
    generate_delta_min = generate_delta_max = generate_motion_max = None
    allow_ground_truth_reference = False
    if enable_generate:
        from sgdjscc_lab.video.video_generator import build_generator
        video_generator = build_generator(cfg)
        generate_delta_min = OmegaConf.select(cfg, "video_generator.generate_delta_min", default=None)
        generate_delta_max = OmegaConf.select(cfg, "video_generator.generate_delta_max", default=None)
        generate_motion_max = OmegaConf.select(cfg, "video_generator.generate_motion_max", default=None)
        allow_ground_truth_reference = bool(
            OmegaConf.select(cfg, "video_generator.allow_ground_truth_reference", default=False)
        )
        logger.info("Generate branch enabled: backend=%s conditioning_mode=%s",
                    video_generator.backend_name, conditioning_mode)

    # A real paired-image InternVL selector is heavyweight.  When its optional
    # scene detector is off and release-after-extract is requested, perform the
    # selection before loading SGD-JSCC/diffusion models, freeze the resulting
    # evidence, and release InternVL.  This prevents avoidable co-residency of
    # two large model stacks on the same GPU. Other selector configurations
    # retain the original in-pipeline execution order.
    selector_name = str(OmegaConf.select(cfg, "keyframe.selector", default="fixed"))
    psss_backend_name = str(OmegaConf.select(cfg, "keyframe.psss.backend", default="mock"))
    psss_use_scene_detector = bool(
        OmegaConf.select(cfg, "keyframe.psss.use_scene_detector", default=False)
    )
    psss_release_after_extract = bool(
        OmegaConf.select(cfg, "keyframe.psss.release_backend_after_extract", default=False)
    )
    precomputed_keyframe_structure = None
    if (
        selector_name == "psss"
        and psss_backend_name == "internvl_pair"
        and not psss_use_scene_detector
        and psss_release_after_extract
    ):
        logger.info("Running paired-image InternVL PSSS before reconstruction model loading…")
        early_selector = build_keyframe_extractor(
            cfg, scene_detector=None, caption_fn=None,
        )
        precomputed_keyframe_structure = early_selector.extract(frames)
        logger.info(
            "Precomputed %d PSSS keyframes and released the selector backend.",
            len(precomputed_keyframe_structure.get("keyframes") or []),
        )

    # ── Build reconstruct_fn / packet_fn ─────────────────────────────────────
    models = None
    clip_eval = None
    if not args.no_models:
        from sgdjscc_lab.runtime import resolve_device, build_models
        from sgdjscc_lab.utils.seed import set_global_seed
        from sgdjscc_lab.evaluators.clip_score import CLIPScoreEvaluator
        set_global_seed(2025)
        device = resolve_device(cfg.device)
        logger.info("Building SGD-JSCC models…")
        models = build_models(cfg, device)
        if hasattr(models, "jscc_model"):
            models.jscc_model.snr = float(cfg.snr_db)
        if args.no_clip:
            logger.warning(
                "--no-clip: scene probing / CLIP object detection / CLIP-based SRS-packet "
                "fields are disabled for this run — faster but weaker semantic validation."
            )
        else:
            clip_eval = CLIPScoreEvaluator(model_name=str(cfg.get("clip_model_name", "ViT-B/32")), device=device)

    scene_detector = SceneChangeDetector(
        config=scene_cfg, clip_evaluator=clip_eval,
        use_lpips=bool(sc.get("use_lpips", False)),
    )

    # keyframe.selector (default "fixed" — the scene-change/max_gop extractor
    # above, unchanged): "psss" swaps in the PSSS-driven SKEM selector
    # (video/skem_selector.py). See docs/lgvsc_psss_skem_readiness.md.
    psss_caption_fn = None
    if precomputed_keyframe_structure is not None:
        from sgdjscc_lab.video.keyframe_extractor import PrecomputedKeyframeExtractor
        keyframe_extractor = PrecomputedKeyframeExtractor(
            precomputed_keyframe_structure, len(frames),
        )
    elif selector_name == "psss":
        # internvl_pair performs aligned multi-image captioning inside the real
        # PSSS backend; building an independent per-frame caption function here
        # would defeat that contract.
        if psss_backend_name != "internvl_pair":
            caption_source = str(OmegaConf.select(cfg, "keyframe.psss.caption_source", default="captions_file"))
            psss_caption_fn = build_caption_fn(
                caption_source, captions=captions,
                text_extractor=(getattr(models, "text_extractor", None) if models else None),
                device=(models.device if models and hasattr(models, "device") else None),
            )
        keyframe_extractor = build_keyframe_extractor(
            cfg, scene_detector=scene_detector, caption_fn=psss_caption_fn,
        )
    else:
        keyframe_extractor = build_keyframe_extractor(
            cfg, scene_detector=scene_detector, caption_fn=psss_caption_fn,
        )
    if receiver_condition_rows is not None:
        from sgdjscc_lab.video.receiver_state_conditioning import ReceiverStateBoundaryExtractor
        keyframe_extractor = ReceiverStateBoundaryExtractor(
            keyframe_extractor, receiver_condition_rows
        )

    # Packet extractor
    from sgdjscc_lab.guidance.semantic_packet_extractor import SemanticPacketExtractor
    packet_extractor = SemanticPacketExtractor(
        text_extractor=getattr(models, "text_extractor", None) if models else None,
        clip_evaluator=clip_eval,
    )

    # Honest warning when packets cannot carry semantics.
    if captions is None and getattr(models, "text_extractor", None) is None and clip_eval is None:
        logger.warning(
            "No caption/CLIP source: packets will be EMPTY (no objects/scene). "
            "Keyframe/delta orchestration is still exercised, but semantic delta, "
            "transmitted_units and packet SRS are not meaningful. Pass --captions "
            "or run without --no-models for semantic evaluation."
        )

    def _caption_for(frame_id):
        """Look up the caption for a 'frame_NNNNN' / 'recon_NNNNN' id (or None).

        Provided captions describe the *original* frames.  For reconstructed
        frames we only reuse the caption in the identity dry-run (recon == orig);
        with real models we return None so the recon's *own* semantics are
        extracted (needed for hallucination / missing-object detection) —
        unless --recon-caption-mode=skip explicitly opts out of that (see the
        CLI help: faster, but the recon packet then carries no caption-derived
        objects/relations/attributes, so hallucination/SRS numbers from a
        'skip' run are not comparable to a default 'own' run).
        """
        fid = str(frame_id)
        if fid.startswith("recon_") and models is not None and args.recon_caption_mode == "skip":
            return ""
        if captions is None:
            return None
        if fid.startswith("recon_") and models is not None:
            return None
        try:
            idx = int(fid.split("_")[-1])
        except (ValueError, IndexError):
            return None
        return captions[idx] if 0 <= idx < len(captions) else None

    # Opt-in disk cache for ORIGINAL-frame packets only (never recon — see
    # guidance/packet_cache.py's module docstring for why).
    packet_cache = None
    if args.packet_cache_dir is not None:
        from sgdjscc_lab.guidance.packet_cache import PacketCache, build_meta
        caption_source = f"captions:{args.captions}" if args.captions else "blip2"
        meta = build_meta(
            cfg.input_path, caption_source=caption_source,
            clip_model_name=(None if args.no_clip else str(cfg.get("clip_model_name", "ViT-B/32"))),
            packet_caption_objects=bool(OmegaConf.select(cfg, "packet_caption_objects", default=True)),
        )
        packet_cache = PacketCache(args.packet_cache_dir, cfg.input_path, meta)

    def packet_fn(frame, frame_id):
        fid = str(frame_id)
        is_orig = fid.startswith("frame_")
        if packet_cache is not None and is_orig:
            cached = packet_cache.get(fid)
            if cached is not None:
                return cached
        pkt = packet_extractor.extract(frame, frame_id=frame_id, caption=_caption_for(frame_id))
        if packet_cache is not None and is_orig:
            packet_cache.put(fid, pkt)
        return pkt

    if models is not None:
        from sgdjscc_lab.pipelines.eval_pipeline import _reconstruct_with_cfg

        def reconstruct_fn(frame, run_cfg):
            return _reconstruct_with_cfg(frame, models, run_cfg if run_cfg is not None else cfg)
    else:
        # Dry run: identity reconstruction (validates keyframe/delta orchestration).
        def reconstruct_fn(frame, run_cfg):
            return frame.clone()

    # SRS function (packet-aware). Presence settings wired per ETRI step 0
    # (provisional CLIP probe; see evaluators/object_preservation.py).
    from sgdjscc_lab.evaluators.semantic_reliability import SemanticReliabilityEvaluator
    srs_eval = SemanticReliabilityEvaluator(
        clip_evaluator=clip_eval,
        presence_threshold=float(OmegaConf.select(cfg, "object_presence_threshold", default=0.25)),
        presence_uncertain_band=float(OmegaConf.select(cfg, "object_presence_uncertain_band", default=0.0)),
    )

    def srs_fn(op, rp):
        return srs_eval.score_packet(op, rp, srs_base=None)["srs_packet"]

    # ── Run temporal pipeline ────────────────────────────────────────────────
    from sgdjscc_lab.video.temporal_pipeline import TemporalPipeline
    from sgdjscc_lab.evaluators.temporal_consistency import evaluate_sequence

    pipeline = TemporalPipeline(
        reconstruct_fn=reconstruct_fn,
        packet_fn=packet_fn,
        keyframe_extractor=keyframe_extractor,
        delta=None,
        cfg=cfg,
        reuse_threshold=reuse_threshold,
        motion_threshold=(None if motion_threshold is None else float(motion_threshold)),
        motion_weight=motion_weight,
        motion_grid=motion_grid,
        diffusion_step=int(cfg.get("diffusion_step", 50)),
        srs_fn=srs_fn,
        enable_generate=enable_generate,
        video_generator=video_generator,
        generate_delta_min=generate_delta_min,
        generate_delta_max=generate_delta_max,
        generate_motion_max=generate_motion_max,
        allow_ground_truth_reference=allow_ground_truth_reference,
        conditioning_mode=conditioning_mode,
        force_interframe_reuse=bool(args.force_interframe_reuse),
        receiver_condition_rows=receiver_condition_rows,
    )

    # ── Profiling / progress instrumentation (utils/profiling.py) ────────────
    # Opt-in via --profile / --profile-out (default OFF): a default run's
    # output file set (no progress.json / profiling_summary.json, no extra
    # temporal_frames.csv columns) stays exactly what it was before this
    # feature existed. When enabled, the progress file lets a long real-model
    # run be tailed for frame index / decision / diffusion-BLIP2-CLIP call
    # counts / ETA without waiting for completion.
    profile_enabled = bool(args.profile or args.profile_out is not None)
    run_profiler = None
    progress_path = summary_path = None
    if profile_enabled:
        from sgdjscc_lab.utils import profiling
        frame_csv_default = Path(OmegaConf.select(cfg, "frame_log_csv", default="../outputs/temporal_frames.csv"))
        profile_dir = Path(args.profile_out).parent if args.profile_out else frame_csv_default.parent
        progress_path = Path(args.profile_out) if args.profile_out else (profile_dir / "progress.json")
        summary_path = profile_dir / "profiling_summary.json"
        run_profiler = profiling.RunProfiler(
            video=Path(cfg.input_path).stem, total_frames=len(frames), progress_path=str(progress_path),
        )
        profiling.set_active(run_profiler)
    try:
        result = pipeline.run(frames)
    finally:
        if profile_enabled:
            from sgdjscc_lab.utils import profiling
            profiling.set_active(None)
            run_profiler.write_summary(summary_path)
        if packet_cache is not None:
            packet_cache.save()
    if profile_enabled:
        logger.info("Profiling summary → %s (progress → %s)", summary_path, progress_path)

    temporal_metrics = evaluate_sequence(result["records"])
    temporal_metrics.update(result["summary"])

    # ── start_only vs bidirectional comparison (ETRI 4차 step 6; gated) ───────
    # Runs the SAME frames through BOTH conditioning modes (2x compute) and
    # writes a diff of PTC/SFR/SDI/n_generate/n_reused/n_recompute_*. This is a
    # side artefact — it does not change the primary run's outputs above.
    # Mock backends only; see pipelines/generation_mode_comparison.py's scope
    # note before treating any diff as a quality/drift-reduction result.
    comparison_enabled = enable_generate and bool(
        OmegaConf.select(cfg, "video_generator.comparison_enabled", default=False)
    )
    if comparison_enabled:
        from sgdjscc_lab.pipelines.generation_mode_comparison import run_comparison
        from sgdjscc_lab.video.video_generator import build_generator as _build_generator_for_mode

        def _pipeline_factory(mode):
            # Each mode uses its own canonical mock backend (copy for
            # start_only, bidirectional_interpolation for bidirectional),
            # regardless of what video_generator.backend the PRIMARY run used
            # — otherwise a primary run configured for one mode's backend
            # (e.g. bidirectional_interpolation) would make the OTHER mode's
            # comparison pipeline fail to build (backend/conditioning_mode
            # mismatch). The comparison only needs each mode's default mock
            # backend to prove the two pipelines are runnable and diffable.
            default_backend = "copy" if mode == "start_only" else "bidirectional_interpolation"
            mode_cfg = OmegaConf.merge(
                cfg, {"video_generator": {"conditioning_mode": mode, "backend": default_backend}}
            )
            mode_generator = _build_generator_for_mode(mode_cfg)
            return TemporalPipeline(
                reconstruct_fn=reconstruct_fn, packet_fn=packet_fn,
                keyframe_extractor=keyframe_extractor, delta=None, cfg=cfg,
                reuse_threshold=reuse_threshold,
                motion_threshold=(None if motion_threshold is None else float(motion_threshold)),
                motion_weight=motion_weight, motion_grid=motion_grid,
                diffusion_step=int(cfg.get("diffusion_step", 50)), srs_fn=srs_fn,
                enable_generate=True, video_generator=mode_generator, conditioning_mode=mode,
                generate_delta_min=generate_delta_min, generate_delta_max=generate_delta_max,
                generate_motion_max=generate_motion_max,
                allow_ground_truth_reference=allow_ground_truth_reference,
            )

        logger.info("Running start_only vs bidirectional comparison (2x compute)…")
        run_comparison(
            frames, _pipeline_factory,
            output_json=OmegaConf.select(cfg, "video_generator.comparison_output", default=None),
            start_only_csv=OmegaConf.select(cfg, "video_generator.comparison_start_only_csv", default=None),
            bidirectional_csv=OmegaConf.select(cfg, "video_generator.comparison_bidirectional_csv", default=None),
        )

    # ── Packet Verifier + controller (ETRI 2차 step 7; gated, default OFF) ────
    # Adds severity/controller_decision to frame_records and a verifier_summary
    # to segment_records IN PLACE when enabled; a no-op otherwise (see
    # pipelines/packet_verification.py::maybe_run docstring for the exact contract).
    from sgdjscc_lab.pipelines.packet_verification import maybe_run as _maybe_run_verifier
    verifier_out = _maybe_run_verifier(result, cfg)
    if verifier_out is not None:
        logger.info("Packet verifier: %d frame(s) verified.", len(verifier_out["rows"]))

    # ── Transmission accounting + rate/reliability report (ETRI 6차 step 11-12;
    # gated, default OFF) ──────────────────────────────────────────────────────
    # PoC bit/channel-symbol accounting — NOT a real bitstream/CBR
    # implementation (see accounting/bit_accounting.py). Purely additive: reads
    # already-computed FrameRecord decisions/packets and never mutates `result`
    # or any output written above/below.
    accounting_enabled = bool(OmegaConf.select(cfg, "accounting.enabled", default=False))
    rate_reliability_enabled = bool(OmegaConf.select(cfg, "rate_reliability.enabled", default=False))
    if accounting_enabled or rate_reliability_enabled:
        from sgdjscc_lab.pipelines.transmission_accounting import account_transmission, write_accounting

        accounting_result = account_transmission(
            result,
            baseline=str(OmegaConf.select(cfg, "accounting.baseline", default="naive_full_frame_packet")),
            latent_symbols_per_frame=OmegaConf.select(cfg, "accounting.latent_symbols_per_frame", default=None),
            edge_cr=float(OmegaConf.select(cfg, "accounting.edge_cr", default=0.078125)),
            symbols_per_bit_proxy=float(OmegaConf.select(cfg, "accounting.symbols_per_bit_proxy", default=1.0)),
        )
        if accounting_enabled:
            write_accounting(
                accounting_result,
                frame_json=OmegaConf.select(cfg, "accounting.frame_json", default=None),
                frame_csv=OmegaConf.select(cfg, "accounting.frame_csv", default=None),
                segment_json=OmegaConf.select(cfg, "accounting.segment_json", default=None),
                segment_csv=OmegaConf.select(cfg, "accounting.segment_csv", default=None),
                summary_json=OmegaConf.select(cfg, "accounting.summary_json", default=None),
            )
            logger.info(
                "Transmission accounting: bit_reduction=%s symbol_reduction=%s (baseline=%s)",
                accounting_result["summary"].get("bit_reduction"),
                accounting_result["summary"].get("symbol_reduction"),
                accounting_result["summary"].get("baseline"),
            )

        if rate_reliability_enabled:
            from sgdjscc_lab.pipelines.rate_reliability_report import (
                append_rate_reliability_row, build_rate_reliability_row, write_rate_reliability_summary,
            )

            mean_severity = None
            if verifier_out is not None:
                severities = [r.get("severity") for r in verifier_out["rows"] if r.get("severity") is not None]
                if severities:
                    mean_severity = float(sum(severities) / len(severities))

            row = build_rate_reliability_row(
                accounting_result["summary"], temporal_metrics, mean_severity=mean_severity,
                label=OmegaConf.select(cfg, "rate_reliability.label", default=None),
            )
            rr_json = OmegaConf.select(cfg, "rate_reliability.output_json", default=None)
            if rr_json:
                write_rate_reliability_summary(row, rr_json)
            rr_csv = OmegaConf.select(cfg, "rate_reliability.curve_csv", default=None)
            if rr_csv:
                append_rate_reliability_row(row, rr_csv)

    # ── Persist outputs ──────────────────────────────────────────────────────
    kf_json = Path(OmegaConf.select(cfg, "keyframe_json", default="../outputs/keyframes.json"))
    kf_json.parent.mkdir(parents=True, exist_ok=True)
    structure = dict(result["keyframe_structure"])
    structure["files"] = [f.name for f in files]
    with open(kf_json, "w", encoding="utf-8") as fh:
        json.dump(structure, fh, indent=2)
    logger.info("Keyframe structure → %s", kf_json)

    frame_csv = Path(OmegaConf.select(cfg, "frame_log_csv", default="../outputs/temporal_frames.csv"))
    frame_csv.parent.mkdir(parents=True, exist_ok=True)
    flogs = result["frame_records"]
    if profile_enabled:
        # Fold the profiler's per-frame timing/call-counts into the same CSV
        # (indexed by frame "index", which both sides share) so bottleneck
        # analysis doesn't require cross-referencing two files. Only done
        # when --profile/--profile-out was given (see above) — a default run
        # keeps exactly FrameRecord.to_log()'s original column set.
        _prof_by_index = {r.index: r for r in run_profiler.frame_records}
        for row in flogs:
            pr = _prof_by_index.get(row.get("index"))
            row["elapsed_sec"] = pr.elapsed_sec if pr is not None else None
            row["diffusion_calls"] = pr.diffusion_calls if pr is not None else None
            row["blip2_calls"] = pr.blip2_calls if pr is not None else None
            row["clip_calls"] = pr.clip_calls if pr is not None else None
    if flogs:
        with open(frame_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(flogs[0].keys()))
            w.writeheader()
            w.writerows(flogs)
    logger.info("Per-frame log → %s", frame_csv)

    tcsv = Path(OmegaConf.select(cfg, "temporal_csv", default="../outputs/temporal_metrics.csv"))
    tcsv.parent.mkdir(parents=True, exist_ok=True)
    with open(tcsv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(temporal_metrics.keys()))
        w.writeheader()
        w.writerow(temporal_metrics)
    logger.info("Temporal metrics → %s", tcsv)

    # ── GOP/segment records (ETRI 1차 step 4) ────────────────────────────────
    seg_json = Path(OmegaConf.select(cfg, "segment_json", default="../outputs/segments.json"))
    seg_json.parent.mkdir(parents=True, exist_ok=True)
    with open(seg_json, "w", encoding="utf-8") as fh:
        json.dump(result["segment_records"], fh, indent=2)
    logger.info("Segment records → %s", seg_json)

    # ── Reconstructed frames / video (ETRI 1차 step 1) ───────────────────────
    saved_frames = []
    if bool(OmegaConf.select(cfg, "video_io.save_recon_frames", default=True)):
        from torchvision.utils import save_image as tv_save_image
        recon_dir = Path(OmegaConf.select(
            cfg, "video_io.recon_frames_dir", default="../outputs/recon_frames"))
        recon_dir.mkdir(parents=True, exist_ok=True)
        # Remove recon_*.png left by a previous run so the folder holds exactly
        # this run's frames (a shorter re-run must not keep older tail frames).
        # Only that pattern is deleted — other files in the folder are kept.
        stale = sorted(recon_dir.glob("recon_*.png"))
        for f in stale:
            f.unlink()
        if stale:
            logger.info("Removed %d stale recon_*.png from %s", len(stale), recon_dir)
        for rec in result["records"]:
            if rec.recon is None:
                continue
            fp = recon_dir / f"recon_{rec.index:05d}.png"
            tv_save_image(rec.recon.cpu().float().clamp(0, 1), str(fp))
            saved_frames.append(fp)
        logger.info("Reconstructed frames → %s (%d files)", recon_dir, len(saved_frames))

    # ── Generated frames (ETRI 3차 step 5; only when the generate branch ran) ─
    # Every rec.recon (reuse/recompute/generate alike) is already saved above
    # under video_io.recon_frames_dir; this additionally saves ONLY the
    # generate-decision frames under a separate folder so a "did generate run"
    # sanity check doesn't require diffing the full recon folder.
    if enable_generate and bool(OmegaConf.select(cfg, "video_generator.save_generated_frames", default=True)):
        from sgdjscc_lab.video.video_generator import save_generated_frames
        gen_dir = Path(OmegaConf.select(
            cfg, "video_generator.generated_frames_dir", default="../outputs/generated_frames"))
        saved_generated = save_generated_frames(result["records"], gen_dir)
        logger.info("Generated frames → %s (%d files)", gen_dir, len(saved_generated))

    want_video = args.save_video or bool(
        OmegaConf.select(cfg, "video_io.save_recon_video", default=False))
    if want_video:
        from sgdjscc_lab.utils import video_io
        if not saved_frames:
            logger.warning("--save-video: no reconstructed frames were saved "
                           "(video_io.save_recon_frames is false?) — skipping mp4.")
        elif video_io.get_backend() is None:
            logger.warning("--save-video: no video backend (cv2/ffmpeg) available — skipping mp4.")
        else:
            fps = OmegaConf.select(cfg, "video_io.fps", default=None) or source_fps or 24.0
            vpath = Path(OmegaConf.select(
                cfg, "video_io.recon_video", default="../outputs/recon.mp4"))
            video_io.write_video(saved_frames, vpath, fps=float(fps))
            logger.info("Reconstructed video → %s", vpath)

    # ── Console summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 66)
    print("  Temporal evaluation complete")
    print("=" * 66)
    for k, v in temporal_metrics.items():
        print(f"  {k:<32} {v}")
    print(f"\n  Keyframes: {result['keyframe_structure']['keyframes']}")
    print(f"  Segments:  {len(result['segment_records'])}")


if __name__ == "__main__":
    main()
