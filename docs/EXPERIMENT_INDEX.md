# 실험별 측정 요약

2026년 9월 보관된 결과 등록표에서 실험별 식별자와 원래 판정을 옮겼다. 동일한 입력으로 다시 분석한 행은 별도 표본으로 세지 않는다.

## transmission_20260818

provisional candidate skem_int4: mean_total_bundle_bytes=2394550.1 bytes/video, ΔPSNR=-0.13dB vs fixed_awgn (provisional analog baseline — fixed_int16/skem_int16 ran but excluded for 52 NaN/Inf frames, float32 digital not run); see results/transmission_20260818/README.md and manifest.json

[상세 기록](../docs/experiments/2026-08-18_transmission_reduction.md)

## transmission_normalization_20260826

reliable-digital baseline fixed_float32 established; 10 videos x 100 frames x 11 configs, 110/110 pairs completed, 0 failed / 0 NaN-Inf. fixed_int6=conservative candidate (26.46% bytes/frame reduction, ΔPSNR=-0.01dB), fixed_int4=max-reduction candidate (28.49%, ΔPSNR=-0.11dB), skem_int4=provisional (31.62%, byte-min in pareto_frontier.csv but rate_matching only 35/50 within 10% tolerance). PROVISIONAL: float32 digital absolute quality far below AWGN reference (PSNR 11.32 vs 23.34dB) — Tx/Rx step-contract root cause unresolved; see results/transmission_normalization_20260826/README.md and manifest.json

[상세 기록](../docs/experiments/2026-08-26_transmission_normalization.md)

## float32_digital_normalization_full_20260827

10dB fixed-reference full: 3 core conditions x 100 frames, 0 failures/non-finite/conflicts; digital wire - AWGN mean PSNR +0.721dB, 300/300 float32 round-trips bit-exact, max in-process/wire PSNR delta 0.000752dB; instrumented 20/20 and metric-only stage6 300/300 no_issue_detected

[상세 기록](../docs/experiments/2026-08-28_float32_digital_step_normalization_full.md)

## quantization_reevaluation_10db_20260828

10 videos x 6 fixed configs at 10dB: 60/60 pairs, 0 failed/non-finite; int16/int8/int6/int4 all pass quality limits vs fixed_float32, minimum passing bit-depth fixed_int4 with 28.45% byte reduction, PSNR drop 0.0526dB, SSIM drop 0.00201, LPIPS rise -0.000487; AWGN excluded from digital Pareto baseline

[상세 기록](../docs/experiments/2026-08-28_quantization_reevaluation_10db.md)

## fixed_skem_matched_rate_10db_20260828

10 videos x 10 digital configs at 10dB: 100/100 pairs and 50/50 rate rows pass, 0 failed/non-finite; actual transmitting counts exact and max raw byte diff 0.004953%, padding yields exact effective bytes. Proxy SKEM converges to identical fixed keyframe/transmission schedules on 10/10 videos, so quality deltas are exactly zero and provide no selector advantage; fixed_int4 remains the operating point

[상세 기록](../docs/experiments/2026-08-28_fixed_skem_matched_rate_10db.md)

## edge_uncertainty_ablation_10db_20260828

10 videos x 16 guide profiles at fixed_int4/10dB: 160/160 pairs, 0 failed/non-finite, 3-GPU provenance and packet component accounting pass. combined_ds4 is the minimum tested profile at 356824.7 bytes/video (-85.11%) with negligible pixel-metric deltas; provisional only because uncertainty is bypassed by the reliable-digital decoder and mixed omit/downsample plus semantic/temporal validation remain

[상세 기록](../docs/experiments/2026-08-28_edge_uncertainty_ablation_10db.md)

## integrated_semantic_validation_10db_20260829

10 videos x 3 decoder policies x 4 guide profiles at fixed_int4/10dB: 120/120 pairs and 12000 frames, 0 failed/non-finite. Mean-gate development candidate few10+both-omit cuts bytes 90.843% and reconstruction time 63.486%; pixel/closed-semantic gates pass, but hallucination/additional-object CI upper bounds 0.0525/0.057 exceed 0.05, so held-out confirmation is required. VAE-direct fails SSIM margin

[상세 기록](../docs/experiments/2026-08-29_integrated_semantic_validation_10db.md)

## negative_semantics_g1_pilot_rtx4080_v1_1

OVIS Pilot 40 videos x {few10,full50} x 3 declared seeds, 6 child runs x 40 videos = 240/240 completed, 0 failed pairs, held-out not accessed. Declared-seed gate_status PASSED (few10 primary), but reconstruction never consumes seed: effective_seed_count=1 for both policies (bit-identical PNG/score across seeds 2025/2026/2027). Reapplying the frozen gate thresholds to the effective-seed view flips affected_seed_count and not_concentrated_in_one_seed to FAIL (NOT_PASSED); see the v1.2 amendment run for the source-paired additional-object split.

[상세 기록](../docs/experiments/2026-09-06_negative_semantics_g1_v1_1_pilot_results.md)

## negative_semantics_g1_pilot_rtx4080_v1_1_derived_v1_2

Read-only re-derivation from the frozen v1.1 detection_rows.jsonl (no GPU/reconstruction rerun): effective_seed_count=1 confirmed for few10/full50; source-paired additional-object rate roughly halves the raw H_add (few10 0.019793->0.010493, full50 0.018536->0.009081, the latter below h_add_min=0.01); ghost-survival uncensored sample shrinks to 4/policy (12 right-censored) once seed triplication is removed.

[상세 기록](../docs/experiments/2026-09-06_negative_semantics_g1_v1_2_amendment.md)

## negative_semantics_g1_pilot_rtx4080_v1_1_derived_v1_2b

Hash-verified re-derivation of the v1.2 amendment: independently sha256-hashed all 15,570 v1.1 reconstruction PNGs across 6 child runs and cross-validated that against the detector-score-based seed grouping (seed_evidence_method=score_and_hash_dual_verified) before trusting effective_seed_count=1. Same numeric conclusions as negative_semantics_g1_pilot_rtx4080_v1_1_derived_v1_2 (few10 h_add 0.019793->0.010493 source-paired, full50 0.018536->0.009081 below h_add_min=0.01, gate_reapplication effective_seed_status=NOT_PASSED); this run supersedes only the evidence quality, not the prior frozen result, which is kept unmodified.

[상세 기록](../docs/experiments/2026-09-06_negative_semantics_g1_v1_2_amendment.md)
