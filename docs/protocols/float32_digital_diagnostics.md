---
status: active
updated: 2026-08-28
owner: ETRI SGD-JSCC 연구팀
source_commit: c5721cb
supersedes:
---

> [← 문서 색인](../README.md)

# float32 digital 복원 품질 저하 진단·검증

- 배경
  - [2026-08-26 전송 정상화 결과](../experiments/2026-08-26_transmission_normalization.md): float32(reliable-digital baseline) 복원이
    AWGN 참고 경로보다 크게 낮음 (PSNR 11.32 vs 23.34, SSIM 0.081 vs 0.731, LPIPS 0.739 vs 0.254).
  - 원인 분리 결과, float32 byte transport가 아니라 60dB `fixed_reference`가
    diffusion 시작 step을 약 `1e-6`로 만든 것이 핵심 원인이었다.
  - `fixed_reference`를 AWGN 기준 10dB(`cur_step=1/11`)로 재정의한 후 3-GPU short와
    full(3 core condition×100프레임)에서 품질 회복을 확인했다. 최종 실측 수치와 제한은
    [2026-08-28 full 검증](../experiments/2026-08-28_float32_digital_step_normalization_full.md)을 기준으로 한다.

## 무엇을 비교하는가

동일 (영상, 프레임, seed)에서 세 가지 실제 production Tx/Rx 경로를 비교한다
(구현: [`src/sgdjscc_lab/diagnostics/float32_digital_paths.py`](https://github.com/SangukBae/sgdjscc_lab/tree/3ef041f14bff2e3d7d0a686f6bf29c61964fe034/src/sgdjscc_lab/diagnostics/float32_digital_paths.py)):

| 경로 | 의미 | 사용하는 실제 production 코드 |
|---|---|---|
| `awgn` | 기존 production AWGN 경로 (기준) | `pipelines/infer_pipeline.py::_encode_and_transmit`/`_decode_diffusion`의 구성 함수 |
| `digital_inprocess` | `jscc.channel_model`에 `DigitalPacketChannel(bit_depth=32)`를 꽂음 — AWGN과 동일한 `_apply_channel()` 호출 지점을 그대로 사용, 프레임 단위 packet-bundle byte 경계를 거치지 않음 | 위와 동일 + `channels/digital_packet.py::DigitalPacketChannel` |
| `digital_wire` | 실제 `transmission.receiver_runtime` byte 경계 — `encode_frame_to_bundle_bytes`가 만든 실제 직렬화 bytes를 `decode_frame_bundle`이 독립적으로 파싱 | `transmission/packet_bundle.py`, `transmission/wire_packet.py`, `transmission/quantization.py` |

세 경로 모두 `mask_method=none`으로 고정한다 (`transmission/receiver_runtime.py`가 이미 요구하는 제약과 동일 —
sender-only mask 통계는 digital_wire 수신 경계를 정당하게 넘을 수 없음).

`diagnostics/float32_digital_paths.py::instrumented_decode`는 `pipelines/infer_pipeline.py::_decode_diffusion`의
제어 흐름을 재현하되(stage tensor 캡처 + ablation 개입 지점 추가), 모든 실제 텐서 연산은 그대로 real production
함수(`_compute_power_scalar`, `_compute_step`, `_retransmit_canny`, `_encode_canny_latent`, `_run_diffusion`,
`jscc.vae.decode`/`jscc.normalize`)를 호출한다. production `pipelines/infer_pipeline.py`의
digital step 계약도 동일한 `digital_fixed_reference_snr_db`를 소비하며, in-process/wire 경로가
동일 정책값을 받는지 회귀 테스트한다. 진단용 중복 orchestration이 실제 `_decode_diffusion`과
어긋나지 않는지는 `tests/test_float32_digital_diagnostics.py::TestDecodeParity`가 baseline ablation에서
bit-exact 동등성으로 검증한다.

## 계측 stage

`sender_vae_latent_pre_norm`/`sender_vae_latent_post_norm`(sender VAE latent, scaling/normalization 전후,
3경로 공통) · `pre_serialize_latent`(digital_wire 전용, 직렬화 직전 — `sender_vae_latent_post_norm`과 동일
tensor의 명시적 별칭) · `post_deserialize_latent_raw`(digital_wire, 역직렬화 직후, normalize 전) ·
`channel_output`/`receiver_post_norm_latent`(3경로 공통, normalize 직후 — awgn/digital_inprocess는
`_apply_channel()` 안에서 channel 적용과 normalize가 한 호출로 합쳐지므로 같은 tensor에 두 이름을 모두 붙이고,
digital_wire는 역직렬화 후 별도 `jscc.normalize()` 호출이 있으므로 이 이름이 그 지점을 가리킨다) · `power_scalar` ·
`cur_step`/`cur_snr`(실제 decoder 정책, 3경로 모두 기록) · `edge_mean`/`edge_uncertainty_mean` ·
`edge_post_retransmit`/`uncertainty_post_ablation` · `controlnet_input_latent` · `diffusion_latent_init`/
`diffusion_latent_final` · `vae_decode_input` · `final_reconstruction`. 각 tensor는 shape/dtype/finite/
NaN·Inf 수/min/max/mean/std/norm/fingerprint(SHA-256)를 기록하고(`tensor_stage_stats.jsonl`), 경로 쌍마다
exact equality/max·mean absolute error/MSE/cosine similarity/norm ratio를 계산한다(`tensor_pair_comparison.csv`).
float32(`bit_depth=32`)는 무손실이므로 `digital_wire`의 직렬화 왕복이 canonical(contiguous, CPU, float32) 기준
bitwise identical인지 별도로 검사한다(`roundtrip_bitexact` 컬럼).

## 판정 기준

`src/sgdjscc_lab/diagnostics/verdict.py::classify`:

1. **transport/latent stage**(`TRANSPORT_STAGES` — sender latent·channel/역직렬화·normalize·power scalar·
   step/SNR·`diffusion_latent_init`)에서 `digital_inprocess`와 `digital_wire`가 다름(그 중 최초 stage) →
   **`packet_tx_rx_issue`**.
   - `edge_mean`/`edge_post_retransmit`/`controlnet_input_latent`/`diffusion_latent_final`/
     `vae_decode_input`/`final_reconstruction` 같은 **edge/decoder stage**(`EDGE_DECODER_STAGES`)는
     baseline ablation에서 기본적으로 이 판정에 포함하지 않는다 — `digital_inprocess`는 edge를 analog
     Canny/WITT 재전송망으로 다시 보내고, `digital_wire`는 packet에서 이미 받은 edge를 그대로 쓰는 것이
     설계상 정상 동작(`transmission/receiver_runtime.py`)이라 이 두 경로가 여기서 다른 것은 그 자체로
     packet 오류의 증거가 아니다. `serialized_raw_edge`/`awgn_edge_retransmit` ablation으로
     `edge_already_received`를 양쪽에서 동일하게 강제한 뒤(`classify(..., edge_handling_equalized=True)`)에만
     이 stage들의 불일치도 보조 증거로 쓴다. auxiliary decoder 값에는 전용 MAE tolerance
     `1e-3`를 적용하고, 이를 넘는 차이는 packet fault가 아닌 중립적
     **`transport_delta_detected`**로 기록한다 — CLI가 이 두 ablation을 실행할 때마다 자동으로
     `edge_handling_equalized=True`로 별도 판정을 만들어 `verdicts.jsonl`에
     `ablation: "serialized_raw_edge"`/`"awgn_edge_retransmit"` 행으로 baseline 판정과 구분해 기록한다
     (`EDGE_EQUALIZING_ABLATIONS`, `diagnose_float32_digital_quality.py`).
2. 두 digital 경로는 (transport stage 기준) 일치하지만 AWGN보다 낮음(PSNR 기준 ≥ 1.0 dB 차이) →
   **`decoder_pipeline_issue`**
3. `diffusion_bypass_vae_direct` ablation(Canny 재전송·ControlNet edge latent encode·diffusion을 **전부**
   생략하고 받은 latent를 VAE로 바로 복원 — diffusion 호출만 건너뛰는 것이 아니라 edge 처리 자체가 아예
   실행되지 않음)부터 이미 AWGN보다 낮음 → **`latent_normalization_issue`**
4. 필수 경로·품질 증거가 있고 위 문제 기준을 넘지 않으면 → **`no_issue_detected`**
5. 필수 증거가 누락돼 판단할 수 없으면 → **`inconclusive`**

## Ablation (one-factor-at-a-time)

`src/sgdjscc_lab/diagnostics/ablations.py::build_default_ablations`:

| 이름 | 효과 |
|---|---|
| `baseline` | ablation 없음 |
| `controlnet_off` | ControlNet 비활성화 |
| `serialized_raw_edge` | 수신/추출된 edge를 그대로 사용, analog Canny 재전송망 생략 |
| `awgn_edge_retransmit` | digital_wire도 analog Canny 재전송망을 강제로 통과 |
| `latent_only` | 캡션·edge·uncertainty 모두 비활성화 |
| `uncertainty_off` | uncertainty만 0으로 |
| `edge_and_uncertainty_off` | edge+uncertainty 비활성화, 캡션은 유지 |
| `fixed_reference_step` | digital step 정책을 `fixed_reference`로 명시(현재 기본값) |
| `reuse_awgn_step` | digital 경로가 같은 프레임의 AWGN `(cur_step, cur_snr)`를 재사용 |
| `fixed_step` | 모든 경로의 `cur_step`을 리터럴 상수로 고정(`--fixed-step-value`) |
| `diffusion_bypass_vae_direct` | Canny 재전송/ControlNet/diffusion 전체 생략, 수신 latent를 VAE로 직접 복원 |
| `minimal_denoise` | diffusion noise level을 최소 2개로 제한해 denoising transition 1회만 실행(`--minimal-denoise-steps`, 최솟값·기본값 2) |

## CLI

```bash
# dry-run: 계획만 출력, 아무것도 건드리지 않음
python scripts/diagnose_float32_digital_quality.py \
    --output-root outputs/f32dig_smoke --video-ids 01_person_walk --frames 0 --dry-run

# CPU/mock 구조 검증 (checkpoint/GPU 불필요 — 실제 품질 측정 아님)
python scripts/diagnose_float32_digital_quality.py \
    --output-root outputs/f32dig_smoke --video-ids 01_person_walk --frames 0 \
    --no-models --device cpu

# 서버 실측: 1영상 x 1프레임, 전체 ablation
python scripts/diagnose_float32_digital_quality.py \
    --output-root outputs/f32dig_run --video-ids 01_person_walk --frames 0 \
    --ablations all --device cuda:0

# resume (동일 output-root, run_signature.json 불일치 시 즉시 거부)
python scripts/diagnose_float32_digital_quality.py --output-root outputs/f32dig_run ... --resume
```

주요 옵션: `--video-ids`(comma), `--frames`(`"0"`/`"0,5,9"`/`"0-19"`/`"0-4,10,20-24"`), `--seed`,
`--paths`(subset of `awgn,digital_inprocess,digital_wire`), `--ablations`(`baseline`|`all`|comma list),
`--bit-depth`(기본 32), `--granularity`, `--digital-step-policy`,
`--fixed-reference-snr-db`(기본 10dB; `fixed_reference`의 디코더 기준), `--fixed-step-value`,
`--minimal-denoise-steps`(최솟값·기본값 2; production sampler의 noise level 2개 = denoising transition 1회),
`--no-instrument-tensors`(대규모 다중 프레임 실행에서 tensor 계측 생략),
`--save-tensors`(선택적 `.pt` 저장), `--no-models`(CPU/mock), `--resume`.

### Resume 안전성

이미 완료된 (video, frame, ablation) group을 건너뛰는 것은 항상(플래그와 무관하게) 켜져 있다
(`run_transmission_reduction_eval.py`의 기존 관행과 동일). `--resume`이 실제로 게이트하는 것은 **비어있지
않은 `--output-root`를 재사용해도 되는가**이다 — `--resume` 없이 이미 결과가 있는 `--output-root`를 다시
가리키면 CSV를 중복 기록하는 대신 즉시 거부한다(재현된 "3행→6행" 버그의 수정). `run_signature.json`은 git
commit·**dataset content hash(아래 참고)**·config hash·checkpoint hash·seed·video/frame·ablation·bit-depth·
granularity·digital-step-policy·fixed-reference SNR·**tensor 계측 여부(`--no-instrument-tensors`)**·`--record-patch-index`를
모두 포함하며, 하나라도 다르면 `--resume`이어도 즉시 거부한다.

판정(`verdicts.jsonl`)은 `path_comparison.csv`/`tensor_pair_comparison.csv`와 별도로 `(video, frame,
ablation)`당 한 줄만 누적 기록된다 — 판정은 **디스크에 있는 증거(`path_comparison.csv`의 PSNR/SSIM/LPIPS,
`tensor_pair_comparison.csv`의 digital_inprocess-vs-digital_wire 비교)로부터 매번 다시 계산**되며(이번
실행에서 새로 처리한 group이든, 시작 시 다시 읽어들인 이전 실행의 group이든 동일하게), 그 evidence가 이미
디스크에 있다면 (video, frame) 순회가 진행되는 즉시 판정이 만들어진다. 이 설계는 재현된 회귀 버그(baseline
group의 CSV/tensor-pair 행이 기록된 직후, 판정이 계산되기 전에 SIGINT/SIGTERM이 들어오면 이후 `--resume`이
이미-완료된 baseline group을 건너뛰면서 그 판정을 영구히 잃어버림)를 고친다 — 이제는 baseline group이 언제
디스크에 기록됐는지와 무관하게, 그 evidence가 존재하는 순간 판정이 만들어진다
(`tests/test_float32_digital_diagnostics.py::test_resume_recovers_verdict_lost_to_an_interrupt_right_after_baseline`
가 정확히 이 시나리오를 재현·검증한다).

### provisional/final 판정 — VAE-direct 증거를 기다리는 baseline 판정

`--ablations`에 `diffusion_bypass_vae_direct`가 포함된 실행에서, baseline 판정은 `diffusion_bypass_vae_direct`
group의 evidence가 아직 없으면(이번 실행에서도, 이전 실행에서도 처리되지 않았으면) `status: "provisional"`로
기록되고, evidence가 생기는 즉시(같은 실행 중이든 이후 `--resume`에서든) `status: "final"`로 **재계산**된다 —
`diffusion_bypass_vae_direct`가 애초에 요청되지 않은 실행에서는 기다릴 대상이 없으므로 baseline이 즉시
`final`이다. `final` 판정은 이후 절대 재계산·덮어쓰기되지 않는다(멱등); `provisional` 판정은 evidence가 없는
동안 재실행해도 내용이 같으면 `verdicts.jsonl`에 중복으로 다시 쓰지 않는다(내용이 바뀔 때만 새 줄을 추가하고,
로더는 같은 키의 마지막 줄을 채택하므로 갱신이 안전하게 반영된다). 이는 재현된 회귀 버그(baseline 완료 직후
중단 → provisional 판정 기록 → `--resume`에서 `diffusion_bypass_vae_direct`까지 완료되어도 기존(evidence 없이
계산된) baseline 판정이 그대로 남는 문제)를 고친다
(`tests/test_float32_digital_diagnostics.py::test_stale_baseline_verdict_upgraded_after_interrupted_vae_direct_arrives_on_resume`
가 정확히 이 시나리오를 재현·검증한다).

각 판정은 `evidence_level`도 함께 기록한다. baseline 판정은
`baseline_pending_vae_direct`(provisional) → `baseline_only`(VAE-direct를 요청하지 않은 실행의 final) 또는
`baseline_with_vae_direct`(VAE-direct evidence를 반영한 final)로 구분되며, edge-equalizing 보조 판정은
`auxiliary_edge_equalized`다. 서버 stage 3은 의도적으로 baseline만 실행하고 stage 4/5는 VAE-direct까지 실행하므로,
같은 프레임의 두 final 판정도 evidence 수준이 다를 수 있다. 통합 시 더 풍부한
`baseline_with_vae_direct`를 우선하며, 이 과정에서 verdict가 바뀌는 것은 정상적인 evidence upgrade이지 충돌이 아니다.

### 판정 집계 기준 — baseline·final만 종합 판정에 반영

`serialized_raw_edge`/`awgn_edge_retransmit`(edge-equalizing ablation)는 자체 판정 행을 가지지만
**보조(auxiliary) 증거**다 — 같은 프레임의 baseline 판정과 합산하면 한 프레임의 증거가 여러 번 집계된 것처럼
과대평가된다. `summary.json`의 `verdict_summary`(그리고 `REPORT.md`의 "종합 판정")는 **`ablation == "baseline"`
AND `status == "final"`** 행만 집계하고, `counts.n_baseline_verdicts_provisional`/
`counts.n_auxiliary_edge_equalized_verdicts`로 제외된 건수를 별도로 명시한다 — 보조 증거·provisional 판정
자체는 `verdicts.jsonl`/`REPORT.md`의 (video, frame)별 표에 `ablation`/`status` 열로 온전히 보존되며, 버려지지
않는다.

산출물(`--output-root` 하위): `run_manifest_initial.json`/`run_manifest.json`(commit·argv·config·checkpoint
hash·**dataset content hash**·환경 — `utils/run_manifest.py` 재사용), `run_signature.json`(resume 안전성),
`path_comparison.csv`(경로별 PSNR/SSIM/LPIPS/latency/diffusion step/실패 + AWGN 대비 delta — PSNR/SSIM/LPIPS
전부), `tensor_stage_stats.jsonl`, `tensor_pair_comparison.csv`, `verdicts.jsonl`((video, frame, ablation)당
판정 행 — `ablation`은 `baseline`이거나 `EDGE_EQUALIZING_ABLATIONS`의 하나, `status`는 `provisional`/`final`;
`evidence_level`은 `baseline_pending_vae_direct`/`baseline_only`/`baseline_with_vae_direct`/
`auxiliary_edge_equalized` 중 하나이며,
provisional → final 갱신 시 같은 키로 새 행이 추가될 수 있으므로 파일 자체는 append-only이고, 로더가 키당
마지막 행을 채택해 authoritative 상태를 얻는다), `failed_cases.csv`(non-finite로 중단된 **path별** 행 —
`summary.json`/종료 코드에 쓰이는 실패 건수는 group 수가 아니라 이 CSV의 실제 행 수), `summary.json`,
`REPORT.md`(판정·근거·최초 불일치 stage — `--no-models`/dry-run에서는 "진단 환경 구현 완료, 서버 실측 대기"만
기록하고 원인 결론을 절대 주장하지 않음).

### Dataset content hash

`manifest.csv`만 해싱하면 manifest는 그대로 둔 채 영상 파일만 교체/재인코딩된 경우를 탐지하지 못한다.
`_dataset_content_hash()`는 manifest.csv에 더해 **선택된 영상의 실제 processed 파일**(및 존재하면
caption/GT side file) bytes를 SHA-256으로 함께 해싱해 `run_signature.json`/`run_manifest.json`에 기록한다 —
영상 내용이 바뀌면 manifest.csv가 그대로여도 resume이 즉시 거부된다.

## 서버 단일 실행

```bash
bash scripts/run_float32_digital_diagnostics.sh                # profile=full
bash scripts/run_float32_digital_diagnostics.sh --dry-run
bash scripts/run_float32_digital_diagnostics.sh --profile smoke
bash scripts/run_float32_digital_diagnostics.sh --profile short
bash scripts/run_float32_digital_diagnostics.sh --profile full
bash scripts/run_float32_digital_diagnostics.sh --resume outputs/f32dig_<timestamp>
bash scripts/run_float32_digital_diagnostics.sh --cuda-visible-devices 0
bash scripts/run_float32_digital_diagnostics.sh --profile full --parallel-devices 0,1,2 --fixed-reference-snr-db 10
```

실제 GPU 서버의 `sgdjscc_lab:ptest` 컨테이너처럼 `/opt/ptest/bin/python`을 `python`으로 PATH에 노출하는 환경도
자동 탐지한다. 탐색 순서는 명시적 `PYTHON_BIN` → conda `ptest` → Torch를 import할 수 있는 PATH의 `python` →
`/opt/ptest/bin/python` 및 일반적인 conda 설치 경로이며, 모든 후보는 실제 `import torch` 성공 여부로 검증한다.

### 3-GPU 병렬 실행

`--parallel-devices 0,1,2`는 각 프로세스에 물리 GPU 하나만 `CUDA_VISIBLE_DEVICES`로 노출하고, 프로세스
내부에서는 항상 논리 `cuda:0`을 사용한다. 같은 `(video, frame)`의 AWGN/in-process/wire 경로와 ablation 내부
처리는 한 프로세스에서 순차 실행되므로 경로 비교의 seed·상태 공유·tensor 계측 순서는 바뀌지 않는다. 병렬화
경계는 서로 독립적인 stage/영상으로만 한정한다.

- phase A: stage 3 → GPU 0, stage 4 → GPU 1, stage 5 → GPU 2 동시 실행
- phase B: stage 6의 일반 움직임/semantic 변화/scene cut 영상을 GPU 0/1/2에 하나씩 배치
- stage 6 출력: `stage6_core_conditions/worker_00_normal_motion/`, `worker_01_semantic_change/`,
  `worker_02_scene_cut/`
- worker별 output root와 log가 분리되어 CSV/JSONL 동시 쓰기가 없고, 모든 worker 종료 후에만 stage 7 실행
- `execution_plan.json`에 순차/병렬 모드, commit, profile, 물리 GPU 배치, seed, dataset 경로,
  fixed-reference SNR를 보존한다.
  `--resume`은 계획이 완전히 동일할 때만 허용하므로 순차 결과와 병렬 결과를 섞지 않는다.
- SIGINT/SIGTERM은 활성 worker에 전달되고, 완료된 `(video, frame, ablation)` group은 worker별 resume 규칙으로
  건너뛴다.

full profile에서는 stage 4의 12개 ablation, stage 5의 다중 프레임, stage 6의 3개 영상이 계산량의 대부분이므로
3-GPU 병렬 실행이 유리하다. smoke profile은 병렬 초기화 비용의 비중이 상대적으로 크지만 GPU 가시성·worker
분리·통합 동작을 먼저 검증하는 용도로 사용한다.

stage 순서(항목별 `--output-root` 하위 디렉터리로 분리):

1. preflight — git commit provenance, dataset manifest, checkpoint 4종, 디스크 여유, GPU/CUDA/NVML
   (`--device cpu`면 GPU 검사 생략)
2. 관련 테스트(`tests/test_float32_digital_diagnostics.py` 등) + dry-run
3. `stage3_single_frame_paths/` — 1영상(`01_person_walk`) x 1프레임, 3경로 + tensor 계약 검사
4. `stage4_single_frame_ablations/` — 동일 (영상, 프레임), 전체 ablation
5. `stage5_paired_frames/` — 1영상 x N프레임(`smoke`=2, `short`=20, `full`=20) paired 진단
   (`baseline` + `diffusion_bypass_vae_direct`)
6. `stage6_core_conditions/` — 3영상(`01_person_walk` 일반 움직임, `07_person_enter` semantic 변화,
   `09_scene_cut_chair_car` scene cut) x N프레임(`smoke`=3, `short`=10, `full`=100), `baseline`만,
   tensor 계측 생략(`--no-instrument-tensors`, 규모상 metrics만). 병렬 모드에서는 영상별 worker 하위 디렉터리로 분리
7. 결과 검증 + 산출물 SHA-256 해시 + `INTEGRATED_REPORT.md`(각 stage의 `summary.json`/`verdicts.jsonl`을
   실제로 읽어 stage별 dominant verdict·판정 개수·실패 건수 표와 전체 통합 판정을 만든다 — 파일 해시 목록만이
   아니다):
   - 먼저 각 stage의 append-only `verdicts.jsonl`을 `(video, frame, ablation)`별 **마지막 행**으로 축약한 뒤 stage 간
     중복을 제거한다. 따라서 provisional → final로 이미 승격된 행을 per-stage provisional 건수에 다시 세지 않는다.
   - stage3과 stage4/5가 같은 (video, frame, baseline)을 다룰 때는 `evidence_level` 우선순위
     (`baseline_with_vae_direct` > `baseline_only` > `baseline_pending_vae_direct`)로 가장 풍부한 판정 하나를 채택한다.
   - "overall" dominant verdict는 **`ablation == "baseline"` AND `status == "final"`** 행만 집계한다 —
     `serialized_raw_edge`/`awgn_edge_retransmit` 보조 증거는 별도 "auxiliary evidence" 절에, provisional
     baseline 판정은 카운트만 별도로 보존되며 어느 쪽도 dominant verdict 합산에 섞이지 않는다.
   - 같은 키(`(video, frame, ablation)`)에 대해 **같은 `evidence_level`**에서 다른 stage가 **다른** verdict를
     기록했다면(재현성 이상 징후) 조용히
     마지막 값으로 덮어쓰지 않고 `## conflicts` 절에 명시적으로 나열하며, python이 종료 코드 3으로 끝나
     `STAGE_FAILURES`가 증가한다(그래도 `INTEGRATED_REPORT.md` 자체는 항상 끝까지 작성됨 — 실패 처리와
     리포트 작성은 서로 배타적이지 않다). 더 높은 `evidence_level`로의 변화는 verdict가 달라져도 충돌이 아니라
     정상적인 승격으로 처리되어 더 풍부한 판정을 채택한다.

불필요한 ablation Cartesian product는 만들지 않는다 — ablation 전체 스윕은 stage 4(1영상 x 1프레임)로만
한정하고, 다중 프레임/다중 영상 stage는 `baseline`(+ stage 5의 `diffusion_bypass_vae_direct`)만 실행한다.

- `--resume`은 **명시적으로 지정했을 때만** 매 stage 호출에 전달된다 — `--output-root`를 준 것만으로는
  전달되지 않고, 디렉터리가 이미 존재한다는 사실만으로도 전달되지 않는다. 새 실행이 기존 디렉터리를 가리키면
  각 stage의 `diagnose_float32_digital_quality.py` 자신이 이를 거부한다(위 "Resume 안전성" 참고) — 셸이
  암묵적으로 모든 실행을 "resume"으로 취급하지 않는다.
- python 인터프리터 탐색: `PYTHON_BIN` 환경변수 명시 > conda `ptest` env 활성화(conda가 PATH에 있을 때) >
  Torch를 import할 수 있는 PATH의 `python` > `/opt/ptest/bin/python` >
  `~/anaconda3`/`~/miniconda3`/`~/miniforge3`/`/opt/conda`/`/usr/local/anaconda3`의 `envs/ptest/bin/python`
  순으로 시도 — 매 후보는 실제로 `import torch`가 성공하는지 검증한 뒤에만 채택한다(비대화형 셸에서 conda가
  PATH에 없어 시스템 python으로 조용히 넘어가는 문제의 수정). 전부 실패하면 `PYTHON_BIN`을 직접 지정하라는
  메시지와 함께 즉시 종료한다.
- 매 stage(2~6)의 stdout/stderr·시작/종료 시각·소요 시간(초)·종료 코드가
  `$OUTPUT_ROOT/stage_logs/<stage_name>.log`에 보존된다(터미널에도 동시에 출력 — `tee`). 같은 `--output-root`로
  재시도할 때마다 로그를 **덮어쓰지 않고 이어붙인다**(`===== attempt at <timestamp> =====` 구분선으로 시도별
  구간을 나눔) — 이전 시도의 로그가 사라지지 않는다.
- stage 7(`INTEGRATED_REPORT.md` 생성) 자체가 실패하면(예: 어느 stage의 `summary.json`이 손상됨, 또는 stage
  간 판정 conflict 발생) 이는 `STAGE_FAILURES`에 정상적으로 반영되고, "wrote ..." 성공 메시지는 실제로 파일이
  쓰였을 때만 출력된다 — python 실행이 실패했는데도 다음 줄에서 "성공"이라고 보고하지 않는다.
- preflight 실패 → 즉시 종료(아무 stage도 실행되지 않음)
- 독립 stage(3~7) 실패 → 기록 후 계속 진행, 최종 exit code는 non-zero(3)
- SIGINT/SIGTERM → 현재 실행 중인 모든 병렬 worker에 TERM을 전달하고, Python 단계가 자체적으로
  manifest/summary/report를 저장한 뒤 종료 코드 130으로 끝나면 셸 드라이버는 나머지 phase를 건너뛰고 exit 130 —
  동일 `--output-root`와 실행 모드·GPU 배치로 `--resume` 재실행
- OOM 무한 재시도 없음 — 매 stage는 정확히 한 번만 실행되고, 재시도는 항상 사용자가 명시적으로 재실행(선택적
  `--resume`)해야 함

## 상태

**10dB `fixed_reference` full 실 GPU 검증 완료.** commit `c5721cb`의 3-GPU full은
모든 stage exit 0, 실패·NaN/Inf·conflict 0건으로 완료됐다. 3 core condition의 300프레임에서
digital wire는 AWGN 대비 PSNR `+0.721dB`, SSIM `+0.00552`, LPIPS `-0.00223`이었고,
`-1dB` 이하 PSNR 저하는 0/300이었다. in-process/wire 최대 PSNR 차이는 `0.000752dB`,
wire round-trip은 300/300 bit-exact였다. 따라서 품질 저하 원인은 float32 transport가 아니라
60dB decoder-step 정책이었으며 10dB 정책으로 해소됐다. instrumented baseline 20/20과
stage 6 metric-only 300/300을 `no_issue_detected`로 분리 집계하고, auxiliary 중립 label·tolerance를
반영했다. 핵심 artifact 50개·원본/보정 report·checksum도
[`results/` registry](https://github.com/SangukBae/sgdjscc_lab/tree/3ef041f14bff2e3d7d0a686f6bf29c61964fe034/results/float32_digital_normalization_full_20260827/README.md)에 고정했다.
남은 작업은 10dB 양자화 operating point 재평가다.

## 관련 문서

- [docs/experiments/2026-08-26_transmission_normalization.md](../experiments/2026-08-26_transmission_normalization.md) — float32 digital 품질 저하가 처음 관측된 실험
- [docs/experiments/2026-08-28_float32_digital_step_normalization.md](../experiments/2026-08-28_float32_digital_step_normalization.md) — 10dB step 정상화 3-GPU short 실측
- [docs/experiments/2026-08-28_float32_digital_step_normalization_full.md](../experiments/2026-08-28_float32_digital_step_normalization_full.md) — 10dB step 정상화 3-GPU full 실측
- [docs/protocols/transmission_normalization.md](./transmission_normalization.md) — 전송 정상화 실행 절차(이 harness가 재사용하는 run manifest/seed/resume 패턴의 출처)
- [docs/architecture/tx_rx_contract.md](../architecture/tx_rx_contract.md) — Tx/Rx 계약
- [results/float32_digital_normalization_full_20260827/](https://github.com/SangukBae/sgdjscc_lab/tree/3ef041f14bff2e3d7d0a686f6bf29c61964fe034/results/float32_digital_normalization_full_20260827/README.md) — full 핵심 결과와 checksum 보존본
- [docs/current/roadmap.md](../current/roadmap.md) §1 — 다음 10dB 양자화 재평가
