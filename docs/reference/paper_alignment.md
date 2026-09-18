---
status: active
updated: 2026-09-09
owner: ETRI SGD-JSCC 연구팀
source_commit: fd2426a
supersedes:
---

> [← 문서 색인](../README.md)

# 논문 정합 정리

- 역할
  - 논문 정합성 단일 기준
  - 원본과 동일한 부분 구분
  - 근사·확장·미구현 구분

- 대상 논문
  - *Semantics-Guided Diffusion for Deep Joint Source-Channel Coding in Wireless Image Transmission*
  - *LGVSC: A Large-Model-Driven Generative Video Semantic Communication Framework*
  - 제안 모델: SAVER-JSCC

## 큰 그림

- **추론 경로**는 원본 `SGDJSCC/` forward를 재사용하는 `paper-faithful` 경로다.
- 비동일 범위
  - 학습 scaffold
  - 채널 확장
  - 평가 체계
  - 분류: paper-like·scaffold·ETRI 확장 혼합
- `paper_mode: true`는 논문 재현 경로만 허용하도록 non-faithful 대체물을 차단한다.
- SAVER-JSCC는 두 논문의 faithful reproduction이 아니라 ETRI 신규 제안 구조다.
- SAVER 핵심 모델의 현재 상태는 `PROTOTYPE_IMPLEMENTED_UNTRAINED`다. 기존 extension,
  SV0 Oracle prompt 결과 또는 CPU test를 SAVER 학습 성능으로 재분류하지 않는다.
- SV0/G2 Oracle ABSENT Pilot는 runner 무결성은 통과했지만 Oracle source-paired H_add
  효과 gate가 `NOT_PASSED`다. 동결 계획상 Stop Track이며 기존 SAVER contribution의
  formal 학습·논문 claim을 진행하지 않는다.

## 원본 코드 vs `sgdjscc_lab`

| 항목 | 원본 `SGDJSCC/` | `sgdjscc_lab` |
|---|---|---|
| 진입점 | `inference_one.py` 중심 | `scripts/infer_images.py` |
| config | script 내부 결합 | YAML + CLI override |
| 채널/가이드/평가 | 한 파일에 섞임 | `channels/`, `guidance/`, `evaluators/`로 분리 |
| 추론 알고리즘 | monolithic | 동일 연산 계약을 목표로 한 모듈식 래핑 |
| 원본 수정 | 직접 수정 필요 | `SGDJSCC/`는 읽기 전용, 확장은 `sgdjscc_lab/`에 구현 |

- 보존 블록
  - VAE encode·decode
  - scaling `15.45`
  - AWGN
  - blind SNR 예측
  - step matching
  - canny·edge 조건화
  - MDTv2·ControlNet 복원

## 충실도 분류

- **paper-faithful**: 공개 코드/논문과 수치 또는 구조가 사실상 일치
- **paper-like**: 의도와 구조는 같지만 일부 세부값·구현이 근사
- **scaffold**: 배선과 인터페이스는 있으나 학습된 수치나 완성형 동작은 미보장
- **ETRI 확장**: 논문에 없고 과제 목적을 위해 추가한 기능
- **SAVER prototype**: [SAVER 단일 기준](../current/saver_jscc_model_plan.md)에 따라
  module/tensor pipeline은 구현됐으나 학습·formal 검증되지 않은 제안 구조

## 핵심 정합 표

| 항목 | 상태 | 충실도 |
|---|---|---|
| 추론 forward-pass 전반 | 원본 재사용 | paper-faithful |
| step matching / blind SNR / VAE scaling | 구현 완료 | paper-faithful |
| MDTv2 masked+unmasked DM 구조 | stage runner에 반영 | paper-like |
| ControlNet freeze 정책 | 구조 반영 | paper-like |
| MuGE 기반 edge 경로 | 구조 반영 | paper-like → faithful structure |
| edge codec 전용 링크 | 학습 stage 포함 | paper-like |
| MMSE equalization / fading 배선 | 연결·송신전력 기준 noise floor 보정, CPU 회귀 | paper-like(실수 gain 기준) / scaffold |
| complex phase / joint CSI | 일부 필드·연산만 | 부분/미구현 |
| FID / SRS / temporal / packet 기반 평가 | 논문 밖 확장 포함 | ETRI 확장 |

## LGVSC와 SAVER 정합 경계

| 항목 | LGVSC-inspired 현재 대응 | SAVER 목표 | 현재 판정 |
|---|---|---|---|
| keyframe/segment 선택 | PSSS/SKEM | JASR의 visual/state 공동 budget action | tensor prototype 구현, 미학습 |
| side information | caption + motion residual→Wan prompt bridge | signed entity/event token | generic motion/semantic delta와 receiver-ledger prompt bridge 구현; spatial adapter는 미구현 |
| variable-length generation | terminal keyframe + explicit temporal-shape DSA | VREM state와 SM-DiT가 GOP 간 직접 연결 | 길이별 VAE temporal plan과 state-carrying pipeline 구현, real model 미검증 |
| receiver memory | persistent neural memory 없음 | versioned identity/render/negative dual bank | CPU prototype 구현, 미학습 |
| diffusion condition | prompt/keyframe 중심 | channel AdaLN + active/negative signed block operation | adapter/hook bridge 구현, real Wan 미검증 |
| rate control | fixed/proxy SKEM과 offline 선택 | learned JASR, positive/negative/protection common budget | hard/soft budget router 구현, 미학습 |

PSSS, SKEM, segment-length interface 또는 negative prompt만 사용한 결과는 SAVER 결과가
아니다. SAVER checkpoint에는 SAT/VREM/SM-DiT/JASR 중 실제 포함된 module과 architecture
fingerprint를 기록한다.

## `paper_mode`

- `paper_mode: true`는 논문 재현 경로를 강제한다.

- auto-caption, `filename` caption source 차단
- Canny stand-in 차단, MuGE sidecar 요구
- `shared_vae` edge transport 차단, `edge_jscc` 경로 요구
- Stage 3 `edge_jscc`는 학습된 edge codec checkpoint를 요구
- Stage 1 JSCC는 MSE-only가 아니라 MSE + patch-GAN 구조를 요구
- zero-vector CFG null 차단, learned null token 요구
- 논문 미공개값은 `paper_assumed_hparams`에 명시하고 실제 `train.*` 값과 일치해야 함
- 확장 기능(Phase 4/5, packet, regeneration 등) 비활성 요구
- eval metric set을 논문 보고 set에 맞춤

- 즉, 확장 기능을 지우는 것이 아니라 **논문 실험과 섞이지 않게 guardrail을 거는 것**이다.

## 하이퍼파라미터 출처

- Ground truth 우선순위
  1. 공개 `SGDJSCC/` 코드
  2. 논문 표
  3. 미공개 값에 대한 명시적 assumption

| 항목 | repo 선택 | 근거 |
|---|---|---|
| `diffusion_step=50`, `guidance_scale=4.0`, `controlnet_scale=0.3` | 유지 | 공개 코드 confirmed |
| backbone hidden size 512 / timestep embedding 256 | 유지 | 공개 코드 confirmed |
| JSCC stage 기본 SNR 10 dB | 유지 | 논문 + 공개 코드 관례 |
| `cfg_dropout_prob=0.1`, `lr=1e-4`, `weight_decay=1e-5` | `paper_assumed_hparams`에 분리 | 논문 미공개 |
| Stage-1 `gan.weight=0.5`, hinge PatchGAN 설정 | `paper_assumed_hparams`에 분리 | 논문 미공개 |
| edge codec ViT / multi-SNR range 0~20 dB | recent faithful approximation | 공개 exact WITT 재사용 불가 |

## 학습 경로의 주요 비등가

- Stage 1
  - 기본: MSE + patch-GAN
  - 가정값: GAN weight·discriminator 세부값
  - MSE-only: ablation
- Stage 3
  - baseline: `edge_jscc`
  - ablation: `shared_vae`
  - `paper_mode`: 학습된 `edge_codec` checkpoint 필수
- `end_to_end_ft`는 논문 baseline이 아니라 추가 실험이다.
- 논문의 대규모(~14M pair, 250k step) 데이터/스케줄은 repo에 번들되지 않았다.
- complex transport와 joint CSI는 layer 수준 scaffold이지 e2e faithful 재학습 경로는 아니다.

## 검증 상태

- 단위/통합 테스트 기준으로 paper-mode 경로와 주요 배선은 검증됨
- AWGN·step matching 등 구성요소 수준의 불변성 회귀는 검증됐지만, 원본
  `SGDJSCC/inference_one.py`와 실제 checkpoint를 사용한 전체 추론 결과의 종단간
  byte-parity artifact는 아직 없다. 따라서 저장소 전체 경로를 `byte-identical`로
  주장하지 않는다.
- real-model smoke 학습과 일부 multi-GPU 경로는 별도 검증 문서가 있음
- 실제 FID 수치, large-scale DM 재현, water-filling 실수치 등은 체크포인트·데이터·GPU에 의존
- G2 negative result는 prompt-only Oracle control의 한계이며 SAVER prototype의 학습
  성능이 아니다. 상세 수치는 [G2 결과](../experiments/2026-09-09_negative_semantics_g2_oracle_absent_pilot_results.md)에 고정했다.

## 관련 문서

- [../current/saver_jscc_model_plan.md](../current/saver_jscc_model_plan.md) — 신규 모델 구조와 claim 경계
- [../protocols/training.md](../protocols/training.md) — 학습 CLI + real-model smoke 검증
- [framework_file_roles.md](./framework_file_roles.md)
- [../architecture/tx_rx_contract.md](../architecture/tx_rx_contract.md) — 채널 조건화 설계(구 phase5)
