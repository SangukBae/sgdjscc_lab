---
status: completed_single_video_development_evidence
date: 2026-09-10
scope: real InternVL2-8B + SGD-JSCC + DSA + Wan FLF2V, 100-frame HQ reconstruction
code_state: main@1708035 plus working-tree LGVSC alignment changes
---

> [← 문서 색인](../README.md)

# LGVSC 정렬형 전체 모델 고품질 100-frame 복원

## 판정

- **최종 영상 복원: 완료**
- **실제 모델·GPU 실행·100-frame decode: 통과**
- **직접 프레임 화질 측정: 완료**
- **단일 영상 개발 검증: 완료**
- **matched-rate·다중 영상·논문 성능 근거: 미확보**

RTX 4080 16 GB 한 장에서 real paired-image InternVL PSSS, SGD-JSCC keyframe
복원, terminal keyframe, explicit temporal-shape DSA, temporal side-information
prompt bridge, Wan FLF2V 양방향 생성을 연결해 `01_person_walk.mp4` 100프레임을
복원했다. 최종 산출물은 512×256, 10 fps, H.264, 10초이며 100/100프레임
decode를 통과했다.

초기 전체 실행의 마지막 짧은 segment에서 5-frame Wan latent 붕괴를 발견했다.
동일 입력·seed·50-step 조건에서 DSA 최소 내부 길이를 13프레임으로 올린 대조가
정량·육안 모두 우세해 frame 97·98을 교체한 `v3`를 최종 결과로 채택했다. 따라서
`v3`는 한 번의 clean full run이 아니라 **전체 v2 실행 + 검증된 terminal-segment
repair** 산출물이며, 이 사실을 `repair_provenance.json`에 보존했다.

## 하드웨어와 품질 우선 설정

| 항목 | 설정·관측 |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 16 GB, power limit 320 W |
| 입력/생성 해상도 | 원본과 동일한 512×256; 후처리 upscale 없음 |
| SGD-JSCC diffusion | 50 steps |
| PSSS | `OpenGVLab/InternVL2-8B`, exact revision `6fb9ad6924f69424e57fab2ab061d707688f0296`, int8 |
| 영상 생성 | `Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers`, BF16, 50 steps, guidance 5.0 |
| Wan 메모리 전략 | sequential CPU offload; Wan 자체는 양자화하지 않음 |
| 안정화된 Wan 구간 | GPU util 약 85–93%, VRAM 약 6.4–6.7 GB |
| PSSS 단계 | VRAM 약 12.5–13.4 GB, 완료 후 backend 해제 |
| host memory 관측 | RAM 약 47–51 GB, swap 약 15 GB 사용 |

14B BF16 모델 전체는 16 GB VRAM에 동시에 올릴 수 없다. 따라서 지속적인 100%
GPU 사용률보다 BF16 품질을 보존하는 sequential offload를 선택했다. 첫 block page-in
구간은 CPU/RAM/PCIe 병목이 있고 이후 denoising은 약 8초/step으로 안정화됐다.

사용한 고품질 설정은
`configs/experiments/lgvsc_1c/etri_lgvsc_1c_skem_dsa_psss_rtx4080_hq.yaml`이다.
현재 설정은 짧은 terminal span에도 `min_model_frames=13`을 사용한다.

## 실행 구조

기본 100-frame 실행 명령은 다음과 같다.

```bash
SGDJSCC_RUN_ROOT=outputs/lgvsc_alignment_hq_full_512x256_step50_20260910_v2 \
SGDJSCC_LGVSC_WORKER_PYTHON=/home/sangukbae/anaconda3/envs/semantic-diffusers/bin/python \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=28 PYTHONPATH=src \
/home/sangukbae/anaconda3/envs/ptest/bin/python -u scripts/evaluate_video.py \
  --config configs/experiments/lgvsc_1c/etri_lgvsc_1c_skem_dsa_psss_rtx4080_hq.yaml \
  --input data/etri_video_eval/processed/01_person_walk.mp4 \
  --captions data/etri_video_eval/captions/01_person_walk.txt \
  --device cuda:0 --diffusion-step 50 --save-video --profile
```

기본 실행은 19:13:10 KST에 시작해 20:47:19에 끝나 wall time 약 1시간
34분 9초가 걸렸다. InternVL PSSS 사전 선택은 약 8분 46초였고, 이후 9개 Wan
segment worker가 모두 `status=ok`로 끝났다. terminal 13-frame repair는 같은 GPU에서
525.628초가 추가로 걸렸다. 품질 평가 시간을 제외한 최종화 누적 wall work는 약
1시간 42분 55초다.

첫 `v1` 시도는 nested `_defaults_`를 사용해 config composition에서 GPU 실행 전에
실패했으며 유효 결과가 아니다. self-contained 설정으로 실행한 `v2`가 전체 실행
근거이고, terminal repair를 반영한 `v3`가 최종 영상이다.

## 실제 실행 계약 확인

| 항목 | 결과 |
|---|---|
| 입력/출력 프레임 | 100 / 100 |
| keyframes | `[0, 12, 24, 36, 48, 60, 72, 84, 96, 99]` |
| segment / generated frames | 9 / 90 |
| real InternVL PSSS score | 81개 |
| PSSS threshold 발동 keyframe | 0개 |
| max-length / terminal keyframe | 8개 / 1개 |
| Wan backend | real FLF2V-14B, mock 0 |
| conditioning | 90/90 bidirectional, caption 사용 90/90 |
| temporal side information | 사용 90/90 |
| DSA schema | `lgvsc_dynamic_semantic_adapter_v1` 90/90 |

이 영상은 의미 변화가 작아 InternVL score가 threshold 0.35를 넘지 않았다. 따라서
InternVL은 실제로 81번 비교됐지만 keyframe 위치는 12-frame 최대 간격과 마지막
프레임 강제 규칙이 정했다. 이는 “real PSSS 실행” 근거이지 “PSSS가 중요한 장면을
선택해 품질을 높였다”는 근거는 아니다.

앞의 8개 span은 DSA가 13 model frames, latent temporal dimension 4, padding 0을
선택했다. 마지막 `[96, 99]` span은 최종 설정에서 같은 13 model frames와 latent
dimension 4를 사용하고 원본 offset 1·2를 Wan clip 위치 4·8에 endpoint-preserving
mapping했다. 생성 metadata 전체에서 `mock=false`, `used_side_info=true`,
`conditioning_mode=bidirectional`을 확인했다.

## 직접 프레임 화질

원본 추출 프레임과 출력 프레임을 같은 512×256 해상도에서 비교했다. 전체
`recon` 평균은 전송 keyframe 10장을 포함하므로, 생성기 자체 판단에는
`generated` 90장 평균을 우선 사용한다.

| 대상 | n | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP image-image ↑ |
|---|---:|---:|---:|---:|---:|
| 최종 generated-only | 90 | 22.6156 | 0.7622 | 0.2731 | 0.9063 |
| 최종 recon 전체 | 100 | 23.7484 | 0.7787 | 0.2584 | 0.9070 |

terminal repair 전후 비교는 다음과 같다.

| frame | 상태 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP ↑ |
|---:|---|---:|---:|---:|---:|
| 97 | 5-frame 내부 clip | 10.9683 | 0.2856 | 0.7855 | 0.6447 |
| 97 | 13-frame 내부 clip | 25.7225 | 0.8522 | 0.1777 | 0.9577 |
| 98 | 5-frame 내부 clip | 14.0271 | 0.4937 | 0.7181 | 0.6503 |
| 98 | 13-frame 내부 clip | 24.1848 | 0.8332 | 0.2149 | 0.9535 |

repair 때문에 generated-only 평균도 PSNR 22.3388→22.6156, SSIM
0.7521→0.7622, LPIPS 0.2854→0.2731, CLIP 0.8994→0.9063으로 모두 개선됐다.

대표 generated frames 6·30·54·78·97·98을 원본과 나란히 검사했다. 보행자의
정체성, 남색 외투, 벽·관목·보도 구조는 보존됐다. 생성 영상 특성상 정확한 보행
pose와 화면 내 위치에는 원본 대비 차이가 있고 일부 구간 경계에서 질감·밝기 변화가
남는다. 마지막 두 프레임의 심한 네온색/구조 붕괴는 repair 후 제거됐다.

## 무결성과 산출물

최종 run root:
`outputs/lgvsc_alignment_hq_full_512x256_step50_min13_20260910_v3`

최종 결과 디렉터리:
`outputs/lgvsc_alignment_hq_full_512x256_step50_min13_20260910_v3/etri_video_eval/manual_lgvsc_1c_skem_dsa_psss_rtx4080_hq`

- `recon.mp4`: H.264/yuv420p, 512×256, 10 fps, 10.0초, 100/100 decode,
  SHA-256 `bf7d5f4aea4ba48c4091dda067e0afa2a3d3c2596d81829c03b896ac06f252d1`
- `keyframes.json`: SHA-256
  `6203c704922ee5764ba0059783fca83999730cc5ee1d1c3a54bab47b5c0cbe98`
- `segments.json`: SHA-256
  `0998798d6364b91928c91d29fdbdb3105bb168231d3e85da4cec26d136e9a342`
- `frame_quality_summary.json`: SHA-256
  `08225d926692c0eaf75b0d9f315413de62d7d484de001cd0a9c8d2f21ae9640a`
- `repair_provenance.json`: SHA-256
  `66aef21bdb549e1ec3ca79f056b102858a51f29943cd2d499f9868d7b2f0ed34`
- 코드·설정·품질 평가 도구 회귀: **1749 passed**, 기존 nested-tensor warning 4건

v2의 semantic temporal CSV와 profile은 `base_v2_*` 이름으로 보존했다. frame
97·98 교체 후 semantic packet/verification record를 다시 만들지는 않았으므로 해당
CSV를 v3 측정치로 제시하지 않는다. 반면 keyframe 구조, 전송 의사결정 및 188 대
709의 proxy unit accounting은 repair로 바뀌지 않았다. exact-byte matched-rate
결과로 해석해서는 안 된다.

## 주장 범위와 다음 검증

이번 결과는 “현재 한 장의 RTX 4080으로 개선된 LGVSC 정렬형 전체 경로가
100-frame 영상을 실제 복원하며, 50-step source-resolution 출력이 식별 가능한 품질을
낸다”는 개발 근거다. 한 영상·한 seed 결과이며 다음을 입증하지 않는다.

- LGVSC 논문 수치 재현 또는 기존 방법 대비 우월성
- PSSS, terminal keyframe, DSA, side-information 각각의 독립 효과
- 동일 실제 전송 byte에서의 rate-quality 우월성
- 10개 영상·다중 seed 일반화와 통계적 유의성

다음 formal 단계는 같은 backbone·seed·해상도·50-step 조건에서
`SKIM+SFA`, current profile, terminal/side-info/DSA ablation을 동일 실제 전송 byte로
비교하고, 짧은 segment에는 13-frame 안정성 하한을 공통 적용하는 것이다.
