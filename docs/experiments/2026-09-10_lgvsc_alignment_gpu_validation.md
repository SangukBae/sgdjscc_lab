---
status: completed_integration_smoke_quality_not_passed
date: 2026-09-10
scope: real InternVL2-8B + SGD-JSCC + DSA + Wan FLF2V, 14-frame smoke
code_state: main@1708035 plus working-tree LGVSC alignment changes
---

> [← 문서 색인](../README.md)

# LGVSC 정렬형 전체 모델 GPU 통합 검증

## 판정

- 실행 정합: **통과**
- 실제 모델 사용: **통과**
- 16 GB RTX 4080 수용성: **통과**
- 영상 복원 품질: **미통과**
- 전체 100-frame·matched-rate·논문 수치 재현: **미실행**

이번 결과가 입증하는 범위는 real InternVL PSSS에서 선택한 terminal-keyframe GOP를
SGD-JSCC로 복원하고, DSA 및 temporal side-information을 실제 Wan FLF2V 호출에
전달해 MP4를 생성할 수 있다는 것이다. 64×64/4-step smoke의 품질은 연구용 영상
복원 결과로 사용할 수 없다.

## 환경 준비

- GPU: NVIDIA GeForce RTX 4080 16 GB
- main environment: `ptest`, Python 3.9, PyTorch 2.1.0/CUDA 11.8
- 추가 패키지: `accelerate==0.34.2`, `sentencepiece==0.2.0`,
  `bitsandbytes==0.43.3`, `psutil==6.0.0`
- InternVL: `OpenGVLab/InternVL2-8B`, revision
  `6fb9ad6924f69424e57fab2ab061d707688f0296`, 16.15 GB
- Wan worker: `semantic-diffusers`; 기존 로컬 I2V/FLF2V 14B cache 사용
- InternVL은 8-bit로 로드하고 PSSS 완료 뒤 해제한다. Wan은 sequential CPU
  offload를 사용하므로 두 대형 모델이 GPU에 동시에 상주하지 않는다.

InternVL 단독 pair smoke는 12.04초, CUDA peak allocated 10,581 MiB였고 release 후
reserved memory는 20 MiB였다. 통합 실행 중 `nvidia-smi`로 관측한 GPU 사용량은
InternVL 단계 약 12.5 GB, Wan 단계 약 6.4 GB였다. Wan 단계에서 system RAM 약
49 GiB와 swap 약 15 GiB가 사용됐으므로 더 큰 해상도의 여유는 별도 검증해야 한다.

## 실행

입력은 `01_person_walk.mp4`의 앞 14프레임이고 출력 충돌을 피하기 위해 versioned
run root를 사용했다.

```bash
SGDJSCC_RUN_ROOT=outputs/lgvsc_alignment_gpu_validation_20260910_v2 \
SGDJSCC_LGVSC_WORKER_PYTHON=/home/sangukbae/anaconda3/envs/semantic-diffusers/bin/python \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
/home/sangukbae/anaconda3/envs/ptest/bin/python -u scripts/evaluate_video.py \
  --config configs/experiments/lgvsc_1c/etri_lgvsc_1c_skem_dsa_psss.yaml \
  --input data/etri_video_eval/processed/01_person_walk.mp4 \
  --captions data/etri_video_eval/captions/01_person_walk.txt \
  --device cuda:0 --max-frames 14 --save-video --profile
```

최초 `v1` 시도는 exact revision으로 내려받은 InternVL cache를 오프라인에서 `main`으로
조회해 모델 계산 전에 실패했다. 설정과 loader에 revision 전달을 추가하고 새로운
`v2` root에서 재실행했다. `v1`은 유효 결과가 아니다.

## 실행 결과

| 항목 | 실측 |
|---|---:|
| 전체 wall time | 약 4분 21초 |
| PSSS 사전 선택 | 약 71초 |
| temporal pipeline profile | 179.52초 |
| Wan FLF2V worker | 153.754초 |
| PSSS keyframes | `[0, 12, 13]` |
| real PSSS 평가 수 | 10 |
| 생성 inter-frame | 11 |
| 출력 | H.264, 512×256, 10 fps, 14 frames |

계약 확인 결과는 다음과 같다.

- `psss_backend_kind=real`, 모든 score에 InternVL multi-image single-call caption과
  실제 `P(Yes)`/`P(No)` evidence가 존재한다.
- frame 12는 `max_segment_length=12`, frame 13은 `terminal_frame` 이유로 선택됐다.
- Wan backend는 mock이 아닌 `Wan2.1-FLF2V-14B-720P-Diffusers`였다.
- segment span 13에 대해 DSA가 `model_num_frames=13`,
  `latent_temporal_dim=4`, padding 0을 선택했다.
- 생성 프레임 11개 모두 `used_side_info=true`이며 semantic/motion 정보를 positive와
  negative prompt로 소비했다.
- traceback, CUDA OOM, worker error가 없고 14 PNG와 H.264가 모두 decode된다.
- 환경·loader 수정 후 전체 회귀는 **1745 passed**, 기존 Transformer
  nested-tensor warning 4건만 발생했다.

## 지표와 품질 경계

| 지표 | 값 |
|---|---:|
| temporal SRS | 0.279957 |
| SRS flicker | 0.043806 |
| object identity consistency | 0.670330 |
| temporal hallucination rate | 0.349778 |
| PTC | 0.218669 |
| SFR | 0.310440 |
| overhead reduction | 0.566176 |

중간 생성 프레임을 육안 확인했을 때 보행자와 배경의 식별 가능한 구조가 대부분
붕괴했다. 이는 worker가 내부적으로 64×64, 4 inference step만 사용한 자원 smoke이기
때문이며 최종 PNG 크기 512×256은 후처리 resize 결과다. 따라서 overhead reduction을
품질 보존 전송 이득으로 해석하거나 이번 결과를 영상 복원 성능 개선으로 보고하면 안 된다.

## 산출물

유효 run root:
`outputs/lgvsc_alignment_gpu_validation_20260910_v2/etri_video_eval/manual_lgvsc_1c_skem_dsa_psss`

- `recon.mp4` SHA-256:
  `90a8d178b503ec86294baaa9afc78315370073a33ebc31c66d8dfb57809d2465`
- `keyframes.json` SHA-256:
  `d3657fb74c492d68d9e3c84c13200456fc34912376b1e37a1b683c47629fe666`
- `segments.json` SHA-256:
  `eb4f56042500ed8f3f0d653530327cbc863292d48ed20376153c1c7090f7df53`

후속 source-resolution 512×256/50-step 100-frame 실행과 short-segment 안정화 결과는
[고품질 전체 복원 기록](./2026-09-10_lgvsc_alignment_hq_full_reconstruction.md)에
정리했다. 이 문서의 64×64/4-step 품질 미통과 판정은 smoke 자체의 역사 기록으로
유지한다.
