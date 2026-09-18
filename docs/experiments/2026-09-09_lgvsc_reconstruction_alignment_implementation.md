---
status: implemented_real_gpu_smoke_verified_quality_not_passed
date: 2026-09-09
scope: LGVSC-inspired video reconstruction alignment
---

> [← 문서 색인](../README.md)

# LGVSC 영상복원 정합 개선 구현 기록

## 결론

영상복원에 직접 연결되는 네 경로를 `skem_dsa_psss` 프로파일에 구현했다.

1. 마지막 원본 프레임을 terminal keyframe으로 강제해 모든 semantic segment에
   복원된 시작/끝 keyframe을 제공한다.
2. InternVL이 두 프레임을 한 multi-image 호출에서 동일 focus로 설명하고, 같은
   language tower의 `P(Yes)`/`P(No)`로 PSSS를 계산한다.
3. segment 길이에 맞춰 Wan의 model frame 수와 VAE temporal latent dimension을
   명시적으로 정하는 DSA shape controller를 사용한다.
4. semantic delta와 motion 요약을 Wan의 실제 positive/negative prompt 입력으로
   변환한다.

구현·CPU 구조 검증 뒤 2026-09-10에 실제 InternVL2-8B/SGD-JSCC/Wan FLF2V
14-frame GPU 통합 smoke까지 통과했다. 상세 결과는
[`2026-09-10_lgvsc_alignment_gpu_validation.md`](./2026-09-10_lgvsc_alignment_gpu_validation.md)에
고정한다. 이 성공은 실행 정합 근거이며 영상 품질 개선, 전송률 이득 또는 LGVSC 논문
수치 재현의 근거가 아니다.

## 코드 계약

| 개선 | 구현 위치 | fail-closed/provenance 계약 |
|---|---|---|
| terminal keyframe | `video/keyframe_extractor.py`, `video/skem_selector.py`, `video/temporal_pipeline.py` | opt-in `force_terminal_keyframe`; N segment/N+1 keyframe; paper profile은 missing end=`error` |
| paired-image PSSS | `video/psss.py::InternVlPairPsssBackend` | 두 이미지 단일 호출, parse 실패·가중치 미가용 시 예외; mock fallback 없음 |
| explicit DSA | `video/dynamic_semantic_adapter.py`, Wan worker manifest | segment/model/latent 길이, padding, mapping policy를 frame metadata에 기록 |
| temporal side-info | `scripts/lgvsc_generate_worker.py` | pipeline이 제공한 delta/motion만 prompt로 변환; 사용 여부와 prompt를 metadata에 기록. 별도 PHY 전달 증거는 아님 |

기본 설정에서는 terminal keyframe과 DSA를 끈 상태로 두어 기존 실험의 동작을
바꾸지 않는다. 논문 지향 설정
`configs/experiments/lgvsc_1c/etri_lgvsc_1c_skem_dsa_psss.yaml`에서만 네 기능을 함께
활성화한다. 역사적 `wan_skem_dsa` 이름은 CLI 호환성을 위해 유지하지만 집계 family는
`legacy_bidirectional_approx`로 분리한다.

논문 지향 설정의 paired-image PSSS는 복원 모델 로딩 전에 실행된다. 선택 결과와
확률 evidence를 `PrecomputedKeyframeExtractor`에 동결하고 InternVL을 해제한 뒤
SGD-JSCC/Wan 단계로 넘어가므로 대형 모델의 불필요한 GPU 동시 상주를 피한다.

## 검증

- targeted CPU regression: **275 passed**
- full regression suite: **1745 passed**, warnings 4건(Transformer nested-tensor 경고)
- 포함 범위: PSSS backend/parser/factory, SKEM selector, terminal-keyframe 양방향
  pipeline, DSA shape/mapping, worker prompt/manifest/metadata, batch config/provenance
- 실제 GPU integration smoke: **통과** — InternVL2-8B real PSSS, SGD-JSCC
  keyframe 복원, terminal keyframe, DSA, temporal side-info prompt, Wan FLF2V
  11-frame 생성, 14-frame H.264 조립
- 품질 판정: **미통과** — 64×64/4-step 자원 검증 설정이므로 생성 중간 프레임의
  세부 구조가 붕괴했고, `temporal_srs=0.27996`, hallucination rate `0.34978`

## 남은 논문 불일치와 실험

- keyframe codec: LGVSC NTSCC가 아니라 현재 SGD-JSCC
- world model: Open-Sora가 아니라 Wan
- side information: optical flow field가 아니라 block residual/magnitude 기반 prompt
- text/side channel: 논문의 channel coding+modulation과 동일하지 않음
- 256×512 이상·충분한 denoising step의 실제 InternVL2-8B/Wan 품질·메모리·지연 미측정
- 동일 총 전송량에서 `skim_sfa_fixed`/`legacy_bidirectional_approx`/
  `skem_dsa_psss` matched-rate 비교와 terminal/side-info/DSA 개별 ablation 미실행

따라서 다음 판정 단위는 모듈 추가가 아니라 동일 backbone·동일 전송량 조건의
GPU ablation이다. 특히 terminal keyframe의 추가 byte가 후반 drift를 얼마나 줄이는지,
prompt-only motion 조건이 공간적 일관성에 실제로 기여하는지를 별도로 보고해야 한다.
