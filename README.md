# SGD-JSCC 개발·학습·평가 기록

이 저장소는 2026년 12월 24일에 실험 기록 보관용으로 전환했다. 아래 수치는 당시 완료한 시험의 범위를 따른다. [문서 색인](docs/README.md)에서 설계, 프로토콜과 세부 실험 기록을 확인할 수 있다.

| 개발 단계 | 검증 범위와 결과 |
|---|---|
| 이미지에서 영상으로 확장 | 장면별 키 선택, 시간축 상태 갱신, 윤곽과 캡션을 이용한 복원을 연결했다. [영상 처리 설계](docs/experiments/2026-07-17_stage1_video_pipeline.md) |
| 전송량과 양자화 | 10편 × 100프레임, 11조건에서 110건 완료. 10 dB의 고정 참조 재평가에서 4·6·8·16비트 모두 품질 기준을 통과했다. [재평가](docs/experiments/2026-08-28_quantization_reevaluation_10db.md) |
| 수신기와 가이드 비교 | 영상 10편 × 복원 정책 3종 × 가이드 4종의 120건, 12,000프레임을 평가했다. [통합 검증](docs/experiments/2026-08-29_integrated_semantic_validation_10db.md) |
| SAVER-JSCC | 상태 기억, 전송 패킷, 손실과 단계별 학습을 구현했다. 구조 시험까지만 확인했다. [구현 범위](docs/experiments/2026-09-07_saver_jscc_structural_implementation.md) |
| Wan FLF2V 결합 | 보행 영상 1편의 생성 90프레임은 PSNR 22.6156 dB, LPIPS 0.2731이었다. 전송 키 10장을 포함한 전체 100프레임은 23.7484 dB, 0.2584였다. [복원 평가](docs/experiments/2026-09-10_lgvsc_alignment_hq_full_reconstruction.md) |

## 기록을 읽는 방법

- [실험별 측정 요약](docs/EXPERIMENT_INDEX.md)에 기존 결과 등록표의 판정과 표본 수를 모았다. 고정 참조와 아날로그 기준의 전송량은 같은 정의로 비교할 수 없다.
- 문서 속 실행 명령, 설치 환경, 저장 위치는 개발 당시의 기록이다. 학습기, 소스 코드, 실험 데이터와 원시 결과 파일은 현재 작업 트리에서 정리했다.
- [정리 직전 버전](https://github.com/SangukBae/sgdjscc_lab/tree/3ef041f14bff2e3d7d0a686f6bf29c61964fe034)에는 당시 추적하던 파일이 남아 있다. 외부 가중치나 데이터의 가용성은 별도로 확인해야 한다.
