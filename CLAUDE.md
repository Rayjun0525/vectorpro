# Claude 작업 시작 지침

이 프로젝트의 공통 협업 지침은 [AGENTS.md](AGENTS.md)에 있다.
작업 전에 반드시 읽고 동일하게 적용한다. 중복된 규칙을 이 파일에 따로 관리하지 않는다.

추가로 읽을 문서:

- [어시스턴트 해석 교체와 실제 Gemma/native 대조](docs/ASSISTANT_INTERCEPT.md)

- [임베딩/마지막 인코더 층 대비 학습과 독립 평가](docs/CONTRASTIVE_GOAL_EMBEDDING.md)

- [LLM 없는 조건별 검색과 선택/실행 정확도의 구분](docs/GOAL_CONDITION_SEARCH.md)

- [후보 차이 확인 질문의 모의 호출자/Gemma 비교와 실패](docs/GOAL_QUESTIONS.md)

- [목표 분류 학습·합의·새 독립 평가와 남은 한계](docs/GOAL_ROUTER.md)

- [경로 모델과 열거 탐색의 비교](docs/PATH_MODEL.md)
- [0/1과 -1/0/1의 비교 실험](docs/TERNARY.md)
- [독립 실행기 vectorpro-run과 Python 대조 검증](docs/EXECUTOR.md)
- [Rust 실행기 속도 실험](docs/RUST_RUNTIME.md)
- [초기모델 명세](docs/INITIAL_MODEL.md)
- [첫 완성 목표: 리눅스 사용](docs/LINUX_TARGET.md)
- [목록·문자열·JSON과 학습된 순회](docs/STRUCTURED_DATA.md)
- [여러 결과 전달의 초기 기반](docs/RECORD_RESULTS.md)
- [프로세스 실행과 학습된 출력 전달](docs/PROCESS_RESULTS.md)
- [순차 프로세스 연결과 실패 분기](docs/PROCESS_CHAIN.md)
- [작업 인수인계](docs/HANDOFF.md)
- [구현·실험 안내](README.md)
- [LLM 어댑터와 근거의 한계](docs/LLM_ADAPTER.md)
- [다른 OS의 동일 파일 검증 절차](docs/PORTABILITY.md)
- [변경별 테스트와 재현 방법](docs/TESTING.md)
- [에이전트 반복 실행 비용 실측](docs/AGENT_COST.md)
- [텐서 카탈로그·검색 정확도 검증](docs/TENSOR_CATALOG.md)
- [정식 텐서 저장·LLM 카탈로그 연결](docs/CATALOG_AGENT.md)
- [공통 기능 계약과 직접 호출](docs/FUNCTION_CONTRACTS.md)
- [계약 초안 학습·검증·등록](docs/CONTRACT_LEARNING.md)

특히 **기존 `vectorpro-test` 컨테이너 하나를 `nerdctl exec`로 재사용**한다.
새 컨테이너나 이미지를 만들지 않는다. 작업별 절차를 사람이 작성해 놓고 학습
결과라고 설명하지 않는다. 현재 구현 범위와 아직 필요한 확장을 명확히 구분한다.

## 2026-10-05: 리눅스 기능 통합

스트리밍 파이프, 프로세스 전후 전체 상태 관찰, HTTP 및 시스템 조회와 조합 학습을 추가했다. 다섯 기능의 학습/검증과 저장 후 실제 리눅스 13건 검증을 통과했다. 실행 기능과 습득 절차의 구분, 재현 명령, 현재 범위와 남은 과제는 docs/LINUX_BUNDLE.md를 참조한다. 최종 증거는 results/linux_bundle_final_verified에 있다. 전체 회귀 결과는 docs/HANDOFF.md에 기록한다.

## 2026-10-05: 호출자 근거와 숨긴 사례를 통한 학습 채택

EvidenceBank 모드에서 LLM은 근거 ID와 새 이름을 선택하고, 백엔드가 고정된 인터페이스와 예제로 격리 학습한다. 학습에 제공하지 않은 사례를 통과하고 저장이 성공해야 등록한다. 승인 계약은 LLM 없이 직접 재사용할 수 있다. 실제 의도와 근거 출처를 자동 인증한 것은 아니다. 명세와 재현은 docs/VERIFIED_ACQUISITION.md, 최종 검증은 docs/HANDOFF.md를 참조한다.

## 2026-10-05: 설치된 외부 기준에서 근거 자동 수집

ReferenceProviders가 제공된 manifest의 실행 파일을 임시 루트에서 관찰해 학습/검증/숨긴 사례를 자동 생성한다. LLM은 기준 ID만 선택하고 실제 사용자 파일은 수집에 사용하지 않는다. 기준 설치와 의미 선택의 독립 검증은 여전히 남아 있다. 명세/재현은 docs/REFERENCE_EVIDENCE.md, 검증 결과는 docs/HANDOFF.md를 참조한다.

## 2026-10-05: 새 표현의 요청을 검증해 기존 계약 재사용

기준 관찰 뒤 기존 계약을 현재 근거 전체로 검사하고, 하나만 통과하면 재학습 없이 요청 연결을 저장한다. 기존 텐서/계약 ID는 유지하며 요청 연결은 같은 프로그램 파일에 포함한다. 여러 후보나 한도 초과는 승인하지 않는다. 명세와 재현은 docs/VERIFIED_REUSE.md, 결과는 docs/HANDOFF.md를 참조한다.

## 2026-10-05: 호출자 목표 검사

호출자가 제공한 원문 요청과 선언적 상태 조건을 기준의 전체 관찰 사례에 적용한다. 모순이면 학습·재사용·저장·실제 실행을 거절한다. 승인 기록에는 목표 해시를 저장하며 다른 목표나 목표 미검증 연결은 이 모드에서 실행하지 않는다. 사용 횟수 자체가 모델 정확도를 높이지는 않는다. 목표 자동 해석과 자연어 의도의 독립 검증은 남아 있다. 명세·API·CLI·재현은 docs/GOAL_EVIDENCE.md, 최종 결과는 docs/HANDOFF.md를 참조한다.

## 2026-10-05: 자연어 목표 초안과 검토

모델이 최종 상태 조건 초안을 만들면 한국어 검토 내용과 목표 해시를 반환한다. 호출자의 확인 전에는 관찰·학습·실행하지 않는다. 확인된 목표는 기존 목표 검사 경로에 전달한다. CLI --draft-goal, propose_goal/accept_goal API를 추가했다. Gemma 첫 초안 정확도는 1/3으로 아직 충분하지 않다. 명세·한계·재현은 docs/GOAL_DRAFT.md, 최종 결과는 docs/HANDOFF.md를 참조한다.

## 2026-10-05: Gemma 목표 작성 정확도 개선

인자별 최종 상태 선택, 백엔드의 전체 보존 조건 구성, 표기 예시와 지원 범위 판단의 문맥 분리를 적용했다. 기존 rules 방식도 유지한다. 기존 요청 재시험은 1/3에서 2/3이지만 암호화의 잘못된 초안 반환이 남았다. 새 영어·한국어 요청 8건은 별도로 고정해 이전 방식과 비교한다. 모든 중간 실패·방법·비용·재현·한계는 docs/GOAL_ACCURACY.md, 최종 결과는 docs/HANDOFF.md를 참조한다.

## 2026-10-05: 목표 예제의 벡터 검색으로 정확도 개선

Gemma 프롬프트 변경은 새 평가에서 안정적으로 개선되지 않아 기본 rules를 유지한다. 선택적 GoalMemory는 고정 목표 예제13개와 기존 multilingual MiniLM을 사용해 초안을 검색한다. 새 요청8건의 동일 비교는 Gemma2/8에서 검색6/8로 개선됐다. 이동1건의 오답과 보존1건의 보수적 거절이 남아 자동 승인하지 않는다. 예제·벡터는 같은 프로그램 파일에 저장한다. LLM 가중치를 학습한 결과는 아니다. 모든 방법/실패/재현/비용/한계는 docs/GOAL_ACCURACY.md, 최종 결과는 docs/HANDOFF.md를 참조한다. 전체 회귀375 passed (262.20초), 관련56 passed (4.46초).
