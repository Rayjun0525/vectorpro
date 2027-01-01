# 독립 실행기 (`vectorpro-run`)

학습된 프로그램 파일을 Python·PyTorch 없이 실행하는 Rust 실행 파일이다. 소스는 `runtime/`에 있다.
프로그램을 데이터로 읽으므로 기능을 새로 배워도 실행기를 다시 빌드하지 않는다.
**실행만 한다.** 학습, 자연어 해석, 기능 검색은 하지 않으며 프로그램 파일을 바꾸지 않는다.

## 사용

```sh
cd runtime && cargo build --release          # Rust 1.87 이상과 C 컴파일러 필요(TLS 라이브러리용)
target/release/vectorpro-run --program program.pt --list
target/release/vectorpro-run --program program.pt --host-root 작업폴더 --request request.json   # - 는 표준입력
target/release/vectorpro-run --program program.pt --host-root 작업폴더 --serve                  # 한 줄에 요청 하나
```

| 요청 | 내용 |
|---|---|
| `{"action":"call_contract","contract_id":ID,"arguments":{이름:값},"width":1..64}` | 정확한 ID로 기능 하나 실행 |
| `{"action":"list"}` / `{"action":"contracts"}` | 요약 목록 / 전체 계약. `name`으로 하나만 선택 가능 |
| `{"name":이름,"operands":[[...]],"width":W}` | 기존 위치 인자 형식. 없는 기능은 `needs_learning_examples`, 종료 코드2 |

`--serve`는 이후 MCP 서버가 사용할 방식이다. 요청마다 버퍼 핸들을 새로 시작하며, 잘못된 줄은
오류로 답하고 계속한다. 실패 응답의 `effects`에는 실패 전에 이미 끝난 작업이 들어간다(되돌리지 않음).

## 구현 범위

- `.pt`와 `.json`, 저장된 셀·프로그램·기본 연산34개 전부. 파일 안의 코드는 실행하지 않는다.
- 셀 연산은 저장된 비트 표를 그대로 따른다. 덧셈 등을 CPU 명령으로 바꿔치기하지 않는다.
- 읽을 때 one-hot 형태, 재귀 여부, 호스트 연산을 검사한다. 저장된 계약은 구현에서 다시 계산해
  비교하고 다르면 거절한다. 계약이 없는 옛 파일은 같은 규칙으로 계약을 만든다.
- 이 검사는 파일 손상과 불일치를 찾는다. 계약까지 일관되게 새로 쓴 악성 파일은 막지 못한다.
  서명과 암호화는 아직 없다.
- 경로는 링크를 따라간 뒤에도 `--host-root` 안이어야 한다. 단, `process.run`으로 실행한 외부
  프로그램 자체는 격리하지 않는다. 믿을 수 없는 프로그램 파일을 실행하는 용도가 아니다.

## Python 실행기와 의도적으로 다른 점

| 상황 | Python | Rust |
|---|---|---|
| 중간에 끊긴 HTTP 본문 | 일부만 받고 성공 처리 | 오류 |
| 다른 서버로 리다이렉트 | 인증 헤더도 전달 | 인증·쿠키 헤더 제거 |
| HTTP 시간 제한 | 소켓 동작마다 적용 | 리다이렉트를 포함한 전체에 적용 |
| 자기 자신을 가리키는 링크의 존재 확인 | 버전에 따라 거짓 또는 오류 | 오류 |
| Windows에서 시간 초과 | 직접 실행한 프로세스만 종료 | Job Object로 자식까지 종료 |
| 127비트를 넘는 내부 레지스터 | 지원 | 명시적 오류(계약 폭은 둘 다 최대64비트) |

오류의 종류와 그때까지의 작업 기록은 같지만 오류 문장은 다르다.

## 검증 (2027-01-01)

같은 입력을 두 실행기에 넣고 응답, 작업 기록, 최종 파일 상태를 비교했다(`tests/test_rust_runtime.py`).

- 저장소의 서로 다른 프로그램 파일 전체: 계약과 ID 일치
- 네 가지 산술: 1~64비트 일치, 8비트 곱셈·나눗셈은 65,536쌍 전수 확인
- 무작위 분기·반복 프로그램200개(끝나지 않는 경우 포함), 무작위 호스트 연산 프로그램250개
- 기본 연산34개의 정상·실패 입력, 저장된 학습 기능을 새 입력으로 실행
- 프로세스·파이프·시간 초과·백그라운드 자식 종료, HTTP 메서드·리다이렉트·오류·TLS 인증서
- 손상 파일400개: 비정상 종료0건, 의미가 바뀐 채 실행된 경우0건
- 소수 표기399,947개: Python과 불일치0건

대조 과정에서 찾아 고친 오류: 동률인 소수의 끝자리 표기(계약 ID가 달라짐), 레지스터 폭보다 큰
입력 핸들 허용, 자식이 입력을 붙잡으면 끝나지 않을 가능성, Windows의 남은 자식 프로세스.

| 환경 | 결과 |
|---|---|
| Linux x86-64 | 30 passed. 기존 시험을 포함한 전체 **464 passed, 1 skipped**(133초, 4프로세스) |
| Linux ARM64 (qemu) | 28 passed. 나머지2개는 CPU 이름이 실제로 다른 `system.info` 때문 |
| Windows x86-64 (Wine) | 선택한25 passed. 링크, `system.info`, 300자 이름, 인증서 저장소, POSIX 프로세스 시험은 제외. 프로세스·파이프·자식 종료는 별도 수동 확인 |
| macOS | **미확인**. 이 환경에서는 교차 컴파일할 수 없다 |

Wine과 qemu는 실제 Windows·ARM 기기를 대신하지 못한다. 지정 컨테이너 `vectorpro-test`에는 접근할 수
없어 클라우드의 임시 가상환경에서 검증했다.

## 속도

같은 기계, 단일 스레드, 중앙값. Rust는 `--serve`의 JSON 왕복을 포함하고 Python은 포함하지 않는다.

| 작업 | Python | Rust | 배율 |
|---|---:|---:|---:|
| 프로세스 시작부터 파일 복사까지 | 2,001ms | 5.6ms | 359배 |
| 실행 중인 상태에서 복사 계약 호출 | 5.69ms | 0.116ms | 49배 |
| 32비트 덧셈1개 / 1,000개 | 2.14 / 5.39ms | 0.070 / 0.979ms | 30 / 6배 |
| 32비트 곱셈1개 / 1,000개 | 421 / 1,647ms | 0.108 / 41.7ms | 3,917 / 40배 |
| 32비트 나눗셈1개 / 1,000개 | 993 / 3,287ms | 0.151 / 72.1ms | 6,561 / 46배 |

원시 결과는 `results/rust_runtime/executor.json`. 앞선 시제품 실험은 [RUST_RUNTIME.md](RUST_RUNTIME.md).

## 재현

```sh
(cd runtime && cargo test --release && cargo clippy --release --all-targets && cargo build --release)
PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q -n 4 tests/test_rust_runtime.py   # pytest-xdist 필요
PYTHONPATH=src python runtime/benchmark.py
```

실행 파일이 없으면 대조 시험은 건너뛴다. `VECTORPRO_RUN`으로 다른 실행 파일을 지정할 수 있다.

## 남은 일

실제 Windows와 macOS 확인, MCP 서버, 중앙 기능 저장소, 서명. 학습은 계속 Python이 담당한다.
