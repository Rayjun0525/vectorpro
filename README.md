# tensorpro

AI가 예제만 보고 프로그램을 만들어 **1, 0, -1로 된 텐서 파일(`.tp`)** 로 저장하고, 그 파일을 바로 실행한다.
사람이 읽는 소스 코드는 중간에 만들지 않는다. 학습기와 실행기는 Rust 실행 파일 `tp` 하나다.

```
목표(실행 전 → 실행 후 예제)  ──tp learn──▶  backup.tp  ──tp run──▶  실제 파일에서 실행
```

## 써 보기

```sh
cargo build --release
target/release/tp learn lessons/backup.json            # backup.tp 생성
target/release/tp show backup.tp                       # 입력과 단계 보기
target/release/tp run backup.tp --root . file=README.md
```

배운 기능을 다음 학습에 쓸 수 있다. 결과 파일에는 필요한 기능이 모두 들어간다.

```sh
cd lessons && for n in add double half odd; do ../target/release/tp learn $n.json; done
../target/release/tp learn multiply.json --use add.tp --use double.tp --use half.tp --use odd.tp
../target/release/tp run multiply.tp a=123456789 b=987654321      # 121932631112635269
```

`tp help`에 모든 명령과 예제 파일 형식이, `tp operations`에 기본 연산 목록이 있다.

## LLM에게 말로 시키기

```sh
claude mcp add tp -- $PWD/target/release/tp mcp ~/tp-programs --root ~/작업폴더
```

그다음 "in 폴더에서 out에 없는 파일만 옮겨줘"처럼 말하면, LLM이 예제를 만들어 가르치고 실행한다.
다음부터는 배운 프로그램을 바로 쓴다. 다른 클라이언트, 권한, 시험 결과는 [docs/MCP.md](docs/MCP.md).

## 무엇을 배우나

| 종류 | 예 |
|---|---|
| 파일·폴더·텍스트 작업 | 복사, 이동, 백업, 이어쓰기 |
| 조건 | 파일이 있으면/없으면, 폴더이면, 값이 0이면 (AND·OR·NOT 조합) |
| 반복 | 폴더의 `.txt`만 백업, 목록 합치기 |
| 계산 | 덧셈, 비교, 절반 → 이것들로 곱셈, 나머지, 최대공약수 |
| 프로세스·HTTP | 성공하면 저장, 실패하면 기록 |

- 배우지 않은 검사 예제를 통과해야만 파일을 만든다.
- 예제로 답이 하나로 정해지지 않으면 추측하지 않고 **어떤 예제가 더 필요한지 묻는다**.
- 탐색은 메모리에서만 한다. 실제 파일은 `tp run`만 바꾸며 `--root` 밖으로 나가지 못한다.

## 측정 결과

| 문제 | 배운 수 | 배운 것 중 틀린 것 |
|---|---:|---:|
| 학습기를 만들 때 한 번도 쓰지 않은 파일 문제 | 272 / 275 | 0 |
| 개발 중 사용한 파일 문제 | 349 / 353 | 0 |
| 조건 문제 | 9 / 9 | 0 |
| 목록·텍스트·프로세스 | 18 / 18 | 0 |
| 숫자 계산 | 15 / 21 (나머지 6개는 예제를 더 요청) | 0 |

"틀린 것"은 학습에 쓰지 않은 사례로 센 것이며, 모든 입력에서 옳다는 증명은 아니다.
파일 작업 학습은 대개 1ms 안팎, `.tp`는 수백 바이트다. 자세한 조건과 한계는 [docs/LEARNER.md](docs/LEARNER.md).

## 문서

- [LLM 연결](docs/MCP.md)
- [OS 없이 CPU 직접 제어 시험](docs/BARE.md)
- [.tp 파일 형식](docs/FORMAT.md)
- [학습 방법, 측정, 한계](docs/LEARNER.md)
- [인수인계](docs/HANDOFF.md)
- 이전 Python/PyTorch 버전과 모든 실험 기록은 커밋 `369ae58`에 있다.
