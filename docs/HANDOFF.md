# 인수인계

## 현재 상태 (2027-01-01)

Python/PyTorch 버전을 그만두고 Rust로 다시 만들었다. 학습, 저장, 실행이 `tp` 하나로 된다.
`tp mcp`로 LLM에 연결해 말로 시키면 배우고 실행하는 것까지 확인했다([MCP.md](MCP.md)).
이전 코드와 실험 기록은 커밋 `369ae58`에 있고, 이전 `.pt` 파일은 쓸 수 없다.

OS 없이 켠 가상 컴퓨터에서도 `.tp`가 CPU와 장치를 움직이는 것을 확인했다([BARE.md](BARE.md), `bare/run.sh`).

## 검사

```sh
cargo test --release
cargo clippy --release --all-targets
```

| 환경 | 결과 |
|---|---|
| Linux x86-64 | 전체 통과, clippy 경고 없음 |
| Windows x86-64 (Wine에서 실행) | 통과. 프로세스·HTTP·심볼릭 링크 시험은 Unix 전용이라 빠짐 |
| Linux ARM64 (qemu에서 실행) | MCP 연결을 더하기 전 코드로 통과. 명령줄 시험 3개는 qemu가 자식 프로세스를 못 띄워 실패했고, 명령을 직접 실행하니 x86과 같은 파일이 나옴 |
| 실제 Windows, macOS, `vectorpro-test` 컨테이너 | **확인 안 함** (이 작업 환경에서 접근할 수 없음) |

시험은 `tests/`에 있다: `learning`(문제 묶음), `lessons`(기능 재사용), `format`(손상·조작된 파일), `cli`, `mcp`, `outside`(실제 프로세스·HTTP).

명령줄 시험 외에 `lessons`의 곱셈은 qemu가 느려 학습에 약 48초가 걸린다.

## 남은 과제

1. [학습기의 한계](LEARNER.md#한계) 줄이기: 정렬, 프로세스 명령 조립, 임시 파일 작업
2. `.tp`를 단독 실행 파일로 묶기
3. 서명과 암호화
4. 실제 사용자의 작업으로 LLM 연결을 더 많이 시험하기
