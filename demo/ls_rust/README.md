# ls 시연 v3: 학습한 텐서 + Python 없는 Rust 실행 파일

2026-12-15. 디렉터리 하나의 목록을 만드는 절차를 예제에서 텐서로 학습했다.
그 텐서를 Rust 실행기 `myls`(445 KB, Python·PyTorch 없음)에 내장했다. v3에서는
목록을 앞에서부터 한 번만 훑는 절차를 학습해, 실행 시간이 항목 수에 비례하게 됐다
(아래 「v3: 한 번만 훑는 절차」). GNU coreutils
9.4 `ls`와 비교한 인자 조합 61개에서 stdout 바이트, stderr 문구, 종료 코드가 모두
같았다(61/61). 조건은 `LC_ALL=C`이고 출력은 파이프나 파일이다. `--help`·`--version`은
사용자 결정에 따라 같은 형식의 자체 문구다. 시연이며 범용 `ls` 대체나 범용 정확성 증명이
아니다.

```
학습 (Python+torch)          내보내기                 실행 (Rust, Python 없음)
learn_ls.py ─> ls.pt ─> export_vpb.py ─> ls.vpb ─> myls (ls.vpb 내장)
  ↑ 기대 출력은 설치된 GNU ls를 예제 디렉터리에서 실행해 관찰
```

## 무엇이 학습되고 무엇이 사람이 작성한 것인가

| 구분 | 내용 | 위치 |
|---|---|---|
| **학습(텐서)** | 디렉터리 하나에 대해 어떤 항목을, 어떤 순서로, 어떤 구분자로 출력할지. 6개 모드(기본/`-a`/`-A` × 줄바꿈/`--zero`) | `ls.pt` → `ls.vpb` |
| 제공(실행 의미) | `directory.list`·`directory.entries`·`list.at`·`list.next`·`text.append`·`text.starts_with`·`text.byte` 등 호스트 기능, 범용 커널 | `src/vectorpro/host.py`, `runtime/src/host.rs`, `kernel.rs` |
| 제공(탐색 문법) | 목록 순회(위치를 들고 앞으로 가는 커서 순회, 또는 역순 색인 순회) + 선택적 조건 + 선택적 원소 식 + 누적 결합의 틀(`list_folds`). 구체적인 기능·상수·조건·결합·종료 비교는 탐색 | `src/vectorpro/learning/list_folds.py` |
| **사람이 작성(CLI 앞단)** | 옵션 해석(getopt_long 방식), `--help`/`--version` 문구, 명령줄 인자의 분류·정렬, `dir:` 머리글과 빈 줄, 오류 문구와 셸 인용, 종료 코드 | `runtime/src/bin/myls.rs` |

CLI 앞단은 학습한 것이 아니다. 그래서 학습 결과라고 부르지 않으며, 코드도 한 파일에
분리해 두었다. 앞단은 모드에 따라 6개 계약 중 하나를 골라 디렉터리마다 호출하고 받은
바이트를 그대로 출력한다. 항목 선택·정렬·구분자는 앞단에 없다.

### 학습 결과 (텐서에서 역어셈블, `ls.learning.json`)

기본 `ls`는 아래 절차를 예제 디렉터리에서 찾았다. 후보 4452개, 4.7초.

```
r12 = 46 ; r13 = 10                      ← 예제에서 추출한 상수 '.'과 '\n' (즉치값)
@0: r6 = text.byte(r12)        @1: r7 = text.byte(r13)
@2: r1 = directory.list(r0)    @3: r3 = buffer.new(zero)
@4: r10 = buffer.length(r1)    @5: r11 = sub(r10, r9)    ← 끝까지 남았는지: 행동 검사로 고른 비교
@7: r2 = list.at(r1, r9)       ← 현재 위치(r9)의 항목
@8: r9 = list.next(r1, r9)     ← 위치를 다음 항목으로 (처음부터 세지 않음)
@9: r5 = text.starts_with(r2, r6) ; 참이면 건너뜀   ← 숨김 파일 제외
@11: r4 = text.append(r2, r7)  @12: r3 = text.append(r3, r4)   ← 앞으로 순회 + 뒤에 덧붙이기
@13: r11 = sub(r10, r9) ; 0이 아니면 @7로
```

| 계약 | GNU 옵션 | 후보 수 | 시간 | 찾은 형태 |
|---|---|---|---|---|
| ls_default | (없음) | 4452 | 4.7초 | `directory.list` + `.` 접두사 제외 + `\n` |
| ls_all | `-a` | 172 | 0.5초 | `directory.entries`(., .. 포함) + `\n` |
| ls_almost_all | `-A` | 244 | 0.5초 | `directory.list` + `\n` |
| ls_default_zero | `--zero` | 530 | 0.7초 | 기본과 같고 구분자 NUL |
| ls_all_zero | `-a --zero` | 18 | 0.1초 | `directory.entries` + NUL |
| ls_almost_all_zero | `-A --zero` | 10 | 0.1초 | `directory.list` + NUL |

허용 기능 13개 중에는 방해 기능(`file.read`, `list.append`, `list.length`, `text.ends_with`
등)이 있다. 예제는 학습 2개와 검증 4개로 나누었고, 검증 예제를 통과한 후보만 등록했다.
6개 모두 형태가 `list-cursor-fold`(조건이 있으면 `-selection`)다.

## 이번에 추가한 범용 기능 (학습기·커널·호스트)

- **즉치값(immediate literal):** 프로그램 텐서에 선택적 `literals`(레지스터별 비트)를 추가했다.
  없는 프로그램은 저장 데이터가 이전과 같아서 기존 계약 ID가 바뀌지 않는다.
- **호스트 기능 3개:** `text.byte`(값 → 1바이트 ASCII 문자열), `text.starts_with`,
  `directory.entries`(POSIX readdir처럼 `.`과 `..`를 포함한 목록).
- **`list_folds` 탐색 문법:** 목록을 역순으로 순회하며 버퍼 결과를 누적한다. 상수는
  예제에서 추출한다. 출력에는 있지만 어떤 이름에도 없는 바이트는 구분자 후보, 출력에서
  빠진 이름의 첫·끝 바이트는 조건 후보가 된다. 단순한 후보부터 탐색한다.
- `teach_contract`의 `execution_budget` 상한을 20,000에서 10,000,000으로 올렸다. 실제
  디렉터리 크기에 비례하는 클록 한도가 필요하기 때문이다. 탐색 후보의 감소 연산은 행동
  검사를 통과한 것만 쓰므로 정지한다.
- 테스트 `tests/test_list_folds.py`를 추가했다(v2 4개, v3 2개).
  **전체 회귀 437 passed (216.36초)**: 기존 431개와 새 6개.

## v3: 한 번만 훑는 절차

v2의 학습 절차는 `list.get(목록, i)`로 i번째 항목을 꺼내고 `text.concat`으로 누적 결과
앞에 붙였다. `list.get`은 NUL로 구분된 목록을 매번 처음부터 세고, `text.concat`은 누적
결과 전체를 새 버퍼로 복사한다. 그래서 학습된 절차가 항목 수에 대해 O(n²)이었다.
런타임을 고쳐 감추는 대신, 기본 연산을 바꾸고 순회 방법을 다시 학습했다.

- **새 호스트 기능 3개(제공):**
  - `list.at(목록, 위치)`: 바이트 위치에서 시작하는 항목
  - `list.next(목록, 위치)`: 그 항목 다음의 바이트 위치. 비용은 항목 길이뿐
  - `text.append(누적, 문자열)`: 첫 버퍼 끝에 복사 없이 덧붙이고 같은 핸들을 반환
  
  잘못된 위치(항목 중간·끝 너머), UTF-8이 아닌 문자열, 같은 버퍼끼리의 덧붙이기는
  거절한다. Python과 Rust 호스트가 같다.
- **커서 순회 문법(제공 틀, 내용은 탐색):** 위치 레지스터를 들고 앞으로 가는 순회를
  `list_folds`에 추가했다.
  - 다음 4가지는 모두 타입이 맞는 기능 중에서 탐색해 예제로 확인한다: 읽기 기능
    (`buffer, value → buffer`), 전진 기능(`buffer, value → value`), 목록 크기 기능
    (`buffer → value`), 끝 비교 기능.
  - 끝 비교는 행동 검사(위치 < 크기일 때만 0이 아님)를 통과한 첫 기능 하나만 쓴다.
    `sub`와 `xor`가 둘 다 통과했지만 검사에서 같게 행동하므로 중복이다.
  - 같은 복잡도에서는 커서 순회를 색인 순회보다 먼저 시도한다. 이 순서는 고정된 문법
    우선순위이며, 비용을 측정해 고른 것이 아니다.
- **허용 기능 목록 변경(`learn_ls.py`):** `list.get`·`text.concat` 대신 `list.at`·
  `list.next`·`text.append`·`buffer.length`를 허용했다. 그래서 학습기가 찾을 수 있는
  어떤 절차도 목록의 각 바이트를 한 번만 읽는다. 이 목록 선택은 사람이 했다. 순회
  절차는 학습기가 찾았다. 기존 색인 순회 문법과 기존 기능은 그대로 남아 있다.

v2와 v3를 같은 기계에서 비교했다(5회 중 최소값, `LC_ALL=C`, 출력은 `/dev/null`).

| 항목 수 | GNU ls | myls v2 | myls v3 |
|---|---|---|---|
| 0 | 1.2 ms | 1.5 ms | 1.5 ms |
| 1,000 | 2.0 ms | 16.8 ms | 12.6 ms |
| 2,000 | 2.5 ms | 40.5 ms | 23.6 ms |
| 4,000 | 4.1 ms | 108.6 ms | 48.3 ms |
| 8,000 | 7.0 ms | 299.0 ms | 90.8 ms |
| 32,000 | 26.6 ms | 3657.1 ms | 364.8 ms |

v3는 항목 수가 4배일 때 시간도 약 4배여서 선형이다. GNU와의 차이는 항목당 약 11 µs로
남는다. 이 차이는 이름 하나마다 텐서 단계를 6~8개 해석하는 비용이다. 이 비용을
줄이려면 학습된 텐서를 기계어로 옮기는 별도 작업(컴파일)이 필요하다. 이 작업은 하지
않았다.


## 검증 결과 (`results/verified/verification.json`)

`verify.py`는 새로 만든 디렉터리 트리에서 GNU `ls`와 `myls`를 같은 인자로 실행한다.
둘 다 argv[0]을 `ls`로 실행해 stdout 바이트, stderr, 종료 코드를 비교한다.

- **61/61 동일.** 포함한 경우:
  - 기본·`-a`·`-A`·`-1`·`--zero`와 그 조합, 마지막 옵션 우선, 긴 옵션 접두사(`--zer`, `--alm`)
  - 옵션과 인자의 순서 섞기, `--`, 여러 인자(파일 먼저, `dir:` 머리글, 빈 줄, `--zero`일 때 머리글)
  - 없는 인자 오류(종료 2), 셸 인용(`'a b'`, `"it's"`, `'it'\''s $x'`, `'tab'$'\t''x'`, `''$'\303\251'`)
  - 잘못된 옵션, 모호한 옵션, 인자를 받지 않는 옵션 오류
  - 심볼릭 링크(디렉터리·파일·끊긴 링크), 유니코드·공백·줄바꿈 이름, C 로케일 바이트 순서,
    1000개 항목, `/usr/bin`(1160개)
- **Python 런타임 교차 확인 36/36:** 같은 `ls.pt`를 Python 런타임으로 실행한 6개 모드 ×
  6개 디렉터리 출력이 GNU와 같았다.
- **변조 검사:** `ls_default` 안의 `directory.list` 주소 벡터 하나를 `file.read`의 것으로
  바꾸면 같은 실행기가 `Is a directory`로 실패했다. 동작은 텐서에서 나온다.
- **의도적인 차이(통과로 세지 않음):**
  - `--help`, `--version`: 자체 문구(GPL 문구를 복사하지 않음)
  - `-l` 등 GNU가 지원하는 다른 옵션: `myls`는 잘못된 옵션으로 거절
  - `--a`: GNU는 `--author`까지 후보로 나열
  - `-q9`: GNU는 `-q`를 받아들인 뒤 `9`에서 오류를 냄

### 크기와 시간

| 항목 | 값 |
|---|---|
| `myls` (strip, `ls.vpb` 내장) | 445,288 B |
| `ls.vpb` (6개 계약 + 기반 프로그램의 산술 단위·기존 계약) | 53,890 B |
| 시스템 `/usr/bin/ls` | 142,312 B |
| 1000개 항목: GNU / myls 중앙값 (`verify.py`) | 2.3 ms / 13.5 ms |
| `/usr/bin` 1160개: GNU / myls 중앙값 (`verify.py`) | 2.2 ms / 16.1 ms |
| 10,000개 항목 (수동 측정 1회) | myls 0.12초, 최대 RSS 14 MB (v2: 0.38초, 35 MB) |

v3의 학습 절차는 항목 수에 비례한다(위 표). Rust 런타임에는 v2 때 결과를 바꾸지 않는
최적화 세 가지를 넣었고, 지금도 그대로다.

- 원-핫 행렬을 희소하게 계산한다. 0 계수 항은 정확히 0을 더하므로 결과가 같다.
- 리스트 항목을 복사하지 않고 찾는다.
- 버퍼를 보수적으로 회수한다. 살아 있는 레지스터 값에 없는 핸들만 해제하고, 핸들 번호는
  재사용하지 않는다. 그래서 잘못 해제하면 틀린 결과 대신 오류가 난다.

v2에서 이 회수 때문에 10,000개 항목의 최대 메모리가 530 MB에서 35 MB로 줄었다.

## 재현

```sh
PYTHONPATH=src python demo/ls_rust/learn_ls.py --output demo/ls_rust/ls.pt      # 있으면 거절
PYTHONPATH=src python demo/ls_rust/export_vpb.py demo/ls_rust/ls.pt demo/ls_rust/ls.vpb
cargo build --release --manifest-path demo/ls_rust/runtime/Cargo.toml
PYTHONPATH=src python demo/ls_rust/verify.py --output demo/ls_rust/results/recheck
PYTHONPATH=src python -m pytest -q tests/test_list_folds.py
```

학습은 결정적이었다. 같은 명령을 두 번 실행해 같은 `ls.vpb`
(SHA-256 `51b4f526af21ce85dcd011319c22acc6b92f8f05ba3feb6b5e6810e145452622`)를 얻었다.
v2의 값은 `beb15bb136f6ee74ad1d7aa345ea715c0741567034a4c47954ee55b260973af8`이었다.

## 한계

- **터미널 출력:** stdout이 터미널이면 GNU는 여러 열로 배치하고 특수 문자를 인용한다.
  `myls`는 항상 한 줄에 하나씩 출력한다. 일치를 검증한 조건은 파이프·파일 출력뿐이다.
- **로케일:** `LC_ALL=C`(바이트 순서)만 검증했다. 다른 로케일의 정렬 규칙(strcoll)은 다르다.
- **지원 옵션:** `-a`, `-A`, `-1`, `--zero`, `--help`, `--version`뿐이다. `-l`, `-R`, `-t`, `-S`,
  색상 등은 없다. 특히 `-l`은 파일 정보(stat) 호스트 기능과 서식 학습이 필요하다.
- **이름:** UTF-8이 아닌 이름이 있는 디렉터리는 목록을 내지 못한다. 호스트가 UTF-8만
  허용하기 때문이며, 이때 오류와 종료 코드 2를 낸다. GNU는 원시 바이트를 출력한다.
  `/` 자체도 호스트 루트로 쓸 부모가 없어 목록을 내지 못한다.
- **SIGPIPE:** `myls | head`처럼 파이프가 닫히면 종료 코드 141로 끝난다. 셸에서는 GNU와
  같은 값이 보이지만 실제 시그널 종료는 아니다.
- **검증하지 못한 경로:** 권한 없는 디렉터리 오류(`cannot open directory`)는 구현했지만,
  root로 실행해서 GNU와 비교하지 못했다.
- **학습의 한계:** 모드별로 계약을 따로 학습했다. 옵션의 의미를 하나의 일반 절차로
  학습한 것은 아니다. 예제 6개(학습 2, 검증 4)에서 찾은 절차이며 범용 정확성 증명이 아니다.
- **실행 환경:** AGENTS.md는 Windows nerdctl `vectorpro-test` 사용을 규정한다. 이 작업은
  Claude Code 클라우드 세션에서 했다(Linux x86_64, Python 3.13, torch 2.15 PyPI 빌드,
  transformers 4.57.6, rustc stable). 지정 컨테이너에서는 재현하지 않았다.
