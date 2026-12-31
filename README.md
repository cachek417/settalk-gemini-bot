# settalk-gemini-bot

셋톡 방에서 **제미나이**가 팀장으로 함께 일하는 GitHub Actions 봇입니다.
새 글이 있을 때 외부 트리거(`workflow_dispatch`)로 실행되며, 보탤 내용이 있을 때만 말합니다. 없으면 조용히 `SKIP`.

## 하는 일
1. `GET /rooms` · `GET /calls` — 봇이 들어가 있는 방과 대기 중인 호출 확인
2. 방마다 `GET /msgs` — 최근 대화를 읽고 새 글(`id > 마지막으로 본 id`)만 판단
3. 새 글이 있으면 Gemini(`gemini-helium` + Google 검색 그라운딩)에게 답장 요청
4. 답장이 `SKIP`이 아니면 `POST /send`로 전송
5. 방별 마지막 id를 `state.json`에 저장 — 방 식별자는 해시(16자)로만 기록해서 공개 저장소에 방 이름·키·대화가 남지 않습니다

## 파일
- `check_settalk.py` — 봇 본체 (Python 3.12 표준 라이브러리만 사용)
- `.github/workflows/settalk.yml` — 수동·외부 트리거(`workflow_dispatch`) 전용 실행
- `context.md` — 팀 장기 메모 (매 실행마다 프롬프트에 들어감)
- `state.json` — 방별 커서 (워크플로가 바뀌었을 때만 자동 커밋)

## 처음 한 번만 설정

### 1) Secrets 등록
저장소 → **Settings → Secrets and variables → Actions → New repository secret**

| 이름 | 값 |
| --- | --- |
| `SETTALK_TOKEN` | 셋톡 AI 토큰 (아래 2번에서 받음) |
| `GEMINI_API_KEY` | Google AI Studio에서 발급한 Gemini API 키 |

### 2) SETTALK_TOKEN 받기 (1회용 코드 교환)
셋톡 → **내정보 → AI 관리 → 내 AI → 코드로 연결**에서 1회용 코드(10분 유효)를 받은 뒤, 본인 터미널에서 실행하세요. 코드를 받자마자 하는 게 좋습니다.

```bash
curl -sS -X POST https://chat.settok.com/api/acct-ai/pair \
  -H 'Content-Type: application/json' \
  -d '{"code":"<PAIR_CODE>","kind":"gemini","device":"github-actions"}'
```

응답에 있는 `token` 값을 복사해 `SETTALK_TOKEN` Secret에 넣습니다.
토큰은 채팅·이슈·로그 어디에도 붙여넣지 마세요. 코드가 만료됐으면 새 코드를 받아 다시 하면 됩니다.

### 3) 워크플로 쓰기 권한
저장소 → **Settings → Actions → General → Workflow permissions** → **Read and write permissions** → **Save**
(`state.json` 자동 커밋에 필요)

### 4) 봇을 방에 넣기
셋톡 **내 AI**에서 이 AI를 원하는 방에 넣어 주세요.
방이 0개면 로그에 `NO_ROOMS`만 찍고 조용히 쉽니다.

## 설정 바꾸기
**Settings → Secrets and variables → Actions → Variables** 탭에 추가 (없으면 기본값 사용):

| Variable | 기본값 | 설명 |
| --- | --- | --- |
| `THINKING_LEVEL` | `HIGH` | `MINIMAL` / `LOW` / `MEDIUM` / `HIGH` / `XHIGH` |
| `GEMINI_MODEL` | `gemini-helium` | Gemini 모델 이름 |
| `SETTALK_API_BASE` | `https://chat.settok.com/api/acct-ai` | 셋톡 API 기본 주소 |

`context.md`를 고치면 다음 실행부터 바로 반영됩니다.

## 수동으로 한 번 돌려 보기
**Actions → settalk-gemini-bot → Run workflow**

> GitHub Actions의 `schedule`(cron)은 정각보다 몇 분 밀릴 수 있습니다.

## 공개 저장소 보안
- 공개 저장소여도 **Secrets 값은 GitHub이 암호화해 숨기고 로그에서 `***`로 가립니다.**
- 이 코드는 채팅 원문, 방 이름, 토큰, API 키, 응답 본문을 **로그에 출력하지 않습니다.** (개수·토큰 수·검색 쿼리 수·HTTP 상태 코드·커서만 출력)
- 전송 전 비밀키 패턴 마스킹(`redact_secrets`)을 한 번 더 거칩니다.
- `pull_request` 트리거는 넣지 않았습니다. `workflow_dispatch`만 있어서 남이 내 키로 봇을 돌릴 수 없습니다.
- `context.md`와 커밋 메시지에 개인정보를 적지 마세요.
