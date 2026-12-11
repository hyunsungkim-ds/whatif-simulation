# AI618 Team 3 사용자 연구

AI618 Team 3의 축구 장면 사용자 연구 페이지입니다. 참가자는 먼저 두 퀴즈로 축구 장면을 얼마나 잘 읽는지 확인합니다. 이어서 실제 경기와 whatif-simulation의 모델 결과를 보고 실제 장면일 가능성이 높은 순서대로 영상을 정렬합니다. 마지막으로 패스할 선수를 직접 고르고 모델이 생성한 플레이를 평가합니다.

과제 번호는 저장소 README의 Q1–Q5입니다. 코드와 기록의 과제 ID는 괄호 안의 이름입니다.

| 과제 | 장면 수 | 장면 구성 | 참가자 응답 |
|---|---:|---|---|
| Q1 패스 선택 예측 (`select`) | 연습 1 + 5 | 패스 직전 2초 영상(25 fps). 공을 가진 팀이 파랑입니다. | 공을 받을 파랑 선수의 번호 1개 |
| Q2 패스 성공 예측 (`success`) | 연습 1 + 5 | 같은 형식의 영상. 패스를 받을 동료에 검은 테두리가 있습니다. | 장면마다 성공 / 실패, 다섯 장면의 성공 가능성 순위 1–5위 |
| Q3 실제 장면 맞추기 1 (`q1`) | 10 | 영상 3개. 정답, 모델 527, 모델 577 | 후보 순위 1–3위와 확신 1–5점(점수마다 뜻을 붙입니다) |
| Q4 실제 장면 맞추기 2 (`q2`) | 10 | 영상 4개. 정답, 모델 527의 SADE 최소 후보 1개와 무작위 후보 2개 | 후보 순위 1–4위와 확신 1–5점 |
| Q5 선택 결과 시뮬레이션 (`q3`) | 5 | 2초 관측 영상의 마지막 화면에서 팀원을 누르거나 번호 버튼을 선택합니다. 공 소유자 본인을 고르면 드리블입니다. | 모델 720이 선택할 때마다 새로 생성한 결과를 봅니다. 지시 이행(고른 대로 움직였다), 실제 경기 개연성(실제 경기에서 나올 법하다), 결과 검토에 도움(선택한 플레이의 결과를 검토하는 데 도움이 되었다)을 각각 1–5점으로 평가합니다. 12-11 전 기록은 1–7점이고, 세 번째 문항이 "경기 분석에 쓸 만하다"였습니다. |

## 폴더 배치

이 폴더를 whatif-simulation 옆에 두면 모델 저장소 경로는 `../whatif-simulation`입니다. 저장소 안의 `whatif-simulation/userstudy_web/`에 두면 경로는 `..`입니다. `sim/whatif_path.py`가 두 배치를 구분합니다. `WHATIF_DIR`를 지정하면 그 경로가 우선합니다.

## 실행

연구 서버는 Python 표준 라이브러리만 사용합니다. 두 서버 중 생성 서비스에만 `whatif` 환경이 필요합니다. Python 3.12와 whatif-simulation의 `requirements.txt`를 사용합니다. GPU 워크스테이션 기준 PyTorch 빌드는 `2.4.0+cu121`입니다. 요구 사항 파일은 `torch==2.4.0`을 지정합니다.

```sh
conda create -n whatif python=3.12
conda activate whatif
# whatif-simulation/userstudy_web/ 배치
python -m pip install -r ../requirements.txt
# 두 폴더가 나란한 배치에서는 위 설치 명령 대신 다음을 실행합니다.
# python -m pip install -r ../whatif-simulation/requirements.txt
```

| 개발 명령 | 동작 |
|---|---|
| `./dev.sh start` | 생성 서비스(127.0.0.1:8793)를 시작한 뒤 연구 서버(127.0.0.1:8792)를 연결합니다. |
| `./dev.sh status` | 두 서버와 개발 터널의 상태를 표시합니다. |
| `./dev.sh tunnel` | 개발 서버에 별도 Cloudflare quick tunnel을 열고 주소를 표시합니다. |
| `./dev.sh stop` | 개발 터널과 두 서버를 종료합니다. |
| `./dev.sh restart` | 종료 후 두 서버를 다시 시작합니다. |

개발 페이지는 `http://127.0.0.1:8792/`입니다. 영어 화면은 `?lang=en`으로 엽니다. `SIM_PYTHON`의 기본값은 `$HOME/miniconda3/envs/whatif/bin/python`입니다. `SIM_GPU`의 기본값은 `0`입니다. 보이는 GPU가 없으면 CPU를 사용합니다. 로그와 PID는 개발 사본의 `run/`에 남습니다.

**개발 사본에서는 배포 스크립트 `public.sh`를 실행하지 마세요.** 배포 사본의 `start`는 연구 서버(127.0.0.1:8791)와 Cloudflare quick tunnel을 시작합니다. GitHub Pages 고정 주소(`https://dhyeonk-0008.github.io/ai618/`)가 새 터널로 연결되도록 갱신합니다. 쿼리 문자열도 전달합니다. Pages 갱신에는 로그인된 `gh`가 필요합니다. 배포 시 q3를 사용하려면 생성 서비스를 별도로 띄우고 연구 서버에 `SIM_URL`을 설정합니다.

배포 스크립트의 `status`는 현재 공개 주소를 표시합니다. `restart-server`는 터널 주소를 유지하면서 연구 서버를 다시 시작합니다. `redirect`는 고정 주소의 연결을 갱신합니다. `stop`은 연구 서버와 터널을 종료합니다.

### 로그인과 참여

아이디는 이름이고 비밀번호는 휴대전화 번호 뒤 네 자리입니다. 처음 로그인하면 서버가 계정과 내부 ID(`pid`)를 만듭니다. `responses/accounts.json`에는 계정별 salt와 PBKDF2 비밀번호 해시를 저장합니다. 비밀번호를 5번 틀리면 5분간 로그인이 제한됩니다.

첫 로그인 후 연구 참여에 동의하면 과제가 열립니다. 동의 문구는 `static/i18n.js`의 `consentSections`에 있습니다. 문구를 변경하면 `static/app.js`의 `CONSENT_VERSION`도 올립니다. 현재 버전은 `v5`입니다. `?pid=P01`은 로그인, 동의, 서버 상태 동기화를 건너뛰는 테스트 주소입니다.

로그인 세션은 탭의 `sessionStorage`에 있습니다. 진행 상태는 `localStorage`의 `soccer-study-v4:<pid>`와 서버의 `responses/state/<pid>.json`에 저장합니다. 로그인하면 `saved_at`이 더 최근인 상태에서 이어갑니다. 보내지 못한 응답은 브라우저 대기열에 남아 재전송됩니다.

### 장면 시간과 History

장면과 후보의 표시 순서는 참가자별로 정합니다. 각 과제의 첫 썸네일을 누르면 안내가 열립니다. 장면 타이머는 해당 장면이 열린 탭이 보이는 동안만 흐릅니다. 다시 열면 누적 시간에서 이어집니다. 시간은 1초마다 표시하고 5초마다 저장합니다.

이전·다음 버튼으로 이동하면 작성 중인 답이 저장됩니다. 과제의 모든 장면에 답하면 장면 화면이나 장면 목록에서 **과제 제출**을 누를 수 있습니다. 제출을 확인하면 답이 잠기고 다음 미제출 과제의 장면 목록이 열립니다. 마지막 과제를 제출하면 **History**가 열립니다. 제출한 과제는 장면 목록과 **History**에서 답과 영상을 다시 볼 수 있습니다. **나가기**로 로그아웃한 뒤 다시 로그인하면 마지막 화면에서 이어갑니다.

## 데이터 만들기

`whatif` 환경과 `ffmpeg`가 필요합니다. 이 폴더에서 다음 명령을 실행합니다. 빌드는 기존 `static/media/`를 지우고 다시 만듭니다.

```sh
python sim/build_study.py --videos "/경로/user_study_revised"
```

입력 폴더 번호는 페이지의 문항 번호와 같습니다(Q1·Q2는 퀴즈). 12-11부터 쓰는 영상은 실제 장면, 생성 후보, Q5 관측 영상 모두 공을 소유자 기준으로 다시 만든 것입니다(`inference.py --recon_ball`, 저장소 README의 "공 복원"). 파일명이 이전과 같아서 후보 ID와 `answer_key.json`은 바뀌지 않았습니다.

| 입력 폴더 | 읽는 영상 |
|---|---|
| `Q3_{scene}/` | `{scene}_true.mp4`와 `{scene}_{model}_{SADE cm}.mp4` 형식의 527, 577 후보 각 1개 |
| `Q4_{scene}/` | 정답과 같은 형식의 527 후보 3개. 빌더는 준비된 후보 중 SADE가 가장 작은 하나를 최소 후보로 표시하고 나머지 둘을 무작위 후보로 표시합니다. |
| `Q5_{scene}/` | `{scene}_obs.mp4` |

장면 번호는 whatif-simulation의 custom test split 행 인덱스입니다. 파일명의 SADE는 네 자리 cm 값입니다. 빌더는 q1·q2 후보를 `static/media/<과제>/<장면>/<ID>.mp4`로 복사합니다. ID는 출처를 드러내지 않는 8자리 16진수입니다. 공개 파일 `static/data/study.json`에는 후보 ID와 영상 경로가 들어갑니다. 관리자 집계용 `data/answer_key.json`은 공개 경로 밖에 있습니다. 장면별 후보 ID에 출처(`source`), m 단위 SADE(`sade`), 원래 파일명(`file`)을 연결합니다.

Q1·Q2 퀴즈는 저장소의 `animations/pass_select/`, `animations/pass_success/`에서 만듭니다. `build_study.py`가 마지막에 함께 만들고, 퀴즈만 다시 만들 때는 `python sim/build_quiz.py`를 실행합니다. 연습 문제(순서 0)의 정답은 페이지가 답을 고른 직후 보여 주므로 `study.json`에 들어갑니다. 본 문제 5개의 정답과 모델 확률은 `data/quiz_key.json`에, 정답 이미지는 `data/quiz/`에 둡니다. 서버는 참가자가 그 과제를 제출한 뒤에만 `POST /api/quiz/answers`로 이를 보냅니다. 제출 기록(`task_submit`)이 서버 로그에 없으면 403입니다.

q3는 `test.npy`의 선수 위치, `test_poss.npy`의 점유 정보, `test_action.csv`의 `certain_actor`를 사용합니다. 영상과 같은 Animator 배치(900×600)에서 관측 마지막 프레임의 선수 중심을 구합니다. 왼쪽 위가 원점인 픽셀 좌표가 클릭 위치입니다.

## q3 생성 서비스

1. 선수를 고르면 브라우저가 `POST /api/cond/generate`에 `{pid, scene_id, target}`을 보냅니다. 연구 서버가 생성 서비스에 작업을 등록하고 `job_id`를 돌려줍니다.
2. 작업은 `queued → infer → render → done`으로 진행합니다. 실패하면 `error`입니다. 두 작업까지 동시에 진행하며 나머지는 `queued`에서 기다립니다. 모델 추론은 한 번에 한 배치이고 렌더링은 최대 두 건까지 겹칠 수 있습니다.
3. 브라우저는 `GET /api/cond/job?id=<job_id>`로 상태를 확인합니다. 진행 중이면 400 ms 뒤에 다시 조회합니다. 완료되면 `GET /api/cond/video/<job_id>`로 MP4를 받습니다. 영상 API가 HTTP Range를 지원하지 않아 iOS에서도 전체 영상을 blob으로 받아 재생합니다.

`sim/service.py`는 장면의 공 소유자가 모델 데이터의 `certain_actor`와 일치하는지 확인합니다. 모델 720에 `[certain_actor, target]`을 주고 선택당 기본 50개 후보를 생성합니다(`--modes`, `SIM_MODES`). 같은 선수를 다시 골라도 새 난수 시드로 추론합니다. 모든 후보의 공은 미리 녹화한 영상과 같은 규칙(`datatools.dataset.reconstruct_ball`)으로 다시 만듭니다. 공은 소유자 앞에 붙어 다니고, 소유자 사이에서는 직선으로 감속하며 이동합니다. 보여줄 후보는 다음 순서로 고릅니다.

1. `performed_targets`가 선택한 행동을 수행했다고 판정한 후보만 남깁니다. 이 판정은 공 소유자 번호만 봅니다. 모델이 낸 그대로와 공을 다시 만든 뒤(공이 경기장 밖으로 나가면 이후 소유자가 없어짐) 모두 수행해야 합니다.
2. 그중 모델이 낸 공이 소유자 번호와 맞는 후보만 남깁니다. 공을 내주는 순간과 받는 순간(드리블은 공을 가진 동안의 중앙값) 공과 소유자 사이 거리가 실제 test 장면 같은 거리의 99번째 백분위수 이하여야 합니다. 이 기준은 서비스가 시작할 때 계산하며 약 3.7 m(내줄 때), 3.1 m(받을 때), 2.4 m(드리블)입니다.
3. 남은 후보 중 대표 결과(medoid)를 그립니다. 다시 만든 공, 공 소유자, 받는 선수의 생성 구간 위치로 후보 사이 거리를 재고, 다른 후보들과의 평균 거리가 가장 작은 것을 고릅니다.
4. 남은 후보가 없으면 첫 후보를 그립니다. 참가자 화면에는 따로 알리지 않고(12-10 회의 결정), 아래 `followed`로만 기록합니다.

`pick`에는 모델 번호(`trial`), 그린 후보(`mode`), 표시한 결과가 지시를 따랐는지(`followed`), 판정상 이행 후보 수(`n_followed`), 공 위치까지 맞는 후보 수(`n_valid`), 전체 후보 수(`n_modes`), 선택 방식(`select`), 대표 결과의 평균 거리(`medoid_dist`), 공을 다시 만들었는지(`recon_ball`)가 남습니다. `sim/render.py`는 whatif-simulation의 Animator로 관측 2초와 생성 6초를 그립니다. `visualize.py`처럼 경기장 아래에 지시를 표시합니다. 예를 들어 22번이 19번에게 패스하는 지시는 `guide: 22 → 19`입니다.

| 워크스테이션 측정 조건 | 후보 수 | 추론 시간 | 렌더링 시간 |
|---|---:|---:|---:|
| Quadro RTX 5000 | 20 | 약 0.5초 | 약 2.6초 |
| Quadro RTX 5000 | 50 | 약 1.0초 | 약 2.6초 |
| Quadro RTX 5000 | 100 | 약 1.8초 | 약 2.6초 |
| CPU 2스레드 | 20 | 약 10초 | — |

q3 다섯 장면의 선택지 55개를 시드 5개씩(275번) 생성해 보면(공 복원 전, 12-10 측정), 지시를 따르지 않은 결과를 보여 주는 경우(`followed` false)는 후보 20개일 때 62번, 50개일 때 41번입니다. 대부분은 판정상 이행 후보가 하나도 없는 경우이고(20개 56번, 50개 34번), 공 위치 기준 때문에 새로 생기는 경우는 6–7번입니다. 공 위치 기준은 판정상 이행 후보의 약 21%를 제외합니다. 자기 팀 골키퍼에게 보내는 패스처럼 모델이 거의 따르지 않는 선택지가 있습니다.

## 응답 기록

`responses/<pid>.jsonl`에 응답을 한 줄씩 저장합니다. 공통 필드는 `pid, name, session_id, record_id, type, lang, task, task_order, item_order, ua, viewport, t_client`입니다. 서버가 UTC 수신 시각 `t_server`를 붙입니다. `task_order`와 `item_order`는 과제와 장면을 처음 연 순서입니다.

| 기록 | 주요 필드와 의미 |
|---|---|
| 동의 `consent` | `consent_version, agreed_at`. 참가자 이름은 공통 필드 `name`에 있습니다. |
| 제출 `submit` | `scene_id, item_index, item_number, revision, t_item_ms, t_visit_ms, visits, play_events, study_order`. 인덱스는 0부터, 화면 번호는 1부터이며 과제 단위 제출의 revision은 1입니다. 시간은 장면 누적값과 이번 방문값입니다. |
| 과제 제출 `task_submit` | 참가자 순서대로 장면별 `submit`을 기록한 뒤 `scene_ids`와 장면 누적 시간의 합 `t_task_ms`를 기록합니다. |
| 방문 `visit` | 제출 없이 장면을 떠날 때 `scene_id, item_number, revision, t_visit_ms, t_item_ms`를 남깁니다. |
| 로그아웃 `logout` | `completed`는 과제별 제출 장면 수입니다. `item_times`는 과제·장면별 누적 시간(ms)입니다. |

q1·q2 제출에는 `display_order`(A부터의 후보 ID), `ranking`(1위부터의 후보 ID), `ranks`(ID별 순위), `rank_events`, `layout`, `confidence`가 추가됩니다. 확신 1–5점에는 화면에 뜻을 함께 적습니다(12-11부터): 1 무작위로 선택, 2 AI 같은 장면을 낮은 순위로, 3 꼴찌는 AI 생성이라고 생각, 4 1위가 실제일 확률이 높음, 5 1위가 실제이고 나머지 순위도 맞음. 문구는 `i18n.js`의 `confidenceLevels`입니다. 순위 변경 이벤트는 `candidate, rank, prev, t`를 담습니다. 두 후보의 순위를 맞바꾸면 같은 누적 시간에 두 건이 남습니다.

q1·q2는 후보 영상을 한 줄로 위아래에 놓고, 영상마다 재생 버튼·재생 위치·순위 칸을 붙입니다(12-10 회의). 자동 재생은 하지 않고, 한 영상을 재생하면 재생 중이던 다른 영상은 멈춥니다. 이때 `layout`은 `list`입니다. 그 전 기록은 q1이 `carousel`, q2가 `grid` 또는 `tabs`입니다. 재생 이벤트(`play_events`)는 `type`(`play`, `pause`, `seek`, `replay`), `t_ms`, 후보 `candidate`, 영상 위치 `time`을 담습니다. 다른 영상을 재생해서 멈춘 경우는 `automatic: true`입니다. Q1·Q2 퀴즈 영상은 하나뿐이라 열리면 바로 재생하고, 그 재생은 `automatic: true`로 남습니다.

퀴즈의 연습 문제는 답을 고르면 `tutorial` 기록(`scene_id`, `answer`)을 한 번 남깁니다. 본 문제의 `submit`에는 `select`는 `choice`(파랑 선수 번호), `success`는 `success`(참이면 성공)가 추가됩니다. `success`의 `task_submit`에는 장면별 순위 `ranks`, 1위부터의 장면 ID `ranking`, 순위 변경 `rank_events`가 추가됩니다.

채점은 저장소 README의 "Q1·Q2 채점"과 같습니다. 페이지는 제출 직후 결과 화면에서 문제별 정답, 모델 확률, 점수, 정답 이미지를 보여 줍니다. 관리자 Excel도 같은 식으로 계산합니다.

q3 제출에는 선택한 슬롯 순서 `targets`, 생성 시도 목록 `generations`, 세 점수 `ratings`가 추가됩니다. 각 시도는 `target, actor, t_submit_ms, latency_ms, generator, generation_id, stage_ms, ok`를 담습니다. `ratings`의 키는 `follow, realism, useful`이고 값은 1–5입니다. `rating_scale`은 5입니다. 이 필드가 없는 12-11 전 기록은 1–7점입니다. q3 화면은 Q3·Q4처럼 영상을 크게 한 줄로 두고, 세 평가 항목을 영상 아래에 놓습니다.

연구 서버가 완료 상태를 조회하면 `responses/<pid>.generations.jsonl`에 `generation_id, pid, scene_id, target, actor, seed, generator, pick, stage_ms, future, t_server`를 남깁니다. `generation_id`로 제출 기록과 연결할 수 있습니다. `stage_ms`에는 추론과 렌더링 시간이 들어갑니다. `future`에는 화면에 그린 생성 구간의 좌표(`xy`)와 공 소유자 슬롯(`poss`), 모델이 낸 공 좌표(`ball_model`)가 들어갑니다. 이전 기록은 `xy` 대신 `pos` 키를 쓰고, 공은 모델이 낸 그대로입니다.

## 관리자 화면과 Excel

기본 관리자 계정은 `admin` / `1234`입니다. 실제 공개 전 배포 환경에서 `ADMIN_ID`와 `ADMIN_PASSWORD`를 설정합니다. 관리자 로그인은 12시간 유효합니다. 화면에서 참가자 수, 전체 장면을 제출한 참가자 수, 평균 총 시간, 참가자별 진행 상황과 장면별 통계를 확인합니다. **새로고침**으로 집계를 갱신하고 **Excel 내보내기**로 통합 문서를 받습니다.

| 시트 | 내용 |
|---|---|
| 요약 | 장면별 최신 제출을 집계합니다. q1·q2는 출처별 평균 순위와 정답 1위 비율(%)입니다. q3는 세 평가 항목의 1–5점 평균이고, 1–7점 기록은 평균에서 뺍니다. |
| 참가자 | 이름, pid, 동의 시각, 첫 기록과 마지막 기록, 과제별 완료 수, 전체 완료 여부, 총 시간 |
| Q1 패스 선택 | 문제별 선택, 정답, 두 선수의 모델 확률, 점수와 과제 총점 |
| Q2 패스 성공 | 문제별 응답, 실제 결과, 정답 여부, 참가자 순위와 모델 순위, 순위 점수와 과제 총점 |
| Q3 실제 장면 1 | 정답표로 복원한 정답·527·577의 순위와 참가자의 확신 |
| Q4 실제 장면 2 | 정답·527 최소·527 무작위 1·2의 순위와 확신. 무작위 두 후보의 열은 SADE 오름차순입니다. |
| Q5 선택 결과 | 선택한 선수 순서, 생성 시도 횟수, 마지막 성공 생성 ID, 세 점수, 척도(5 또는 이전 기록의 7) |
| 전체 제출 기록 | 재제출을 포함한 제출 차수별 장면, 시간, 제출 시각, 응답 요약 |

## 검증

```sh
node tools/test_app.cjs
python3 tools/test_quiz_admin.py
for f in static/*.js; do node --check "$f"; done
python3 -m py_compile server.py study_admin.py sim/*.py
```
