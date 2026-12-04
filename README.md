# whatif-simulation

2초 동안 관측한 축구 장면에서 다음 6초 동안 공과 22명 선수의 움직임, 공 소유자를 생성하는 확산(diffusion) 모델입니다. [JointDiff](https://guillem-cf.github.io/JointDiff/) (ICLR 2026)를 구현하고, 관측이 끝날 때 공을 가진 선수(actor)의 행동 하나를 조건으로 넣는 **행동 가이드**를 더했습니다. 행동을 실제와 다르게 넣으면 "이 선수가 다른 선택을 했다면?"을 시뮬레이션할 수 있습니다.

## 설치

Python 3.12에서 확인했습니다. GPU를 쓰려면 torch는 CUDA 버전에 맞는 빌드로 설치합니다.

```bash
pip install -r requirements.txt
```

## 소스코드 개요

| 파일 | 역할 |
|---|---|
| `inference.py` | 학습된 모델로 test 장면마다 K개(기본 20)를 생성해 `saved/{trial}/samples/test.npz`에 저장합니다. `load_model`, `load_dataset`, `generate_split`은 다른 코드에서 가져다 씁니다 |
| `eval.py` | 생성 결과의 지표를 계산해 `saved/{trial}/eval.json`에 저장합니다 |
| `visualize.py` | 장면을 mp4로 그립니다 ([animations 파일명](#animations-파일명)) |
| `models/diffusion.py` | JointDiff 본체입니다. 위치는 Gaussian, 소유자는 multinomial 확산으로 함께 생성합니다(`sample`) |
| `models/denoiser.py` | Denoiser(시간축 attention → 가이드 주입(CrossGuid) → 선수 간 attention)입니다 |
| `models/social.py`, `models/temporal.py`, `set_transformer/` | Denoiser가 쓰는 attention 모듈입니다 |
| `datatools/dataset.py` | `SceneDataset`: 장면, 소유자, 행동 라벨을 모델 입력으로 읽습니다 |
| `datatools/action_guide.py` | 행동 라벨, 관측만으로 actor를 정하는 규칙(`certain_actors`), 생성 결과가 행동을 따랐는지 판정(`performed_targets`)을 맡습니다 |
| `datatools/metrics.py` | SADE, Acc 등 지표입니다 |
| `datatools/animator.py`, `datatools/matplotsoccer.py` | 경기장과 선수를 그립니다 |
| `datatools/config.py` | 경로, 프레임 수, 좌표 배율 같은 상수입니다 |
| `train.py`, `scripts/trial.sh`, `datatools/preprocess.py` | 학습과 전처리입니다. 추론만 한다면 쓰지 않습니다 |

## 모델

네 모델의 가중치를 공유합니다. 모두 `custom` 데이터로 학습했고 구조는 같습니다. 관측 구간에서는 위치와 함께 속도·가속도도 입력으로 받습니다.

| 모델 | 행동 가이드 | 공 소유자 | 의미 |
|---|---|---|---|
| 527 | 없음 | 위치와 함께 생성 (joint) | 관측만 보고 미래를 생성하는 기본 모델 |
| 577 | 없음 | 생성한 위치에서 계산 (w/o joint) | 527에서 소유자 생성을 뺀 모델 |
| 720 | `[actor, target]` | 위치와 함께 생성 (joint) | 행동 가이드 모델. 반사실 생성에 씁니다 |
| 770 | `[actor, target]` | 생성한 위치에서 계산 (w/o joint) | 720에서 소유자 생성을 뺀 모델. 가이드를 거의 따르지 않습니다 |

w/o joint 모델의 소유자는 생성한 위치에서 공 1.5 m 안의 가장 가까운 선수로 정합니다(없으면 무소유).

가중치는 `saved/{모델}/args.json`(학습 설정)과 `saved/{모델}/model/state_dict_best.pt`에 둡니다. `eval.json`은 아래 성능 표의 원본입니다.

### 성능 (test 793장면, 장면당 20개 생성)

| 모델 | SADE min / avg (m) | SFDE min / avg (m) | Acc max / avg | 무소유 비율 | 조건 준수율 (전체 / 패스 / 드리블) |
|---|---|---|---|---|---|
| 527 | 2.82 / 4.20 | 5.71 / 9.59 | .70 / .50 | 50% | 37% / 23% / 53% |
| 577 | 2.67 / 4.04 | 5.45 / 9.28 | .73 / .47 | 56% | 36% / 17% / 57% |
| 720 | 2.75 / 4.09 | 5.63 / 9.42 | .78 / .58 | 53% | 74% / 67% / 81% |
| 770 | 2.77 / 4.08 | 5.63 / 9.39 | .69 / .50 | 72% | 31% / 16% / 48% |
| 정답 | | | | 42% | 95% |

720은 가이드 없는 527보다 조건 준수율이 두 배이고 위치 오차와 Acc도 낫습니다. 770은 가이드가 거의 듣지 않아 준수율이 가이드 없는 577과 비슷합니다.

- **SADE** (Scene Average Displacement Error, 장면 평균 변위 오차): 생성한 6초(30프레임) 동안 공을 포함한 23개 에이전트와 정답 사이 거리의 평균입니다. 장면 하나에 생성 결과 하나씩 재므로, 에이전트마다 따로 가장 가까운 결과를 고르지 않습니다. min은 20개 중 가장 작은 값, avg는 20개의 평균입니다.
- **SFDE** (Scene Final Displacement Error, 장면 최종 변위 오차): SADE와 같은 거리를 마지막 프레임(관측 끝에서 6초 뒤)에서만 잽니다.
- **Acc**: 생성한 소유자가 정답 소유자와 같은 프레임의 비율입니다(20개 중 max / 평균). 미래의 절반가량이 무소유라서, 전부 "무소유"라고 답해도 .45 안팎이 나옵니다.
- **무소유 비율**: 공 1.5 m 안에 선수가 없는 프레임의 비율입니다. 정답과 비교해서 읽습니다. 정답보다 높을수록 공이 선수와 떨어져 혼자 움직이는 장면이 많다는 뜻입니다.
- **조건 준수율**: 평가 대상 장면에서 생성 결과의 actor가 그 장면의 실제 행동(라벨)을 한 비율입니다(20개 평균). 평가 대상은 관측만으로 정한 actor가 라벨의 actor와 같은 장면(test 571개, 72%)입니다. 패스는 2초 안에 target에게 공이 가면, 드리블은 2초 넘게 갖고 있거나 5 m 넘게 몰고 가면 따른 것으로 봅니다. 정답 장면에 같은 판정을 적용해도 95%라서, 이 값이 판정 방식의 상한입니다. 가이드가 없는 527과 577도 같은 방식으로 계산하며, 가이드 효과를 볼 때 기준선으로 씁니다.

## custom 데이터

`data/custom/sportec/`에 있습니다. Sportec Open DFL Dataset 7경기를 경기 단위로 나눴습니다: train 5경기(2,910장면), valid 1경기(574), test 1경기(793, `J03WR9`). 추론에는 `test*` 파일만 있으면 됩니다.

- **장면**: 5 fps로 40프레임(8초)입니다. 앞의 10프레임(2초)이 관측, 뒤의 30프레임(6초)이 생성 구간입니다. 경기가 멈추지 않은 구간을 절반씩 겹쳐 잘랐습니다.
- **슬롯**: 0 = 공, 1–11 = home, 12–22 = away입니다. 팀 안의 순서는 DFL 포지션 순이라 1과 12가 골키퍼입니다.
- **좌표**: 경기장 중심이 원점인 미터 단위입니다. 경기장은 x −52.5 ~ 52.5, y −34 ~ 34이고, 선수가 경기장 밖에 있으면 이 범위를 조금 벗어납니다. home 팀은 항상 왼쪽 진영(x < 0)을 지킵니다.

| 파일 | 내용 |
|---|---|
| `test.npy` | (장면, 40, 23, 6) float32. 슬롯마다 x, y, vx, vy, speed, accel |
| `test_poss.npy` | (장면, 40) int8. 프레임별 소유자 슬롯이며 0은 무소유입니다. 이벤트 데이터로 정했습니다 |
| `test_meta.csv` | 장면의 경기, 하프, 에피소드, 첫 프레임 번호(원본 25 fps 기준)와 `slot_1` ~ `slot_22`의 선수 ID(`home_등번호`) |
| `test_action.csv` | 장면의 행동 라벨 (아래 표) |

장면 번호는 이 파일들의 행 번호(0부터)이고, animations 폴더의 장면 번호와 같습니다.

`samples/{장면}/`에는 [animations](#animations-파일명)에 영상으로 그린 생성 결과의 원본 배열이 있습니다. 파일 이름은 같은 영상과 같습니다.

| 파일 | 내용 |
|---|---|
| `{장면}_{모델}_{SADE}.npy` | (40, 23, 2) float32. 위치(m)이며 좌표계는 `test.npy`와 같습니다. 앞 10프레임은 관측 그대로입니다 |
| `{장면}_{모델}_{SADE}_poss.npy` | (40,) int8. 생성한 소유자 슬롯입니다 |

`test_action.csv`의 열:

| 열 | 뜻 |
|---|---|
| `actor` | 관측이 끝날 때(영상 시작 후 2초) 공을 가진 선수입니다. 그때 공이 날아가는 중이면 그 뒤에 실제로 공을 잡은 선수입니다. 관측 이후의 기록으로 정한 정답 라벨입니다. 0은 없음입니다 |
| `target` | 패스면 받은 동료(실패한 패스면 의도한 동료), 드리블이나 뺏김이면 actor 자신입니다. 0은 가이드 없음(슛, 의도가 불분명한 터치)입니다 |
| `label` | `pass`, `failed_pass`, `dribble`, `lost`(뺏김), `shot`, `unclear`, `no_actor` |
| `certain_actor` | 관측(앞 2초)만으로 정한 actor입니다. 0이면 관측만으로는 확실하지 않은 장면입니다 ([아래](#actor와-certain_actor)) |
| `release`, `anchor_delay`, `hold`, `max_disp` | 공을 내준 이벤트, actor가 공을 잡기까지 걸린 시간(초), 보유 시간(초), 이동 거리(m)입니다. 라벨의 근거입니다 |

### actor와 certain_actor

관측 종료 시점(영상 시작 후 2초)에 선수가 공을 잡고 있으면 그 선수가 actor인 것이 확실합니다. 하지만 공이 날아가고 있으면 2초 시점에는 누가 받을지 몰라 actor를 특정할 수 없습니다. `actor` 열은 그 뒤에 실제로 누가 받았는지 보고 정한 것이라, 관측만 주어지는 반사실 생성에는 쓸 수 없습니다. 그래서 공의 궤적과 선수의 위치·속도로 공을 받을 선수를 추론하고, 그 선수가 확실할 때만 `certain_actor`에 기록합니다.

- **공을 잡고 있을 때**: 관측 끝의 소유자가 공 2 m 안에 있으면 그 선수입니다.
- **공이 날아가고 있을 때**: 공과 선수가 관측 끝의 속도 그대로 움직이되, 선수는 최대 7 m/s²로 방향을 틀 수 있다고 봅니다. 이 가정으로 선수마다 공 1.5 m 안에 들어오는 시간을 계산합니다. 가장 빠른 선수가 1초 안에 닿고 두 번째 선수보다 0.6초 이상 빠르면 그 선수입니다. 방금 공을 찬 선수는 후보에서 뺍니다.
- **그 밖의 경우**: 0이며, 반사실 생성과 평가에서 뺍니다.

test 793장면 중 79%에 `certain_actor`가 있고, 그중 91%가 실제 `actor`와 같습니다. 평가는 둘이 같은 571장면(72%)에서만 합니다.

## animations 파일명

`visualize.py`는 `animations/{데이터셋}/{장면}/`에 영상을 저장합니다. 모델을 실행하는지는 옵션에 따라 다릅니다.

- `--views`(기본): `inference.py`가 저장해 둔 생성 결과(`saved/{모델}/samples/test.npz`)를 그립니다. 모델을 실행하지 않으므로 먼저 `python inference.py --trial 720`을 돌려 두어야 합니다. 예: `python visualize.py --trial 720 --scenes 0 5 --views min true best random`
- `--target`: 실행할 때마다 모델로 바로 생성해 그립니다. `inference.py`가 필요 없습니다.
- `--trial` 없이 `--dataset custom`: 정답만 그립니다.

| 파일 | 내용 |
|---|---|
| `{장면}_true.mp4` | 정답만 그립니다 (`--views true`, 또는 `--trial` 없이 `--dataset custom`) |
| `{장면}_{모델}_min.mp4` | SADE가 가장 낮은 생성 결과를 정답 위에 겹쳐 그립니다 |
| `{장면}_{모델}_{SADE}.mp4` | 생성 결과 하나만 그립니다. SADE를 cm 단위 네 자리로 씁니다(`0328` = 3.28 m). `best`는 SADE가 가장 낮은 것, `random`은 나머지 중 무작위 2개입니다 |
| `{장면}_{모델}_{팀}{번호}.mp4` | 행동 가이드의 target을 바꿔 생성한 결과 하나만 그립니다. target을 팀과 영상 속 선수 번호(슬롯) 두 자리로 씁니다(`home06`, `away22`). `--target 0`(가이드 없음)은 SADE로 씁니다 ([행동 가이드로 생성하기](#행동-가이드로-생성하기)) |

- 선수에는 슬롯 번호(home 1–11, away 12–22)가 적혀 있고, 소유자는 흰 테두리로 표시합니다.
- 공은 흰 원입니다. 겹쳐 그린 정답은 생성 구간에만 작고 반투명하게 나오며, 정답의 공은 금색 별입니다.
- 행동 가이드 모델은 가이드를 경기장 아래에 적습니다(`18 → 20`, `18 dribble`, `no action`).

## 행동 가이드로 생성하기

가이드는 `[actor, target]` 두 슬롯입니다. 영상이 필요하면 `visualize.py --target`을 쓰고, 생성한 배열이 필요하면 Python 코드에서 직접 생성합니다.

- **actor**: 그 장면의 `certain_actor`를 씁니다. `certain_actor`가 0인 장면은 쓰지 않습니다. 평가에는 `certain_actor == actor`인 장면만 썼습니다.
- **target**: actor와 같은 팀 선수를 주면 그 동료에게 패스, actor 자신을 주면 드리블(2초 넘게 갖고 있거나 5 m 넘게 몰고 감)입니다. 번호는 영상 속 선수 번호(슬롯)를 그대로 씁니다. actor가 home이면 1–11, away면 12–22 중에서 고릅니다. 상대 팀 선수는 학습에 없던 입력이라 받지 않습니다.

### 영상으로 보기

```bash
python visualize.py --trial 720 --scenes 318 --target 0 5 3 1
```

- `--target`에는 0(가이드 없음) 또는 영상 속 선수 번호를 줍니다. 장면 318의 actor 3은 home이라 1–11 중에서 고르고, actor가 away인 장면이면 12–22 중에서 고릅니다.
- 위 명령은 장면 318의 actor(3)에 대해 가이드 없음(0), 5에게 패스, 드리블(3 자기 자신), 1에게 패스를 각각 20개씩 생성합니다.
- 가이드를 따른 첫 결과를 `animations/custom/318/318_720_home05.mp4`, `_home03.mp4`, `_home01.mp4`로 저장합니다. 따른 결과가 없으면 첫 결과를 그립니다. 가이드 없음은 첫 결과를 `318_720_{SADE}.mp4`로 저장합니다.
- 화면에는 `[318] home01: mode 1, sade 3.6980, guide 3 → 1, followed True (10/20)`처럼 몇 개가 가이드를 따랐는지 나옵니다.
- 모든 target에 같은 noise를 써서 가이드만 다른 결과를 비교할 수 있습니다. `--seed`를 바꾸면 다른 결과가 나옵니다.
- actor는 그 장면의 `certain_actor`입니다. `certain_actor`가 0인 장면이나, actor와 다른 팀의 슬롯을 주면 오류를 냅니다.
- `inference.py`를 미리 돌리지 않아도 됩니다.

### 코드에서 생성하기

아래 코드는 repo 최상위 폴더에서 실행합니다.

```python
import numpy as np
import torch
from torch.utils.data import Subset

from datatools.action_guide import performed_targets
from inference import generate_split, load_dataset, load_model

model, args, device = load_model(720)  # saved/720/: GPU가 있으면 GPU를 씁니다 (CUDA_VISIBLE_DEVICES로 고름)
dataset = load_dataset(args, "test")  # data/custom/sportec/test*

scene = 5  # test 장면 번호
actor = int(dataset.actions[scene, 2])  # certain_actor (0이면 쓰지 않음)
target = 20  # 같은 팀 동료 = 패스, actor 자신 = 드리블

dataset.guide = dataset.guide.clone()
dataset.guide[scene] = torch.tensor([actor, target])
torch.manual_seed(0)  # seed가 다르면 다른 미래가 나옵니다
pos, poss = generate_split(model, Subset(dataset, [scene]), n_modes=20, batch_size=1, device=device)
# pos (1, 20, 40, 23, 2): 위치(m). 앞 10프레임은 관측 그대로입니다
# poss (1, 20, 40): 소유자 슬롯

done = performed_targets(pos, poss, np.array([actor]), dataset.fps)[0]  # (20,) 각 결과에서 actor가 실제로 한 행동의 target
print((done == target).mean())  # 가이드를 따른 비율
```

- 생성은 확률적이라서 같은 가이드를 줘도 매번 결과가 다릅니다. 모델이 가이드를 항상 따르지도 않습니다. 실제 행동과 다른 동료를 줄수록, 그 동료가 공에서 멀수록 따르는 비율이 낮습니다. 720으로 평가 대상 50장면에서 쟀을 때 실제 행동은 70%, 드리블로 바꾼 경우는 68%가 따랐습니다. 다른 동료로 바꾼 패스는 33%였고, 그 동료가 공에서 15 m 이내면 52%, 15–30 m 37%, 30–50 m 24%, 50 m 넘으면 6%였습니다. 770은 실제 행동도 32%만 따르므로 반사실 생성에는 720을 씁니다. 그래서 `performed_targets`로 따른 결과만 골라 쓰는 편이 안전합니다(`visualize.py --target`은 이렇게 고릅니다).
- 가이드를 바꾸지 않고 `python inference.py --trial 720`을 실행하면 모든 test 장면을 실제 행동으로 생성합니다.
