# 코비 동작 변환 사용법

Kimodo가 만든 사람 동작을 코비 로봇(관절 20개)의 동작으로 바꾸고, 화면에서 재생합니다.

```
서버: 글 → Kimodo → 사람 동작(npz)
맥북: 사람 동작(npz) → 코비 동작으로 변환 → 재생
```

변환과 재생에는 GPU가 필요 없습니다.

---

## 1. 폴더 구성

```
kobi retargeting/
├── kobi_retarget.py   변환
├── foot_lock.py       발 고정과 속도 제한 (kobi_retarget.py가 불러와서 씀)
├── play.py            재생, 영상 저장
├── kobi-robot/        코비 로봇 모델 (GitHub에서 받음)
├── motions/           Kimodo로 만든 npz를 넣는 곳
└── result/            변환 결과 (자동으로 생김)
```

파이썬 파일 세 개는 꼭 같은 폴더에 두세요.

---

## 2. 설치 (처음 한 번만)

```bash
conda create -n kobi python=3.11 -y
conda activate kobi
python -m pip install numpy scipy mujoco
conda install -c conda-forge ffmpeg -y
```

파이썬 파일이 있는 폴더에서 로봇 모델을 받습니다.

```bash
git clone https://github.com/mgm136044/kobi-robot
mkdir -p motions
```

설치가 잘 됐는지 확인합니다. 버전 숫자가 나오면 됩니다.

```bash
python -c "import mujoco; print(mujoco.__version__)"
```

---

## 3. 사용 방법

터미널을 새로 열 때마다 환경을 켜고 폴더로 이동합니다. 폴더 이름에 띄어쓰기가 있어서 따옴표가 필요합니다.

```bash
conda activate kobi
cd "$HOME/Desktop/kobi retargeting"
```

아래 예시는 `motions/output.npz`를 쓸 때입니다. 다른 파일이면 `output`만 바꾸세요.

### 3-1. 변환하기

```bash
python kobi_retarget.py --kobi kobi-robot --out result motions/output.npz
```

`result/output_qpos.npz`가 생기면 성공입니다.

여러 개를 한 번에 바꿀 수도 있습니다.

```bash
python kobi_retarget.py --kobi kobi-robot --out result motions/*.npz
```

### 3-2. 창으로 보기

맥에서는 `python`이 아니라 `mjpython`입니다. 마우스로 돌려 볼 수 있고, 창을 닫으면 끝납니다.

```bash
mjpython play.py --kobi kobi-robot result/output_qpos.npz
```

윈도우와 리눅스에서는 `mjpython` 대신 `python`을 씁니다.

### 3-3. 영상으로 저장하기

코비 옆에 원래 사람 동작을 뼈대로 같이 그립니다.

```bash
python play.py --kobi kobi-robot result/output_qpos.npz --human motions/output.npz --video output.mp4
```

사람 뼈대가 필요 없으면 `--human motions/output.npz`를 빼면 됩니다.

---

## 4. 자주 쓰는 옵션

없어도 됩니다. 필요할 때만 명령 끝에 붙이세요.

**변환 (`kobi_retarget.py`)**

| 옵션             | 뜻                                                        | 기본값    |
| ---------------- | --------------------------------------------------------- | --------- |
| `--speed 0.6`    | 모터 최고 속도의 몇 배까지 쓸지. 작을수록 느리고 부드러움 | 0.8       |
| `--no-foot-lock` | 발 고정과 속도 제한을 끔. 고치기 전과 비교할 때 사용      | 켜져 있음 |
| `--fps 30`       | npz의 1초당 프레임 수. Kimodo는 30이라 보통 그대로 둠     | 30        |

**재생 (`play.py`, 영상으로 저장할 때만 적용)**

| 옵션        | 뜻                             | 기본값    |
| ----------- | ------------------------------ | --------- |
| `--view 90` | 카메라 각도. 0은 정면, 90은 옆 | 30        |
| `--zoom`    | 다리만 크게 보기               | 꺼져 있음 |

---

## 5. 결과 파일

**`result/output_qpos.npz`**: 코비의 동작

| 이름          | 내용                                                                |
| ------------- | ------------------------------------------------------------------- |
| `qpos`        | 프레임마다 숫자 27개 = 몸 위치 3 + 몸 회전 4 + 관절 각도 20(라디안) |
| `fps`         | 1초당 프레임 수                                                     |
| `joint_names` | 관절 20개의 이름. `qpos`의 관절 순서와 같음                         |

**`result/report.json`**: 변환이 잘 됐는지 잰 값. 변환할 때마다 새로 덮어씁니다.

| 이름                           | 내용                                | 좋은 값             |
| ------------------------------ | ----------------------------------- | ------------------- |
| `shell_violation_frames_after` | 겉껍데기 충돌 규칙을 어긴 프레임 수 | 0                   |
| `over_speed`                   | 속도 제한을 넘은 관절               | 비어 있음           |
| `foot_slip_mps`                | 디딘 발이 밀리는 속도(m/s)          | 0에 가까울수록 좋음 |

---

## 6. 코비에 맞는 동작

| 잘 맞음                          | 어려움                                                    |
| -------------------------------- | --------------------------------------------------------- |
| 걷기, 천천히 걷기, 살금살금 걷기 | 앉기, 쪼그리기, 바닥의 물건 줍기 (무릎이 60도까지만 굽음) |
| 옆을 가리키기                    | 춤 (허리가 없음)                                          |
| 고개 돌려 보기                   | 박수, 팔짱 (두 팔이 앞에서 만나지 못함)                   |

---

## 7. 문제가 생기면

**`No module named 'mujoco'`**
다른 파이썬에 설치된 경우입니다. 환경을 켰는지 확인하고 다시 설치하세요.

```bash
conda activate kobi
python -m pip install mujoco
```

그래도 안 되면 `python --version`이 3.11인지 확인하세요. 아니면 2번 설치를 처음부터 다시 합니다.

**`No module named 'foot_lock'` 또는 `'kobi_retarget'`**
파이썬 파일 세 개가 같은 폴더에 있는지 확인하세요.

**맥에서 창이 안 뜨고 `mjpython`을 쓰라고 나옴**
`python play.py` 대신 `mjpython play.py`로 실행하세요.

**`No such file or directory: 'ffmpeg'`**
영상 저장에 필요한 프로그램이 없는 것입니다.

```bash
conda install -c conda-forge ffmpeg -y
```

**`SOMA 30/77관절 모션이 아닙니다`**
SOMA가 아닌 모델로 만든 npz입니다. Kimodo의 SOMA 모델로 다시 만드세요.

**결과 파일 이름이 이상함**
입력 파일 이름이 `motion.npz`이면 파일이 들어 있는 폴더 이름이 결과 이름이 됩니다.

---

## 8. 알아 둘 점

- 계산된 관절 각도를 그대로 보여 주는 것이라 **중력과 균형은 들어 있지 않습니다.** 실제 로봇이 이대로 서 있을 수 있다는 뜻은 아닙니다.
- 이 결과를 실제 로봇에 바로 넣지 마세요. 넘어지거나 부품이 상할 수 있습니다.
- 코비 모델이 바뀌면 `kobi-robot`을 새로 받고 다시 변환해야 합니다.
