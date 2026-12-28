# CLOiD · 수건 두 번 접기와 최종 정렬

## 전체 동작을 한 번에 수집하기

`clothdojo` 환경과 NVIDIA GPU가 연결된 터미널에서 실행한다. 아래 명령은 seed 44로 1,000개 장면을 차례로 시도한다. 수건과 로봇의 물리 계산은 모두 CUDA에서 수행한다. 실제 로봇에는 명령을 전송하지 않는다.

```bash
conda activate clothdojo
cd ~/lerobot_cloid
bash examples/cloid_towel/run_gpu.sh sequence 1000
```

| 명령의 마지막 인수 | 목적 |
|---|---|
| `sequence` | seed 43의 기존 세 장면으로 전체 동작 확인 |
| `sequence 1000` | seed 44의 1,000회 시도. 첫 200개 초기 조건은 기존 seed 44와 동일 |
| `successes 1000 1500` | 정렬까지 통과한 1,000개 또는 총 1,500회 도달 시 종료. 목표 미달 시 `target_met`이 false |
| `check`, `pilot`, `full` | 이전 첫 접기 전용 평가 |

`SEED=45` 등으로 시드를 바꿀 수 있다. 기본으로 첫 세 장면만 30 fps RGB 영상으로 저장한다. `RENDER=0`은 영상 생성을 생략한다. 1,000회 물리 성공률은 전체 시도 수가 고정된 `sequence 1000`에서 확인한다.

### 고정 책상 수집이 끝난 뒤 책상 위치 바꾸기

`bash examples/cloid_towel/run_desk_after.sh status`로 기존 seed 47 수집과 새 작업 상태를 확인한다. `lock_held True`는 대기 또는 실행 프로세스가 잠금을 보유한 상태다. `wait`는 기존 수집이 성공 1,000개를 검증할 때까지 기다린다. `run`은 검증이 끝났을 때만 시작하거나 이어서 실행한다. 두 명령 모두 중복 실행을 방지한다.

실행 결과와 로그는 `outputs/cloid_towel_expert/desk_v3_seed48_1000`에 저장한다. 사용 가능한 CUDA 장치가 있으면 한 프로세스로 실행하고, 없으면 CPU에서 MuJoCo와 Newton Style3D를 사용한다. CPU에서는 첫 장면의 커널 준비 후 최대 6개 프로세스를 쓴다. 재개할 때는 기존 장치와 조건을 유지한다. 두 장치에서 결과가 일치한다고 가정하지 않는다.

- `pilot`은 seed 49의 세 가지 수건 배치에 5cm와 20cm 간격을 각각 적용한 6회 비교다. 양쪽 결과가 전부 실패하면 원인 확인을 위해 본수집 전에 멈춘다.
- `generalize`는 seed 48로 최대 1,500회를 시도해 최종 정렬을 통과한 1,000개를 모은다. 간격 5~20cm, 책상 중심의 좌우 위치 ±5cm, 책상 회전 ±3°를 독립적으로 뽑는다. 수건 위치와 각도는 상판 기준으로 샘플링한다. 원래 수건 크기 범위, 보조 파지, 초기 자세와 v3 성공 기준을 유지한다.
- 간격은 로봇 앞면을 X=0.342m로 가정하고 Y=0에서 +X 방향으로 책상 앞 모서리까지 잰다. 상판 모서리와 베이스 외곽 사이의 최소 거리는 따로 계산해야 한다.
- 저장된 XYZ의 원점은 로봇 베이스이고 축은 책상에 맞춘다. 책상 회전각의 반대 각도로 로봇 베이스를 돌려서 물리와 RGB에 동일하게 적용한다. 원래 로봇 좌표계로 옮길 때는 XY에 `Rz(setup.table_yaw_deg)`를 곱한다. 관절각은 그대로 사용한다.
- 각 폴더의 `verified.json`은 저장된 궤적을 다시 채점한 뒤 생성한다. 거리 구간별 시도 수와 성공 수를 기록한다. `stage_rates.json`에 성공 궤적 목록이 있다. 3시점 RGB가 필요하면 `render_rgb.py`에 해당 `generalize`를 `--run`으로, 기존 영상과 분리된 폴더를 `--output`으로 지정한다.

`python examples/cloid_towel/check_desk.py -v`는 동역학을 실행하지 않고 초기 배치, 첫 파지 역기구학, 선행 수집의 완료 조건을 검사한다.

### 같은 장면으로 제어기 비교하기

`sequence`와 `successes`의 기본 경로는 v1이다. `ADAPTIVE=1`은 첫 접기 후 실측한 수건 길이에 따라 당김 거리를 조절하고 554프레임에 반대쪽 끝을 다시 관측하는 v2다. 실험용 `COMPENSATE=1`은 v2를 포함한다. 575프레임에 두 끝의 상대 위치를 읽어 오른손 목표를 590프레임까지 보정하고, 최종 정렬 후에는 접힌 선 바깥으로 손을 뺀 뒤 들어 올린다. 첫 접기와 성공 기준은 같다.

```bash
# 기존 v2 결과가 있으면 첫 줄은 생략한다.
SEED=46 ADAPTIVE=1 RENDER=0 bash examples/cloid_towel/run_gpu.sh sequence 50
SEED=46 COMPENSATE=1 RENDER=0 bash examples/cloid_towel/run_gpu.sh sequence 50
```

실행마다 별도 폴더가 생성된다. 같은 seed와 trial 번호로 `per_trial.csv`를 대조한다. `first_failed_stage`는 최초 탈락 단계이며 `failed_checks`는 중복을 포함한 전체 실패 항목이다. `mean_final_hem_gap_mm`은 접힌 두 끝의 간격이고 `mean_final_position_error_mm`은 목표 위치에서 벗어난 거리다. seed 46은 보정 설계에 사용했으므로 일반화 평가는 새 seed로 한다. 재개할 때는 같은 코드와 옵션을 지정한다.

매 실행마다 출력되는 `Output:` 경로 아래에 `run.log`와 `generalize`가 생긴다. `generalize/progress.json`은 완료된 시도 수와 누적 단계별 통과 수다. 중단 시 같은 명령에 처음 출력된 폴더를 지정하면 저장을 마친 장면은 건너뛰고 미완료 장면은 처음부터 실행한다. 아래의 날짜와 시각은 실제 값으로 바꾼다.

```bash
RESUME=outputs/cloid_towel_expert/gpu_sequence_YYYYMMDD_HHMMSS \
    bash examples/cloid_towel/run_gpu.sh sequence 1000
```

완료 후 저장 궤적으로 모든 지표를 재계산한다. `generalize/stage_rates.json`은 단계별 누적 성공률과 성공 궤적 목록, `per_trial.csv`는 성공·실패 전체 조건과 오차, `results.json`은 전체 보고서다. `folds`와 `aligned`는 전체 과정 통과 수다. 각 궤적은 888개 상태와 887개 명령이다. 마지막 관측에는 후속 명령이 없다. 시뮬레이터의 수건 정점으로 재파지 위치를 계산하며 RGB 인식기는 사용하지 않는다.

### 수집 중 헤드와 양손 RGB 확인하기

`run_gpu.sh collect1000`의 seed 47 수집과 별도 터미널에서 실행한다. `render_rgb.py`는 저장을 마친 성공 궤적의 관절각과 수건 정점을 읽어 MuJoCo EGL로 그린다. 물리를 다시 계산하지 않는다. GPU를 공유하면 수집 속도는 떨어질 수 있다.

```bash
conda activate clothdojo
cd ~/lerobot_cloid
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
# 실물 Episode 6의 관절각으로 렌더링한다. 위치 비교용으로 수건은 숨긴다.
python examples/cloid_towel/render_rgb.py --trial 6 --compare --frames 0 252 410
# 시뮬레이션 trial 006의 수건과 관절 상태를 함께 확인한다.
python examples/cloid_towel/render_rgb.py --trial 6 --frames 0 130 200 360 560 887
# 성공 궤적 하나를 30 Hz로 렌더링한다.
python examples/cloid_towel/render_rgb.py --trial 6
```

기본 출력은 `outputs/cloid_rgb/sequence_v3_seed47`이다. 영상 폴더에는 `top_head.mp4`(640×400), `hand_left.mp4`와 `hand_right.mp4`(1280×1056), 촬영 설정과 원본 경로가 든 `render.json`이 생긴다. 888개 관측에 887개 명령이 대응한다. 마지막 프레임은 종료 관측이다. RGB 파일만으로는 LeRobot 학습 데이터 변환이 끝나지 않는다.

여러 개를 만들 때 `--trial 6`을 `--limit 5`로 바꾸면 처음 5개 성공분을 처리한다. `--limit 1000 --follow`는 다음 성공분을 기다리면서 목표 개수 또는 수집 종료까지 처리한다. 같은 명령을 다시 실행하면 같은 원본과 카메라 설정으로 완성한 영상은 건너뛴다. 다른 수집본은 `--run`에 해당 `generalize` 경로를 지정한다. 카메라를 바꾸거나 다른 수집본을 사용할 때는 `--output`으로 새 폴더를 지정한다.

#### 카메라 보정의 범위

`episode6_cameras.json`은 실물 데이터와 로컬 G2L Omnipicker 모델을 대응시킨 추정값이다. 매 프레임 `base_T_optical = base_T_link(qpos) @ link_T_optical`을 계산한다. 이동 단위는 m이며 광학 좌표축은 오른쪽, 아래, 전방이 각각 +X, +Y, +Z다. `fx_fy_cx_cy`는 저장 영상 해상도의 픽셀 단위다.

- 헤드는 실측 내부 파라미터가 없어 실물 `head_front` 자세를 가정하고 `top_head` 영상 속 두 손목 하우징 중심으로 OpenCV fisheye 모델을 맞췄다. `D` 순서는 k1, k2, k3, k4다. 같은 에피소드에서 피팅에 사용하지 않은 6개 프레임의 하우징 중심 12개에 대한 평균 오차는 1.94 px다. 손끝과 책상 위치의 정확도는 별도로 확인해야 한다.
- 양손은 실물 데이터의 `meta/info.json`에 있는 RGB 내부 파라미터를 사용한다. `D`는 k1, k2, p1, p2, k3 순서로 해석했다. 손목 장착 자세는 열린 상태와 닫힌 상태의 나사 중심을 이용해 추정했다. 같은 점의 피팅 오차는 좌 12.09 px, 우 11.95 px다.
- `python examples/cloid_towel/fit_cameras.py`로 추정값을 다시 출력한다. 실제 RGB의 렌즈 모델과 보정값, 로봇 링크에서 광학 프레임까지의 변환을 확보하면 JSON 복사본을 수정하고 `--rig`로 지정한다. 이미 왜곡 보정된 영상이라면 해당 출력의 내부 파라미터와 왜곡이 없는 pinhole 모델(`opencv_brown`과 0으로 채운 `D`)을 사용한다.
- 책상의 X 위치는 추정값이다. 화면에서 그리퍼는 맞고 책상만 어긋나면 실제 로봇 기준 책상 모서리 좌표를 먼저 확인한다. 보조 파지 중 물체와 패드 사이에 보이는 간격은 카메라 보정과 별도로 확인한다.

### 실물 Episode 6 분석

실물 30 Hz, 888프레임의 헤드·왼손·오른손 영상을 같은 시각에 맞추고, 관절 상태의 순기구학으로 패드 위치를 계산했다. 명령 신호와 실제 개폐 상태는 시차가 있다. 오른손 닫힘이 절반을 넘어간 프레임은 216, 520, 757이고 열리며 절반을 지난 프레임은 394, 682, 835다. 첫 접기의 383~384프레임에는 짧은 열기 명령이 있지만 실제 손은 그때 절반 이상 열리지 않았다.

| 실물 프레임 | 동작 |
|---|---|
| 0~202 | 오른손과 왼손을 차례로 가까운 변 양끝에 접근 |
| 203~232 | 양손 파지 |
| 233~332 | 몸쪽으로 당긴 뒤 들어 올리기 |
| 333~391 | 먼 변으로 넘겨 첫 번째 접기 |
| 392~507 | 양손 해제, 왼손 대기 및 오른손 재접근 |
| 508~564 | 오른손으로 겹친 오른쪽 끝을 잡아 바깥으로 당기기 |
| 565~672 | 오른쪽 끝을 왼쪽으로 넘겨 두 번째 접기 |
| 673~743 | 놓고 새로 생긴 접힌 선으로 접근 |
| 744~824 | 접힌 쪽을 잡고 오른쪽으로 낮게 당겨 정렬 |
| 825~887 | 해제 및 복귀 |

실물 오른손 패드가 765~811프레임에 Y축으로 −298.1 mm 이동해 −444.6 mm에 도달했다. 이를 근거로 최종 접힌 쪽 목표를 Y = −445 mm로 설정했다. 실물 수건 위치를 직접 측정한 값은 아니다. 원본 영상에 단계 이름과 그리퍼 닫힘 비율을 표시하려면 다음을 실행한다.

```bash
python examples/cloid_towel/analyze_episode6.py --output outputs/cloid_towel_expert/episode6_stages --video
```

### 연속 Expert와 판정

실물과 시뮬레이션은 동작별 길이가 다르다. 시뮬레이션에서는 기존 첫 접기를 360프레임까지 실행한 뒤 같은 로봇·수건·접촉 상태에서 계속 진행한다. 이전 첫 접기 파일에는 솔버의 내부 상태가 전부 없기 때문에 새 연속 평가에서는 첫 접기부터 실행한다. ParticleGrasp의 반경 10 mm와 두 겹의 실제 정점 위치를 사용한다. 재파지 때는 접힘 축을 양손을 잇는 방향에서 짧은 변의 방향으로 전환한다. 왼손은 첫 접기 후 수건을 잡지 않는다.

- **360프레임**에 오른쪽 끝의 겹친 두 겹을 다시 찾는다. 420프레임에 오른손을 닫고 528프레임에 반대쪽 끝을 다시 읽어 놓을 위치를 보정한다. 583프레임에 열기 명령을 내린다.
- **647프레임**에 두 번째 접기를 채점하고 새로 생긴 접힌 선에서 정렬용 파지점을 찾는다. 701프레임에 오른손을 닫고 794프레임에 연다.
- **887프레임**에 정렬 결과와 해제 후 안정성을 채점한다. 두 번째 접기와 정렬 모두 원래 수건의 대응점으로 판정한다. 접힌 선 35 mm 이내를 제외한 대응점 중 80% 이상이 위아래 순서와 수평 거리 50 mm를 만족해야 한다. 양 끝 평균 오차 50 mm, 두 축의 크기 오차 60 mm, 최고 높이 80 mm도 검사한다. 최종 우측 가장자리의 Y좌표는 정점의 1백분위수로 추정하고 오차 35 mm, 회전 오차 8° 이내를 요구한다. 이는 시뮬레이션 평가용 초기 기준이다.

실물 궤적 분석과 오프라인 테스트는 물리 스텝을 실행하지 않는다. `python examples/cloid_towel/check_sequence.py -v`로 정점 대응, 수집 중단 후 재개 및 목표 개수 제한을 검사할 수 있다.

## 기존 첫 접기 전용 실험

아래의 Episode 6 재생 기능은 실물 LeRobot 데이터를 30 Hz로 읽고, 프레임 사이에 10회씩 물리 계산을 한다. 기본 범위는 0~420 프레임이며 `--last 887`로 전체 888프레임을 재생한다. 로봇 하드웨어와 통신하지 않는다. 이 예제는 ClothDojo의 기본 Piper 작업과 별개로 실행하며, π0.5 가중치나 기본 셔츠 데이터가 필요 없다.

## 회전과 크기를 바꾼 첫 접기

`run_expert.py`는 [FoldNet++ 논문](https://arxiv.org/pdf/2609.12433)의 키포인트 기반 파지·당김·들기·놓기 순서를 CLOiD 양팔에 적용한다. Episode 6에서 초기 자세와 손목 방향을 가져오고, 시뮬레이터의 수건 정점으로 경로를 계획한다. 실물 카메라로 수건을 인식하는 단계는 포함하지 않는다.

```bash
conda activate clothdojo
cd ~/lerobot_cloid
bash examples/cloid_towel/run_gpu.sh check
```

위 명령은 경로 조정에 사용한 seed 43 세 장면을 실행한다. `pilot`은 같은 세 장면을 확인한 후 seed 45로 새로 뽑은 12개 장면을 `pilot_45`에 별도로 평가한다. `full`은 기존 seed 42의 크기·위치 16개와 새 seed 44의 크기·위치·회전 200개를 실행한다. 실행할 때마다 `outputs/cloid_towel_expert/gpu_<모드>_<시각>` 아래에 로그와 결과를 남긴다. 장면별로 361개 상태, 양팔 14개와 그리퍼 2개의 360개 명령, 파지 정점과 삼각형, 물리 오차를 저장한다. 저장한 궤적을 다시 채점하고 `generalize` 앞 3개를 Episode 6 시점으로 렌더링한다.

```bash
bash examples/cloid_towel/run_gpu.sh pilot
# 전체 평가를 실행할 때
bash examples/cloid_towel/run_gpu.sh full
```

- 모든 모드에서 CUDA가 보이지 않으면 중단한다. 로봇과 손가락·상판 접촉은 MuJoCo Warp, 수건은 Newton Style3D, 파지 보조는 ClothDojo ParticleGrasp와 CUDA 회전 보정으로 300 Hz에 계산한다. Python에서 30 Hz로 역기구학을 풀고 궤적을 기록한다.
- CUDA 그래프 캡처 문제를 진단할 때만 `EAGER=1`을 명령 앞에 붙인다. 그래프 없이 같은 GPU 커널을 실행한다. 영상이 필요 없을 때는 `RENDER=0`을 붙인다. 렌더링 실패 시 저장된 물리 궤적은 유지된다.
- 수건에 손가락 접촉 반력이 양방향으로 전달되는 모델은 사용하지 않는다. 기존처럼 그리퍼가 닫힐 때 10 mm 안에 있는 정점부터 주변 패치를 연결한다. 회전 보정은 양손을 잇는 축에 대해 파지 부근의 실제 정점 변형으로 계산한다. 반대편이나 접힌 모양은 고정하지 않는다.

| 실험 | 초기 조건 |
|---|---|
| `reference` | 가까운 변 X 53 cm, 중심 Y 2 cm, 좌우 × 앞뒤 80 × 40 cm |
| `position` | 가까운 변 X 51~61 cm, 중심 Y −10~10 cm, 80 × 40 cm |
| `random` | 같은 위치에 좌우 72~88 cm와 앞뒤 36~44 cm를 독립적으로 추출 |
| `generalize` | 같은 크기 및 중심 Y, 각도 ±15° 범위, 회전 후 상판에 맞는 X를 균등 추출 |

`generalize`에서는 120 × 60 cm 상판의 각 끝에 최소 5 mm를 남긴다. 회전한 직사각형의 앞뒤 투영 길이가 59 cm를 넘으면 각도만 다시 추출한다. 따라서 최대 크기에서 ±15° 양 끝이 모두 가능한 것은 아니다. `near`는 가까운 변의 중점 X, `center_y`는 수건의 중심 Y다. ClothDojo의 `garment_rotation_xyzw`를 사용하고, 면밀도 468.75 g/m²로 질량을 조절한다.

초기 격자의 두 축으로 가까운 변과 먼 변을 구분한다. 수건 축을 따라 안쪽으로 이동한 두 지점을 잡고, 당길 때 양손 간격을 유지하며 변을 책상과 나란히 맞춘다. 수건 크기에 따라 당기는 거리, 호의 높이, 양손 간격과 놓는 위치를 조절한다. 204 및 247프레임에 먼 변의 두 끝을 다시 읽는다. 247프레임에는 양쪽 변의 정점 전체에서 평균 X 간격을 구한다. 간격이 51 mm를 넘으면 내리는 동안 양손을 최대 20 mm 더 전진시키고 놓을 때 보정량을 절반으로 줄인다. 채점은 처음 정한 정점끼리 대응시키며, 회전 실험에서 접힌 크기는 마지막 먼 변을 기준으로 잰다. 월드 좌표의 범위도 함께 저장한다.

물리 시뮬레이션 없이 배치, 대응점, 재질 파일, 기본 IK 경로를 검사할 수 있다. 이때는 두 관측 시점에 계획상 먼 변 위치를 넣는다. 이 결과는 접기 성공률을 나타내지 않는다.

```bash
python examples/cloid_towel/check_geometry.py --seed 44 --trials 200 \
    --assets "$HOME/clothdojo.github.io/data/visual-assets" \
    --output outputs/cloid_towel_expert/geometry_v4/generalize_44.csv
```

아래 명령은 GPU 실행 폴더 안의 `generalize` 경로를 `BATCH`로 지정한 뒤 모든 영상을 만들고 성공 사례만 `successful.json`에 기록한다.

```bash
for dir in "${BATCH:?Specify the generalize batch directory}"/trial_*; do
    MUJOCO_GL=egl python examples/cloid_towel/render.py "$dir" --robot-view --stride 1 --clean
done
python examples/cloid_towel/verify_expert.py "$BATCH" --manifest
```

### Episode 6 시점과 ClothDojo 재질

`--robot-view`는 Expert와 Episode 6에서 동일한 가상 카메라를 쓴다. 거리 0.82 m, 방위각 0°, 고도 −34°, 수직 시야각 51°, 주시점 (0.75, 0, 0.84) m다. 가까운 변을 당길 때 손 일부가 프레임 밖으로 나갈 수 있다. 실물 카메라 보정값은 아니다.

현재 로컬 ClothDojo 버전은 `ba4cf0b`다. `dojo_appearance.py`에서 `sample_visual_layout`에 외관 seed와 trial 번호를 넘겨 책상, 바닥, 조명을 독립적으로 선택하고 수건은 `terry_cloth`의 Diffuse 채널로 고정한다. 이 경로에서는 기존 `summary.json`의 임의 색상을 덧씌우지 않는다. 외관을 바꿔도 수건의 마찰과 강성, 초기 배치, 궤적 및 성공 판정은 바뀌지 않는다.

다음 명령은 기존 trial 014를 다시 렌더링한다. `preview_maps`는 seed 42에 필요한 Poly Haven 저해상도 미리보기이며 출처는 폴더 안의 `sources.json`에 있다. 실제 2K 텍스처 파일과 분리했다. MuJoCo는 기본색과 근사 방향광을 사용한다. 배경 벽은 고정이다.

```bash
cd ~/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
ROOT=outputs/cloid_towel_expert
TRIAL=$ROOT/random_42_assist/trial_014
"$PY" examples/cloid_towel/render.py "$TRIAL" --robot-view --clean --stride 1 \
    --appearance-seed 42 --preview-maps "$ROOT/terry_episode6/preview_maps" \
    --output-dir "$ROOT/terry_episode6/trial_014"
```

### Isaac Sim과 환경 에셋

Python 3.11, ClothDojo와 Isaac Sim 5.0.0을 설치한 conda 환경을 사용한다. RTX 렌더링에는 NVIDIA GPU와 Vulkan이 필요하다. 아래의 [공식 재질 다운로드](https://github.com/clothdojo/clothdojo.github.io/blob/main/docs/randomized-rendering.md)는 원본이 없는 경우에만 실행한다.

```bash
cd ~/clothdojo.github.io
nvidia-smi
conda activate clothdojo
uvx --from 'huggingface-hub==0.32.3' huggingface-cli download clothdojo/assets \
    --repo-type dataset --revision a0628f42dde13ebb0505fd9dc255d4bda50edb94 \
    --include 'data/visual-assets/polyhaven/*' --local-dir .
python -c 'from clothdojo.data.isaac_render import _require_isaac5_runtime; _require_isaac5_runtime()'
python -c 'from clothdojo.assets.materials import load_material_catalog, require_polyhaven_assets; print(require_polyhaven_assets("data/visual-assets/polyhaven", load_material_catalog()))'
```

방 배경까지 바꿀 때만 같은 디렉터리에서 `clothdojo data prepare-isaac-assets --include-room`을 실행한 뒤 아래 USD 내보내기에 `--include-room`을 추가한다. 이 옵션은 RoboDojo 방을 사용한다. NVIDIA 원본 장면을 쓰는 전체 프로필은 [별도 에셋 복구 절차](https://github.com/clothdojo/clothdojo.github.io/blob/main/docs/upstream-dependencies.md#nvidia-visual-assets-for-rgb)가 필요하다.

아래 명령은 같은 궤적을 OpenUSD로 내보낸다. Isaac Sim에서 파일을 열고 카메라를 `/World/Episode6`로 선택한 뒤 화면비 16:10, 30 fps, 프레임 0~360으로 재생한다. 양팔과 그리퍼의 링크 변환, 수건 정점이 시간에 따라 저장된 장면이다. 카메라에서 가려지는 몸통과 머리는 생략했다. ClothDojo의 양면 메시, 기본색·노멀·거칠기 맵과 면광원을 사용한다. USD는 로컬 절대경로로 재질을 참조한다. 다운로드 전에도 파일 생성은 가능하며 대기 중인 텍스처 수를 출력한다. 경로가 다르면 `--assets`를 지정해 다시 내보낸다.

```bash
cd ~/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
ROOT=outputs/cloid_towel_expert
TRIAL=$ROOT/random_42_assist/trial_014
"$PY" examples/cloid_towel/export_isaac_scene.py "$TRIAL" "$ROOT/terry_episode6/first_fold.usdc" \
    --seed 42 --assets "$HOME/clothdojo.github.io/data/visual-assets"
```

새로 GPU 물리 계산을 실행하려면 아래 명령을 사용한다. 첫 명령에서 Warp가 CUDA를 찾지 못하면 즉시 중단한다. 두 번째 명령은 MuJoCo EGL 렌더링으로, GPU 드라이버와 EGL 구성이 필요하다. Isaac RTX와는 별개의 경로다.

```bash
cd ~/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
GPU_OUT=outputs/cloid_towel_expert/gpu_42_$(date +%Y%m%d_%H%M%S)
"$PY" examples/cloid_towel/run_expert.py --device cuda --workers 1 --suite random \
    --seed 42 --trials 16 --output "$GPU_OUT" &&
MUJOCO_GL=egl "$PY" examples/cloid_towel/render.py "$GPU_OUT/trial_014" \
    --robot-view --clean --stride 1 --clothdojo-assets "$HOME/clothdojo.github.io/data/visual-assets"
```

### 첫 접기 평가

`keypoint_first_fold_v4`에서 RTX 5090, CUDA 그래프, 파지 보조를 사용했다. 2026-12-27 실행 결과는 다음과 같다. 각 장면의 저장 궤적을 다시 채점했다.

| GPU 실험 | 양손 들기 | 첫 접기 | 평균 꼭짓점 오차 | 긴 변 평균 오차 | 긴 변 최대 오차 |
|---|---:|---:|---:|---:|---:|
| 경로 조정, seed 43 | 3/3 | 3/3 | 7.74 mm | 24.31 mm | 51.58 mm |
| 새 조건, seed 45 | 12/12 | 12/12 | 8.01 mm | 23.30 mm | 47.69 mm |

새 조건에서 초기 각도는 −4.67°~+13.97°, 좌우 길이는 74.21~86.34 cm, 앞뒤 폭은 37.05~43.60 cm였다. 30 mm 상한은 각 장면에서 긴 변 전체의 평균에 적용한다. 큰 음의 회전은 이 12개에 포함되지 않았다. seed 44의 200개는 배치와 IK만 확인했다.

아래에는 변경 전의 CPU 기준 실험을 따로 기록한다.

양손이 들었다는 기준은 204프레임에 두 꼭짓점 모두 초기 높이보다 10 cm 이상 높아지는 것이다. 보조 모드에서는 154~271프레임 동안 각각의 손이 해당 꼭짓점을 계속 잡아야 한다. 접기 통과에는 다음 항목이 모두 필요하다. 연구용으로 지정한 기준이며 실측 허용오차가 아니다.

- 360프레임에 두 손을 놓고 수건이 상판에 남아야 한다. 최대 높이 45 mm, 마지막 0.5초의 정점 이동 거리 95백분위수 3 mm 이내다.
- 양쪽 대응 꼭짓점의 수평 거리 각각 20 mm 이내, 긴 변 전체의 대응점 평균 거리 30 mm 이내, 최종 앞뒤·좌우 범위의 목표 대비 오차 각각 20 mm 이내다.
- 원래 접는 선에서 25 mm 이상 떨어진 윗면 정점 중 90% 이상이 대응하는 아랫면 정점보다 높고 수평 거리 20 mm 안에 있어야 한다.
- 패드와 상판의 최대 겹침 1 mm 이내, IK로 계산한 패드 목표 위치의 최대 잔차 5 mm 이내다.

| CPU 실험, seed 42 | 양손 들기 | 첫 접기 | 평균 꼭짓점 오차 | 긴 변 평균 오차 | 긴 변 최대 오차 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 위치만 변경, 보조 사용 | 16/16 | 16/16 | 3.30 mm | 25.68 mm | 46.70 mm |
| 같은 위치에서 크기·외관 변경, 보조 사용 | 16/16 | 12/16 | 7.04 mm | 26.70 mm | 65.11 mm |
| 위치 변경 중 첫 3개, 보조 끔 | 0/3 | 0/3 | 400 mm | 400 mm | 400 mm |

오차는 실패를 포함한 전 장면 기준이다. 크기 변경 시 004번은 꼭짓점과 층 정렬, 010·013·015번은 긴 변 평균 오차 기준을 넘었다. 긴 변 **모든 지점**이 30 mm 이내라는 더 엄격한 조건을 추가하면 보조 모드의 두 실험 모두 통과한 장면은 없다. 같은 16개 위치를 공유하므로 32개의 독립 위치 실험으로 해석할 수 없다.

## Episode 6 첫 접기 보정

아래 명령은 전체 888프레임을 시뮬레이션한다. 물리 층간 접촉 거리는 7.5 mm, 렌더링 두께는 6 mm다. 수건 질량 150 g, 면내 강성 배율 6, 상판 마찰 설정 0.26, 층간 마찰 0.35를 사용한다. 기존 재생과 출력 경로를 분리했다.

```bash
cd /home/scilab/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
DIR=outputs/cloid_towel_alignment/ep006_action_assist
"$PY" examples/cloid_towel/replay.py --align-first-fold --video --stride 1
"$PY" examples/cloid_towel/verify.py --alignment "$DIR"
"$PY" examples/cloid_towel/fold_metrics.py "$DIR" --frame 508
```

`alignment.py`는 두 패드의 목표 위치와 자세를 양팔 관절 명령으로 바꾼다. 처음 양손이 로봇 쪽 두 꼭짓점에 접근하고, 수건을 로봇 쪽으로 당겨 들어 올린 후, 양손 간격을 벌리며 반대편으로 넘겨 내려놓는다. 그리퍼 개폐 명령과 455프레임 이후의 전체 명령은 원본과 같다. `trace.npz`에 원본 명령을 `source_actions`, 보정 명령을 `actions`로 저장한다. 손목 오차는 보정 전 실측 손목을 기준으로 하므로 궤적 변경량을 포함한다.

첫 양손 파지에서는 `cloth.py`의 `HemPivot`이 잡힌 부분의 현재 변형에서 긴 변을 축으로 한 회전각을 추정해 보조 파지의 정점 오프셋에 반영한다. 첫 파지가 끝나는 402프레임 이후에는 기존 보조 파지를 사용한다. 반대편 꼭짓점에 힘을 가하거나 두 변을 묶는 제약은 없다. 이 동작은 Episode 6의 배치에서 조정한 시뮬레이션 전용 궤적이다. 실제 접촉력이나 다른 배치에서의 성공은 검증하지 않았다.

508프레임에서 원래 대응하는 꼭짓점과 긴 변의 정점을 비교했다. 아래 두 실행의 물성은 동일하다. 주름 지표는 접는 선에서 25 mm 이상 떨어진 각 면에서 인접한 정점 사이의 높이 차를 계산한 RMS다. 값은 표면의 기울기에도 영향을 받는다.

| 측정값 | 기존 명령 | 첫 접기 보정 |
| --- | ---: | ---: |
| 꼭짓점 수평 거리 좌 / 우 (mm) | 130.74 / 127.18 | 2.27 / 1.27 |
| 꼭짓점 높이 차 좌 / 우 (mm) | 47.33 / 21.80 | 7.74 / 7.49 |
| 수건 앞뒤 × 좌우 범위 (mm) | 246.82 × 804.95 | 201.12 × 800.64 |
| 인접 정점 높이 차 RMS (mm) | 3.60 | 1.41 |
| 긴 변 대응점 수평 거리 평균 (mm) | 155.70 | 27.15 |

양손을 모두 놓은 402프레임의 좌우 수평 거리는 6.34 / 10.82 mm다. 수건이 내려앉으면서 오차가 더 작아진다. 508프레임에도 긴 변 중앙에서 48.96 mm의 어긋남이 남는다. 정점 간격은 12.5 mm이며 꼭짓점 수치는 시뮬레이션 정점의 상대 위치다.

## 책상과 수건

| 항목 | 기본값 | 기준 |
| --- | --- | --- |
| 책상 | 좌우 1.20 m × 앞뒤 0.60 m × 높이 0.75 m | 실측, 높이는 바닥부터 상판 윗면까지 |
| 수건 | 좌우 0.80 m × 앞뒤 0.40 m | 첫 접기 목표는 로봇 쪽 두 꼭짓점을 반대쪽에 맞춰 0.80 m × 0.20 m로 접기 |
| 수건 질량과 번수 | 150 g, 30수 | 면밀도는 468.75 g/m²이며 번수는 원사 정보로 기록 |
| 책상 중심 | X 0.79 m, Y 0 m | 이전 중심 위치 유지, 로봇과의 실제 간격 미확인 |
| 수건 초기 위치 | 가까운 변 X 0.53 m, 중심 Y 0.02 m | 첫 파지 궤적에 맞춘 추정값 |
| 로봇 원점 높이 | 0.030 m | G2L URDF의 네 바퀴 시각 메시 최하단을 바닥으로 가정 |

`desk.py`에서 로봇의 앞쪽을 +X, 왼쪽을 +Y로 본다. 상판은 로봇 원점 기준 Z 0.720 m이며 바닥 Z는 −0.030 m다. 상판의 범위는 X 0.49~1.09 m, Y −0.60~0.60 m다. 베이스 앞면이 X 약 0.342 m까지 나와 있어 현재 가정한 앞면과 책상 사이의 간격은 약 14.8 cm다. 실제 간격이 확인되면 `--table-x`에 앞면 X + 실제 간격 + 0.30 m를 입력한다.

`--table-height`는 바닥 기준 높이, `--base-height`는 로봇 원점의 바닥 기준 높이다. 이전 `--top` 옵션은 로봇 원점 기준 상판 Z를 직접 지정한다. `--table-width`는 좌우 길이, `--table-depth`는 앞뒤 길이다. 책상 상판 두께 5 cm와 다리 모양은 가정했다. 크기 변경 전 결과는 `outputs/cloid_towel/`에 보존했다.

## 실행

현재 PC에서 이미 구성된 ClothDojo의 Python 3.11 환경을 사용한다. 별도 환경 활성화가 필요 없다. ClothDojo 커밋 `ba4cf0b`에서 검증했다.

```bash
cd /home/scilab/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
"$PY" examples/cloid_towel/replay.py --mode action --video
```

기본 출력은 `outputs/cloid_towel_desk/ep006_action_assist`에 저장된다. `replay.mp4`는 15 fps로 렌더링하고, `trace.npz`와 `summary.json`은 30 Hz로 기록된 421개 시점을 사용한다. `--stride 1`을 추가하면 영상도 30 fps로 만든다. 매개변수를 바꿔 결과를 비교할 때는 별도 `--output` 경로를 지정한다. 같은 경로에서 같은 모드를 다시 실행하면 해당 결과를 갱신한다.

다음 두 실행까지 마친 후 검증 스크립트로 비교 영상을 생성할 수 있다.

```bash
"$PY" examples/cloid_towel/replay.py --mode state --video
"$PY" examples/cloid_towel/replay.py --mode action --no-assist --video
"$PY" examples/cloid_towel/verify.py --video
```

비교 영상 `outputs/cloid_towel_desk/ep006_comparison.mp4`의 왼쪽은 파지 보조를 사용하고 오른쪽은 보조를 끈다. 두 영상의 관절 명령과 로봇 궤적은 같다. 파지 시점은 7.33초 부근이고 차이는 10.67초에서 가장 쉽게 볼 수 있다. 마지막 프레임은 두 손이 수건을 놓은 직후다. 최종 접기 품질은 평가하지 않는다.

시뮬레이션을 다시 돌리지 않고 특정 프레임만 렌더링할 수 있다. 아래 두 번째 명령은 수건을 12 cm 더 멀리 놓는 대조 실험이다.

```bash
"$PY" examples/cloid_towel/render.py outputs/cloid_towel_desk/ep006_action_assist --still 320
"$PY" examples/cloid_towel/replay.py --mode action --near 0.65 --last 236 --output outputs/cloid_towel_desk/offset
```

## 전체 명령 재생과 첫 접기 평가

다음은 층간 접촉 거리를 8 mm로 늘린 실험이다. 기본 조건은 4 mm다. 두 값 모두 실물 두께 측정값은 아니다.

```bash
cd /home/scilab/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
"$PY" examples/cloid_towel/replay.py --mode action --last 887 --mass 0.15 \
    --layer-gap 0.008 --bend-scale 1 --layer-friction 0.35 \
    --output outputs/cloid_towel_8mm --video --stride 1
"$PY" examples/cloid_towel/fold_metrics.py outputs/cloid_towel_8mm/ep006_action_assist
```

평가 스크립트에 여러 결과 폴더를 나열해 비교할 수 있다. 기본 평가 시점은 양손을 놓은 뒤 두 번째 오른손 파지 명령이 시작되는 508프레임이다. `--frame`으로 다른 시점을 선택할 수 있다. 처음에 정렬된 직사각형의 네 꼭짓점을 추적하며, `corner_xy_gap_mm_lr`은 로봇 왼쪽과 오른쪽에서 각각 겹쳐야 하는 꼭짓점 사이의 수평 거리다. 층 사이 높이 차는 제외한다. `extent_xy_mm`은 앞뒤와 좌우 방향의 전체 수건 범위다. `holds`는 30 Hz로 확인한 보조 파지 구간, 연결된 정점 수와 연결 시점 대비 해당 정점들의 평균 높이 최대 상승량을 담는다.

`corner_to_patch_flat_mm_lr`은 처음으로 양손이 동시에 잡은 부분을 펼친 수건에 표시했을 때 각 손에 연결된 정점 중 해당 꼭짓점에서 가장 가까운 정점까지의 거리다. `release_gap_mm_lr`은 두 손이 모두 놓은 첫 프레임의 대응 꼭짓점 간격이다.

### Episode 6 물성 비교

명령 재생에서 관절 궤적과 파지 보조 반경 10 mm를 고정했다. 아래 조건은 모두 888프레임을 실행했다. 첫 양손 연결은 220프레임, 왼손과 오른손 해제는 각각 401, 402프레임이었다. 층간 마찰계수는 0.35다. 표의 연결은 시뮬레이터에서 수건 정점이 손에 붙은 경우를 의미한다.

| 층간 접촉 거리 | 굽힘 배율 | 508프레임 꼭짓점 간격 좌 / 우 | 524프레임 오른손 | 761프레임 오른손 |
| --- | ---: | ---: | --- | --- |
| 4 mm | 1 | 20.7 / 26.5 cm | 실패 | 실패 |
| 8 mm | 1 | 12.8 / 18.0 cm | 연결 | 실패 |
| 4 mm | 10 | 17.0 / 17.6 cm | 연결 | 실패 |
| 8 mm | 10 | 16.2 / 18.3 cm | 실패 | 연결 |

8 mm, 1배 조건에서는 첫 파지 영역이 펼친 수건의 양쪽 꼭짓점에서 최소 25.0 / 39.5 mm 떨어져 있었다. 두 손을 모두 놓은 직후의 간격은 17.7 / 20.3 cm였다. 508프레임의 수건 범위는 27.0 × 80.6 cm였다. 524프레임에는 오른손에 정점 13개가 연결됐고 평균 높이가 최대 21.9 cm 올라간 뒤 688프레임에 해제됐다. 8 mm, 10배에서는 두 번째 파지를 놓친 상태에서 세 번째 연결이 일어났고 평균 높이 상승은 최대 1.7 cm였다. 이 결과만으로 실물 수건의 물성을 확정할 수 없다.

### 로봇 쪽 당김과 오른쪽 당김

같은 888프레임의 명령과 8 mm 층간 접촉 거리를 유지한 실험이다. `--stretch-scale`은 신장·전단 강성 세 성분의 배율이다. `--table-friction`은 상판 재질의 마찰 입력값이다. Newton이 계산하는 수건과 상판 사이의 유효 마찰계수는 `sqrt(0.6 * table_friction)`이다. 패드 재질 마찰 입력은 0.8로 유지한다. 두 옵션의 기본값은 각각 1, 0.8이다.

```bash
cd /home/scilab/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
"$PY" examples/cloid_towel/replay.py --mode action --last 887 --layer-gap 0.008 \
    --stretch-scale 6 --table-friction 0.26 --output outputs/cloid_towel_pull_test
"$PY" examples/cloid_towel/pull_metrics.py outputs/cloid_towel_pull_test/ep006_action_assist
"$PY" examples/cloid_towel/track_top_head.py
```

첫 구간(220~265)에는 먼 변 가운데 25%에 속한 정점들의 평균 −X 이동량을 측정한다. 두 번째 구간(524~563)에는 처음에 로봇 왼쪽에 있던 짧은 변 전체의 평균 −Y 이동량을 측정한다. 두 구간 모두 첫 프레임부터 같은 정점이 손에 연결됐을 때만 연결부의 이동량과 상승량을 계산한다. 손이 돌아가는 300, 590프레임에는 각 변의 이동량이 얼마나 남았는지도 기록한다.

| 상판 입력 | 신장·전단 배율 | 먼 변 중앙 | 왼쪽 변 | 508프레임 꼭짓점 평균 간격 |
| ---: | ---: | ---: | ---: | ---: |
| 0.80 | 1 | 0.4 cm | 5.1 cm | 15.4 cm |
| 0.80 | 6 | 4.8 cm | 17.8 cm | 16.7 cm |
| 0.26 | 6 | 6.1 cm | 19.2 cm | 14.2 cm |

실물 헤드 영상은 640 × 400 원본에서 흰 수건과 상판 사이의 경계를 추적한다. 첫 구간은 중앙 세로선들에서 찾은 경계의 행 좌표 중앙값, 두 번째는 왼손 위쪽 가로선들에서 찾은 경계의 열 좌표 중앙값을 쓴다. 각각 10 px, 88 px 움직였다. 영상 경계는 시뮬레이션 정점과 정확히 대응하지 않으며 픽셀을 cm로 환산하지 않았다. 각 구간 이동량의 절반을 처음 넘거나 도달한 프레임은 실물 252 / 551, 기존 262 / 559, 상판 0.26 및 강성 6배에서 251 / 550이었다. 이 설정은 Episode 6의 비교용 후보이며, 실제 물성 측정값이나 다른 에피소드에서의 검증 결과는 없다.

### 두께를 조절하는 두 가지 방법

접힌 층끼리 접촉하는 거리를 바꾸려면 `replay.py`의 `--layer-gap`에 미터 단위 값을 넣는다. 아래 명령은 8 mm 실험과 동일한 신장·전단 강성, 마찰, 파지 반경과 명령 궤적을 쓰고 층간 거리만 7.5 mm로 줄인다. 상판 및 손가락과의 접촉 반경은 4 mm로 유지한다.

```bash
cd /home/scilab/lerobot_cloid
PY="$CONDA_PREFIX/bin/python"
"$PY" examples/cloid_towel/replay.py --mode action --last 887 --layer-gap 0.0075 \
    --stretch-scale 6 --table-friction 0.26 --output outputs/cloid_towel_7p5mm
"$PY" examples/cloid_towel/render.py outputs/cloid_towel_7p5mm/ep006_action_assist \
    --robot-view --stride 1
```

저장한 궤적과 파지를 그대로 두고 앞뒷면의 표시 간격만 바꾸려면 `render.py`의 `--visual-thickness-mm`에 밀리미터 단위 값을 넣는다. 다음 명령은 위의 7.5 mm 결과를 읽어 `replay_robot_display_6mm.mp4`를 만든다. 영상 상단에서 물리 접촉 거리(Contact)와 표시 두께(Display)를 구분할 수 있다. `--robot-view`는 로봇 머리와 몸통을 숨기고 팔과 수건을 로봇 쪽에서 보는 가상 시점이다.

```bash
"$PY" examples/cloid_towel/render.py outputs/cloid_towel_7p5mm/ep006_action_assist \
    --robot-view --visual-thickness-mm 6 --stride 2
```

Episode 6 전체에서 층간 거리를 4, 5, 6, 6.5, 7, 7.5, 8 mm로 바꿔 비교했다. 모든 조건에서 첫 양손과 두 번째 오른손 파지 보조가 연결됐다. 세 번째까지 연결된 조건은 7.5 mm와 8 mm였다. 7.5 mm에서 첫 접기 후 대응 꼭짓점 사이의 평균 거리는 12.9 cm, 앞뒤와 좌우 범위는 24.7 × 80.5 cm였다. 목표인 20 × 80 cm에는 도달하지 못했다. 7.5 mm는 이 에피소드에서 선택한 접촉 거리로 실물의 측정 두께는 확인되지 않았다.

## 모델과 측정 기준

- `robot.py`가 `/home/scilab/datasets/cloid_towel_folding`의 메타데이터에서 관절 및 그리퍼 열을 읽는다. 기본 로봇 모델은 `/home/scilab/KIAT_LG_CLOID/asset/robots/LG G2L/urdf/G2L_lg_crs/G2L_lg_crs_omnipicker.urdf`다. `--dataset`과 `--urdf`로 경로를 바꿀 수 있다. 동일한 관절 명명 규칙과 메시 구조를 가정한다.
- 베이스는 고정하고 허리와 머리는 첫 프레임 자세로 고정한다. 양팔 관절 14개와 좌우 그리퍼 구동 관절 2개를 사용한다. 각 손의 종속 관절 7개는 URDF의 mimic 비율로 계산한다. 원본 메타데이터의 로봇 이름은 G2X다. G2L 모델의 양팔 끝 좌표를 기록된 `state/end/position`과 대조했다. 그리퍼 중심은 손목 프레임에서 143.08 mm 떨어져 있다.
- `state`는 실제 관절 상태를 선형 보간해 순기구학을 계산한다. `action`은 프레임 0에서 초기화하고, 매 프레임의 관절 목표를 다음 1/30초 동안 유지한다. MuJoCo가 URDF의 관성 및 토크 한계와 추정한 제어 이득, 그리퍼 속도 제한을 사용해 적분한다. 두 모드 모두 손목 위치 오차는 시뮬레이션 손목과 기록된 손목 사이의 유클리드 거리다.
- `cloth.py`가 ClothDojo의 `add_style3d_garment`, Newton의 `SolverStyle3D`, ClothDojo의 `ParticleGrasp`를 연결한다. 2,145개 정점과 4,096개 삼각형을 사용한다. 한 손당 두 개의 캡슐이 움직이는 손가락 패드와 수건의 접촉을 근사한다. 로봇이 수건에 영향을 주는 단방향 결합이다. 수건의 반력은 팔과 손가락에 전달되지 않으며, 명령 재생에서는 MuJoCo가 네 손가락 패드와 상판 간 강체 접촉을 계산한다. 상태 재생은 기록 자세를 유지하므로 상판과 겹쳐도 팔을 밀어내지 않는다. 팔과 몸체의 자체 충돌은 모델링하지 않았다.
- 파지 보조는 그리퍼가 닫힐 때 외측 패드 아래쪽의 기준점에서 10 mm 안에 있는 정점을 탐색한다. 손목 방향에 맞춰 그리퍼 중심 좌표계의 Y축으로 왼손 +28 mm, 오른손 −28 mm를 적용했다. 주변 정점을 최대 32개까지 손에 붙여 추종시키고 개방 시 해제한다. 이 설정으로 얻은 성공은 마찰과 양쪽 손가락의 접촉력만으로 파지가 가능하다는 증거가 되지 않는다.
- 수건은 `--mass 0.15` kg, 정점 간격은 `--spacing 0.0125` m다. `--radius 0.004` m는 강체 접촉 반경이다. `--layer-gap`은 수건끼리 접촉을 계산하는 거리로, 새 결과를 렌더링할 때 앞뒷면 간격에도 사용한다. 이 값이 없는 기존 결과는 이전 표시 두께 1.6 mm를 유지한다.
- `--bend-scale`은 ClothDojo 셔츠 예제의 방향별 굽힘 강성에 곱하는 배율이고 `--layer-friction`은 수건 층 사이의 마찰계수다. 기본값은 각각 1과 0.35다. 실제 수건 두께, 굽힘 강성, 마찰계수와 카메라 보정값은 미확인이다.
- `render.py`는 저장된 정점과 관절 각도, 로컬 STL 및 DAE 메시로 고정 관찰 카메라 영상을 렌더링한다. 과거 Episode 6 기록은 CPU 물리 계산과 OSMesa 렌더링으로 생성했다. 새 Expert의 물리 계산은 CUDA 전용이다.

## 검증 결과

실측 크기의 책상에서 Episode 6의 첫 421개 프레임을 검증했다. 상태 재생은 왼쪽 패드가 상판을 통과하는 구간이 있어 손목 좌표 확인용으로만 사용한다. 접촉과 파지 결과는 명령 재생에서 확인한다. 시간은 프레임 인덱스를 30으로 나눈 값이다.

| 항목 | 상태 재생 | 명령 재생 | 명령 재생, 보조 끔 |
| --- | ---: | ---: | ---: |
| 왼쪽 / 오른쪽 손목 최대 오차 (mm) | 0.31 / 0.34 | 7.03 / 5.12 | 7.03 / 5.12 |
| 보조 연결 프레임 (좌 / 우) | 220 / 220 | 220 / 220 | 없음 |
| 보조 해제 프레임 (좌 / 우) | 399 / 396 | 401 / 402 | 해당 없음 |
| 연결 패치 평균 높이의 최대 상승량 (좌 / 우, cm) | 17.4 / 19.8 | 17.0 / 19.5 | 해당 없음 |
| 프레임 320에서 가장 높은 수건 정점과 테이블의 거리 (cm) | 20.5 | 20.4 | 1.6 |
| 패드와 상판의 최대 겹침 (mm) | 8.02 | 0.28 | 0.28 |
| 수건 정점의 최소 상판 높이 차 (mm) | −0.57 | 0.33 | 0.33 |

`peak_lift_mm`은 파지된 패치의 평균 Z에서 테이블 높이와 입자 반경을 뺀 값의 최댓값이다. 영상 하단에는 테이블 윗면 기준으로 모든 정점 중 가장 높은 정점의 높이가 표시된다. `trace.npz`에는 좌우 손목, 관절 상태와 명령, 파지 기준점, 수건 정점, 삼각형, 연결 정점 번호를 저장한다. `pad_candidates`는 충돌 탐색에서 얻은 후보 수로 실제 접촉력이나 파지 성공 횟수로 해석할 수 없다.

검증 스크립트는 기본 조건에서 손목 오차, 양손의 서로 다른 패치 유지 및 해제, 실제 패치 상승, 보조를 껐을 때 두 실행의 로봇 궤적 일치를 검사한다. 상태 재생의 상판 겹침은 경고로 표시하고, 동적 명령 재생에서 패드와 상판의 겹침이 1 mm 이상인 경우 검증을 중단한다. 겹침은 30 Hz로 기록한 각 프레임에서 측정한다.
