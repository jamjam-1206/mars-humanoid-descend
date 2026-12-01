# 고재민 — 경사 하강 + 중간 체류 + 목표 정지

위기상황 학습법 패키지 제출 자료. 절 번호는 `terrain/docs/PACKAGE_REQUEST_CHECKLIST.md`와 같다. 2026-10-30 기준. H1 전용 항목은 `[H1]`.
상세 이력은 작업 메모(개인)에 있고, 이 문서에 통합에 필요한 만큼만 옮겼다.

**먼저 읽을 것 (통합할 때 영향이 큰 4가지)**
1. 학습 스택은 **MPM `26 + 27` 하나**다. Isaac Lab PhysX 스택은 쓰지 않았다. 환경 코드는 26의 `--task walk` + `--walk-command-mode waypoint`에 로컬 플래그 25개를 더한 것이고, 별도 env 클래스는 없다.
2. 물리는 팀 `$JUDGE`와 **동일**(사이트·명령 항목만 다름). 토양 S1 전용 학습이라 **S2에서는 7/40(전도 31)**. S1~S2 혼합 학습은 S1을 무너뜨렸다(§8).
3. 최종 정책은 **이어 학습 + 앵커** 구조다: 팀 보행기 `walk_sandft2_b1.pt`를 앵커(0.1)로, 5b에서 150 iter. 새 로봇에서는 "그 로봇의 보행기 먼저"가 선행 단계다. 체크포인트는 H1 전용(회귀 기준·시연용)이며 이식 대상이 아니다.
4. 평가 룰 `--waypoint-end-on-hold 10`은 **학습에 켜면 안 된다**(성공 즉시 종료 = 생존 보상 박탈). 또 홀드 판정은 반경 조건이 없어 반경 밖 0.5~0.7 m에 정착해도 `held`가 된다(§7).

## 0. 기본 정보

- 이름: 고재민. 전담: 경사면 하강 + 웨이포인트 추종 + 중간 체류 + 목표 정지.
- 학습 스택: `terrain/scripts/26_escape_env_vec.py` + `27_train_escape_vec.py`(Newton-MPM 모래). Isaac Lab 미사용.
- 코드 기준: 브랜치 `vimf1/slope-descent`, 제출 커밋 `361e8e1`(팀 main `bf6176b` 병합 포함). 최종 모델 학습 당시 커밋은 `7825365`; 그 뒤 커밋 2개(`815d2ca`, `361e8e1`)는 기본값 off인 `--soil-mix-dr/--soil-mix-prob` 추가라 재현에 영향 없음. 저장소 밖 런처(`C:\IsaacLab\dev\*.ps1`)는 `code/launchers/`에 복사했다. 미커밋 변경 없음.
- Isaac Lab `release/3.0.0-beta2`(`C:\IsaacLab` 51b4fb5, `isaaclab.bat -p`의 Isaac Sim 파이썬), Python 3.12.13, torch 2.10.0+cu128, warp 1.17.0, newton 1.6.0, rsl-rl-lib 5.0.1.

| 역할 | 체크포인트 (`checkpoints/`) | 원본 위치 | sha256 앞 16자 | 로드 |
|---|---|---|---|---|
| 최종 (5e) | `slope5e_final.pt` | `terrain/output/slope_course/1016_1016/model_149.pt` | `4939103bde35f5fa` | `55_eval_course.py --checkpoint`, `59_live_demo.py --checkpoint`, `28_record_successes.py:load_policy` |
| 출발 (5b) | `slope5b_start.pt` | `terrain/output/slope_course/1013_2044/model_149.pt` | `a38d0bcdb4f21988` | 27 `--init-checkpoint` |
| 앵커 | (zip 미포함) | `terrain/team_setup/checkpoints/walk_sandft2_b1.pt` | `08f03a9baa252b71` | 26 `--anchor-checkpoint` |

관측 256, 행동 19, 액터 [512, 256, 128] — 팀 규격과 같아 다른 정책과 바꿔 넣을 수 있다. `[H1]` 체크포인트는 H1 전용. 패키지로 코드를 옮긴 뒤 H1으로 재평가해 S1 34/40 근처가 나오는지 보는 **회귀 기준**으로 쓴다.

## 1. 위기상황 목표 정의

25° 경사(gusev_highland) 위에서 내리막을 향해 선 상태로 시작 → 7점 13.5 m 웨이포인트 코스를 따라 하강(일자/S/V/W 4종 모양, 에피소드마다 랜덤) → 중간 1점에서 3~10 s 정지 → 바닥 목표점에 도착해 정지 홀드.

- **성공 5조건** (`55_eval_course.py`, 에피소드 단위, 모두 만족해야 성공):
  ① 완주: 목표 도착(반경 0.5 m 안 또는 마지막 구간 방향으로 통과) ② 전도/이탈 없음: 종료 사유가 `held`(홀드 10 s 완료) — `--waypoint-end-on-hold` 없으면 `timeout` ③ 양발: 좌/우 발 접지 비율 차 ≤ 0.30 ④ 속도: 이동 중 |v − 명령| 평균 ≤ 0.10 m/s ⑤ 중간 체류: 체류 중 앵커 기준 드리프트 최대 ≤ 0.30 m.
- 평가 홀드 룰(`--waypoint-end-on-hold 10 --waypoint-end-on-hold-drift 0.3`): 목표 체류 중 자기 앵커에서 0.3 m 안에 10 s 머물면 `held`로 종료. 밀려나면 재앵커·타이머 리셋.
- `[H1]` 전도: `--walk-onfeet feet` = 가장 낮은 비발 링크가 가장 낮은 발보다 0.2 m 위에 있지 않은 상태(`walk_knee_over_foot_m`)가 **2 s 연속**(`--down-seconds 2.0`) 또는 수치 발산. 코드 26 `_tilt_run`.
- 종료: 전도, 패치 이탈(`|xy − 중심| > pitch/2 − 0.5 = 15.5 m`, `env-pitch 32`), 150 s 타임아웃, (평가만) `held`.
- 초기 상태: 스냅샷의 선 자세 1종(사이트에 놓인 로봇 + 모래). yaw = 내리막 38.1° ± 15°(`--walk-yaw-jitter-deg 15`). 넘어진 자세·속도 잡음 없음.
- 코스 랜덤화(에피소드마다): 모양 일자 25 % / S 25 % / V 25 % / W 25 %(`--waypoint-straight-prob 0.25 --waypoint-curve-prob 0.25 --waypoint-zigzag-m 1.5`), 전체 회전 ±30°, 점 지터 ±0.5 m 좌우 / ±0.3 m 앞뒤, 체류점 = 3·4·5번째 점 중 1개(`--waypoint-dwell-pick 2,3,4`), 체류 3~10 s, 목표(7번째) 60 s 홀드.
- 명령: `waypoint` 모드(lookahead pure-pursuit 0.6 m, yaw 클립 0.45, 반경 0.5, 제동 반경 1.0). 순항 속도 에피소드마다 U[0.2, 0.3] m/s(`--waypoint-speed-range`). 체류점·목표 접근 시 명령을 램프다운하되 하한 0.2 m/s(`--waypoint-creep 0.2 --waypoint-creep-goal`), 체류 중·목표 래치 후 명령 0.

## 2. 환경 구성

- 지형: `terrain/mars_terrain/mars_real_terrain_env/usd/crop30m/gusev_spirit_rough_columbia_hills_highland_1024px_stride2_crop30m_r930c800_env.usd`, `--site-xy -1.7 -6.7`, 코스 축 경사 20.7~28.5°(평균 24.7°), `--terrain-slope-scale 1.0`(실제 지형).
- 스냅샷: `terrain/output/escape_env/gusev_highland_slope25_start_fine.pkl`(46 MB, sha256 앞 16자 `9308c34da19d6ace`, zip 미포함, 공유 드라이브). 팀 release 베드 `terrain/release/walk/flat_snap_irregular_s11.pkl`(12.5 mm, 두께 0.25 ± 0.12 m, seed 11, 250,946개)을 60번으로 사이트에 재배치한 것. 재생성:
  ```
  python terrain/scripts/60_relocate_snapshot.py terrain/release/walk/flat_snap_irregular_s11.pkl <팀 평지 USD> 10.5 8.0 <위 gusev USD> -1.7 -6.7 terrain/output/escape_env/gusev_highland_slope25_start_fine.pkl
  ```
  (3단계까지 쓴 25 mm 베드 `gusev_highland_slope25_start.pkl`은 폐기.)
- 토양: 학습·기본 평가 = **S1**(보정 모래, 플래그 없음). S2 = `--soil-yield-scale 2 --soil-young-scale 2 --soil-cohesion-pa 1000`. 5e는 토양 DR 없음(5b까지는 `--soil-yield-dr 0.5 2`).
- 물리: `common.ps1 $JUDGE` 동일(`--mpm-substeps 1 --mpm-collider-velocity forward --particle-damping 1.0 --particle-speed-cap 1e5 --effort-limits urdf --velocity-limits urdf --motor-saturation-ratio 1.5 --soil-contact-links all --scan-source surface --window-center root`). 다른 것: 사이트·yaw·코스·`--env-pitch 32`. 런처 `code/launchers/site_preset.ps1`의 `$teamPhys`·`$teamSoil`·`$siteArgs`가 원문.
- 32 env, 에피소드 150 s, 제어 50 Hz. 1 iter = 32 × 64 스텝.
- Isaac Lab env cfg / 모래 반력 모델: 해당 없음.

## 3. 로봇 종속 부분

- `[H1]` 로봇·관절 순서·기본 자세·kp/kd·정격 토크·접촉 링크(`all`)·발/몸통 링크·미러 매핑: **팀 26 기본값 그대로**, 이석화 제출본 §3 및 `terrain/scripts/h1_symmetry.py`와 동일. 본 제출본은 이 부분을 바꾸지 않았다.
- `[H1]` 행동: 목표각 = 기본 자세 + 0.5 × 행동(26 기본). 관측 256 = 팀 §7.1 레이아웃 동일, 변경 없음. critic도 256(비대칭 관측 없음).
- `[H1]` 대칭: `--symmetry both`(거울 증강 + 거울 손실 0.1)는 27이 `h1_symmetry.py`의 19관절 permutation·부호·스캔 좌우 반전을 쓴다. 다른 로봇은 이 표를 다시 만들어야 한다.
- `[H1]` 앵커: `walk_sandft2_b1.pt`(H1 보행기). 앵커 비용은 "현재 관측에 대한 앵커 정책의 행동과의 거리"라 **같은 관측·행동 규격의 같은 로봇 보행기**가 필요하다.
- 과제 쪽 로봇·크기 종속 상수(새 로봇에서 재검토):

| 상수 | 값 | 어디 |
|---|---|---|
| 웨이포인트 반경 / 제동 반경 / lookahead | 0.5 / 1.0 / 0.6 m | 26 `--waypoint-radius/-brake-radius/-lookahead` |
| 순항 속도 범위, 크립 하한 | 0.2~0.3, 0.2 m/s | `--waypoint-speed-range`, `--waypoint-creep` (H1이 이 모래에서 내는 상한 ~0.3 m/s) |
| 과속 여유 | 명령 + 0.05 m/s | `--walk-overspeed-penalty` |
| 체류 드리프트 한계 | 0.3 m | 55 `--dwell-drift-max`, 26 `--waypoint-end-on-hold-drift` |
| 전도 판정 | 무릎-발 0.2 m, 2 s | `--walk-knee-over-foot-m`, `--down-seconds` |
| 속도 추종 커널 폭 | 0.15 m/s | `--walk-track-width` |
| 양발 판정 | 접지 비율 차 ≤ 0.30, 두 발 가정 | 55 `--foot-share-max`, 26 `--walk-foot-balance-penalty` (4족·바퀴는 재정의) |
| 코스 치수 | 7점 간격 2.25 m, 지그재그 1.5 m, 지터 0.5/0.3 m | `--waypoints`, `--waypoint-zigzag-m`, `--waypoint-jitter-m` |
| 패치 가드 | pitch 32 → 15.5 m | `--env-pitch` |

- 다른 로봇으로 옮길 때 고칠 위치: 26(관절/링크/발 두 개 가정, 위 상수), 27 + `h1_symmetry.py`(미러표), 55(발 접지 L/R 집계), 59(카메라 추적 오프셋). 웨이포인트·체류·코스 랜덤화 로직 자체는 로봇과 무관하다.

## 4. 보상·커리큘럼

가중치는 `code/params/5e/env.yaml`의 값. 제어 1 스텝(0.02 s)마다 계산. 코드 26 walk 보상(`--walk-reward-mode multiplicative`). `on_feet` = 전도 판정 게이트, `g` = 명령 게이트(`_cmd_gate`, 체류·래치 중 0), `v` = 몸통 평면 속도, `c` = 명령.

| 항 / 로그 키 | 수식 | 가중 |
|---|---|---|
| `r_alive` | on_feet | +0.5 |
| `r_core` | track_lin · track_ang · no_slide · upright · on_feet, track_lin = exp(−‖v_xy − c_xy‖² / 0.15²), track_ang = exp(−(ω_z − c_yaw)² / 0.01), no_slide = exp(−v_y² / 0.15²), upright = clamp(up_z, 0, 1) | +2.0 (`--walk-track-weight`) |
| `r_lateral` | −|v_y − c_y| · on_feet | −0.5 |
| `r_anchor` | −mean((a − a_anchor(obs))²) · g | −0.1 (`--anchor-weight`) |
| `r_composure` | −(기울기 + 각속도 항) | −0.3 (`--composure-weight`) |
| `r_balance` | −|접지비 L − R| (EMA ~1 s) | −0.5 (`--walk-foot-balance-penalty`) |
| `r_dwell` | −(체류 앵커로부터 토르소 거리) [m], 체류 타이머 중 | −5.0 (`--waypoint-dwell-drift-penalty`) |
| `r_goal_miss` | −(목표 반경 밖 거리) [m], 마지막 구간, **속도 무관** | −2.0 (`--waypoint-goal-miss-penalty`) |
| `r_xtrack` | −(현재 구간 직선과의 수직 거리) [m] | −0.5 (`--waypoint-cross-track-penalty`) |
| `r_overspeed` | −max(0, v_fwd − c_x − 0.05) | −2.0 (`--walk-overspeed-penalty`) |
| 행동 정규화 | −0.05 · mean(a²) − 0.05 · mean((a − a_prev)²) | 고정 |
| 전도 | −10, 전도 스텝 1회 | `--walk-fall-penalty 10` |
| 발산 | −DIVERGENCE_PENALTY, 1회 | 고정 |
| 꺼 둔 항 | `--walk-air-penalty 0`, `--walk-stand-still-weight 0`(5c에서 시험 후 폐기) | |

체류 앵커는 체류 진입 후 몸통 속도 < 0.1 m/s 또는 1 s 경과 시 래치(제동 거리는 비과금). 목표 래치(도착 또는 통과)는 명령 0 고정.

**커리큘럼 (전부 이어 학습, 각 단계 go/no-go는 평가로)**

| 단계 | 환경 변경 | 출발 → 결과 체크포인트 | 비고 |
|---|---|---|---|
| S1 | jezero 16°, 직진 코스 9 m, 코스 랜덤(회전 ±30°, V/W, 지터) | 연습 보행기 `mars_h1_walk_ft/1001_1741/model_249` → `1001_2339/model_174` → `1002_1605/model_199` | 속도 범위 0.2~0.3으로 축소(0.4는 이 모래에서 불가) |
| S2 | 중간 체류 3~5 s + 목표 60 s 홀드, 홀드 벌점 2 | → `1002_2301/model_299` | 중간 체류 10/10 |
| S3 / S3b | 토양 DR 0.5~2, 80 s / 크립 0.2 | → `1003_0935/model_299` → `1003_2031/model_149` | 크립 0.1이면 체류점 앞에서 기어가 시간 초과 |
| S4 | gusev 25°, 7점 13.5 m, 경사 ×0.77 → ×1.0, 전도 10·과속 2.0 신설 | → `1006_2354/model_149`(×0.77) → `1007_1003`(×0.88) → `1008_0458`(×1.0) → `1009_1533/model_149` | 구 물리(25 mm 베드·limbs). `1009_1533` = 구 물리 36/40 |
| 5 | **팀 물리 + 12.5 mm 베드**, 체류 3~10 s·150 s, 이탈 벌점 2.0(정지 중만) | `1009_1533` → `1013_0232/model_299` | 12/40: 목표 통과 후 걸어 나감(이탈 벌점이 정지 중에만 걸림) |
| 5b | 이탈 벌점 속도 무관, 체류 벌점 5 | → `1013_2044/model_149` (**출발 모델**) | DR 24/40, S1 32/40, S2 10/40 |
| **5e** | **S1 고정(DR 끔), `--symmetry both`, 앵커 = 팀 보행기 `walk_sandft2_b1`** | → `1016_1016/model_149` (**최종**) | S1 34/40 · 재현 33/40, S2 7/40 |

워밍업: 보상이 바뀐 단계는 크리틱 워밍업 25 iter. 5b→5e는 full restore(actor-only 아님).

**실패했던 설계** (전부 "현재 최고"에서 이어 학습, 평가 40 ep)
- 체류 벌점 상향 3→5(3b) 33/40, 3→4(3c) 32/40, 5→8(5f) 12/40: 느려져서 목표 홀드를 못 잡고 2~3.5 m 흘러감. 세 번 모두 역효과.
- 같은 설정 연장(3d 26/40, 5d 15/40, 5g 20/40): 세 번 모두 퇴행. 학습 지표(r_dwell, 전도율)는 좋아 보였음.
- 정지 자세 항 `--walk-stand-still-weight 1.0`(5c) 12/40: 제자리 걸음을 억제해 홀드 능력이 떨어짐. 모래 위 버티기는 미세 걸음이 필요(이석화 "발이 모래로 받쳐지면 발을 뗀다"와 같은 현상).
- 목표 이탈 벌점을 "정지 중"에만(5단계) 12/40: 반경 밖에서 서지 않고 계속 걸어 나감 → 속도 무관으로 수정(5b).
- 체류 3~5 → 5~10 s 재학습(3e) 25/40, + goal-miss 1.0(3f) 24/40.
- S1~S2 전범위 혼합 `--soil-mix-dr 2 2 1000`(5h, 300 iter) S1 6/40·S2 10/40, 25 % S2 커리큘럼(5i) S1 24/40·S2 13/40: S2는 조금 오르고 S1이 크게 무너짐.

## 5. 학습 알고리즘·하이퍼파라미터

- PPO, rsl-rl-lib 5.0.1(27이 감쌈). 액터·크리틱 [512, 256, 128], ELU, 관측 정규화 없음, init_std 0.3, `--max-action-std 0.3`(하한 없음).
- 원본: `code/params/5e/{agent.yaml, env.yaml, train_cli.yaml}`, 5b도 동봉(차이 = `symmetry off`, DR 0.5~2, 앵커 = 연습 보행기).

| | 5e (최종) |
|---|---|
| 학습률 / schedule / desired_kl | 1e-4 / adaptive / 0.01 |
| entropy / clip / epoch / minibatch | 0.005 / 0.2 / 5 / 4 |
| gamma / lam / grad norm / value clip | 0.99 / 0.95 / 1.0 / 사용 |
| 스텝/env × env | 64 × 32 = 2048/iter |
| iter | 150 + 크리틱 워밍업 25 |
| 시간 | 약 60 s/iter, 150 iter ≈ 3.2 h, VRAM 13.2 GB (RTX 5060 Ti 16 GB) |
| seed | 없음(비결정) |
| 대칭 | `--symmetry both`: 거울 데이터 증강 + 거울 손실 0.1 |
| 복원 | full restore(`--load-actor-only` 미사용) |

## 6. 코드·실행

런처는 `C:\CAPSTONE`·`C:\IsaacLab` 절대 경로를 쓰는 **기록용 원본**이다(경로 이식은 패키지 통합 때). 실행 위치 `C:\CAPSTONE`, 파이썬 `C:\IsaacLab\_isaac_sim\kit\python\python.exe`.

```powershell
# 학습 (5e 재현: 5b에서 150 iter, 분리 실행, 로그 terrain\output\slope_course\detached_<stamp>.log)
C:\IsaacLab\dev\resume_s1_detached.ps1 -Iterations 150 -NumEnvs 32 -Warmup 25 -Site gusev -Soil S1 -YawJitter 15 -StraightProb 0.25 -CurveProb 0.25 -DwellPenalty 5 -Init C:\CAPSTONE\terrain\output\slope_course\1013_2044\model_149.pt -Anchor terrain\team_setup\checkpoints\walk_sandft2_b1.pt -Extra "--walk-fall-penalty 10 --walk-overspeed-penalty 2.0 --waypoint-goal-miss-penalty 2.0 --symmetry both"

# 위 런처가 실제로 띄우는 27 명령 (site_preset.ps1의 $teamPhys, $siteArgs 포함)
python terrain\scripts\27_train_escape_vec.py --num-envs 32 --iterations 150 --critic-warmup-iterations 25 --learning-rate 1e-4 --task walk --walk-command-mode waypoint --waypoint-zigzag-m 1.5 --waypoint-jitter-m 0.5 0.3 --waypoint-rotate-deg 30 --waypoint-speed-range 0.2 0.3 --waypoint-cross-track-penalty 0.5 --waypoint-creep 0.2 --waypoint-creep-goal --walk-reward-mode multiplicative --walk-onfeet feet --walk-track-width 0.15 --walk-air-penalty 0 --walk-foot-balance-penalty 0.5 --composure-weight 0.3 --episode-seconds 150 --init-checkpoint <5b> --anchor-checkpoint terrain\team_setup\checkpoints\walk_sandft2_b1.pt --anchor-weight 0.1 --log-dir terrain\output\slope_course <$teamPhys> --waypoint-dwell "2:3-10;3:3-10;4:3-10;6:60" --waypoint-dwell-drift-penalty 5 --walk-fall-penalty 10 --walk-overspeed-penalty 2.0 --waypoint-goal-miss-penalty 2.0 --symmetry both --walk-yaw-jitter-deg 15 --waypoint-straight-prob 0.25 --waypoint-curve-prob 0.25 --snapshot-path terrain\output\escape_env\gusev_highland_slope25_start_fine.pkl --terrain-usd <gusev USD> --site-xy -1.7 -6.7 --walk-yaw-deg 38.1 --waypoints=0,0;1.770,1.389;3.540,2.778;5.310,4.167;7.080,5.556;8.850,6.946;10.620,8.335 --env-pitch 32 --waypoint-dwell-pick 2,3,4

# 평가 (모양별 10 ep × 4 = 40 ep, S1, 홀드 10 s 룰 → terrain\output\slope_course\eval_<name>.log)
C:\IsaacLab\dev\eval_course.ps1 <ckpt> <name> -Site gusev -Soil S1 -PerShape -Episodes 10 -YawJitter 15 -Extra "--waypoint-end-on-hold 10"
# S2 (순차, 진행 로그 teamsoil_<name>.log)
C:\IsaacLab\dev\eval_team_soils.ps1 <ckpt> <name> -Soils S2

# 녹화 (헤드리스, 모양별 1 ep × 4 → 2×2 타일 MP4, 지터 0)
C:\IsaacLab\dev\record_demo.ps1 <ckpt> <name> 4 -Site gusev -Soil S1

# 학습 뒤 평가(+녹화)를 자동으로 잇는 1회성 파이프라인 (학습 띄운 직후 분리 실행)
C:\IsaacLab\dev\pipeline.ps1 -Name <name> -Site gusev -Soil S1 -Episodes 10 -Extra "--waypoint-end-on-hold 10" [-Record]
```

- `pipeline.ps1`을 `Start-Process`로 띄울 때 `-Extra` 값은 `'"--waypoint-end-on-hold 10"'`처럼 따옴표를 한 겹 더 싸야 한다(안 그러면 55가 즉시 에러).
- 스크립트(`code/scripts/`, 저장소 `terrain/scripts/` 복사본): `26`(환경 + 로컬 플래그), `28`(녹화기, 타일 합성 수정), `55_eval_course.py`(5조건 평가), `56_play_course.py`(Newton GL 뷰어), `57/58`(데모 USD 가공·열기), `59_live_demo.py`(Kit 라이브/헤드리스 녹화, 2×2 타일), `60_relocate_snapshot.py`(스냅샷 재배치). `27`은 팀 원본 그대로.
- 런처(`code/launchers/`): `site_preset.ps1`(사이트·물리·토양 한 곳), `resume_s1_detached.ps1`, `eval_course.ps1`, `eval_team_soils.ps1`, `record_demo.ps1`, `pipeline.ps1`, `chain_s5i.ps1`(녹화→학습→평가 체인 예시). 전부 ASCII.
- 의존성 추가 없음. 녹화는 `imageio_ffmpeg` 번들 ffmpeg 사용. `PYTHONIOENCODING=utf-8`.
- **팀 26 버그 수정 포함**: walk 보상의 `cmd_x = self.command[0, 0]`(0번 env 스칼라) → `self.command[:, 0]`. 고정 명령에선 잠복, env별 속도·체류 명령에선 치명적. 이석화 제출본 §8 "`--walk-stop-frac` < 1 금지"가 이 버그의 증상이며 팀 main에는 아직 수정이 없다.

**26에 추가한 플래그 (기본값이면 기존과 동일)**

| 플래그 | 기본 | 효과 |
|---|---|---|
| `--waypoint-dwell "idx:sec;idx:min-max"` | 없음 | 해당 점 도착 시 명령 0으로 체류(초는 에피소드마다 추첨) |
| `--waypoint-dwell-pick "2,3,4"` | "" | 체류 후보 중 1개만 에피소드마다 균등 추첨 |
| `--waypoint-dwell-drift-penalty W` | 0 | 체류 중 앵커 이탈 거리 벌점 |
| `--waypoint-goal-miss-penalty W` | 0 | 마지막 구간에서 목표 반경 밖 거리 벌점(속도 무관) |
| `--waypoint-cross-track-penalty W` | 0 | 현재 구간 직선 이탈 거리 벌점 |
| `--waypoint-speed-range MIN MAX` | 없음 | 순항 속도 에피소드마다 추첨 |
| `--waypoint-jitter-m LAT ALONG` | 없음 | 첫 점 제외 모든 점에 코스 프레임 지터 |
| `--waypoint-rotate-deg D` | 0 | 코스 전체를 첫 점 기준 ±D° 회전 |
| `--waypoint-zigzag-m A` | 0 | V(가운데 꺾임) 또는 W(교대) 코스, 진폭 0.5~1×A |
| `--waypoint-straight-prob P` / `--waypoint-curve-prob P` | 0 / 0 | 일자 / S자 코스 확률(나머지 V·W 50:50) |
| `--waypoint-shape mix|straight|S|V|W|list` | mix | 모양 고정 또는 env별 배정(평가·녹화) |
| `--waypoint-creep V` / `--waypoint-creep-goal` | 0.1 / off | 체류점·목표 접근 램프다운의 하한 속도 |
| `--waypoint-end-on-hold SEC` / `--waypoint-end-on-hold-drift M` | 0 / 0.3 | 목표 홀드 SEC 유지 시 종료(`info["held"]`). **평가·녹화 전용** |
| `--walk-yaw-jitter-deg D` | 0 | 리셋마다 시작 yaw ±D° |
| `--walk-fall-penalty W` | 0 | 전도 스텝 1회 차감 |
| `--walk-overspeed-penalty W` | 0 | 명령 + 0.05 초과 전진 속도 벌점 |
| `--walk-air-penalty W` | 0 | 양발 공중 벌점(미사용) |
| `--walk-foot-balance-penalty W` | 0 | 좌우 접지 비율 차 벌점(외발 방지) |
| `--walk-stand-still-weight W` / `--walk-stand-still-qd-weight` | 0 / 0.02 | 체류·래치 중 정지 자세 항(5c, 폐기) |
| `--soil-yield-dr LO HI` | 없음 | env별 항복압 로그균등 배수(리셋마다) |
| `--soil-mix-dr Y E C` / `--soil-mix-prob P` | 없음 | env별 S1~S2 혼합 t∈[0,1](또는 t∈{0,1}) |
| `--terrain-slope-scale k` | 1.0 | DTM 높이를 사이트 기준으로 k배(경사 커리큘럼) |

## 7. 평가 방법·결과

모든 숫자는 MPM 입자 모래, `$JUDGE` 물리, 홀드 10 s 룰, 모양별 10 ep × 4 = 40 ep, 150 s, seed 고정 없음. 성공 판정 `55_eval_course.py` §1의 5조건.

| 정책 | 토양 | **5조건** | 일자/S/V/W | ①완주 ②전도·이탈 없음 ③양발 ④속도 ⑤체류 | 속도오차 | 체류 드리프트 | 종료 사유 |
|---|---|---|---|---|---|---|---|
| **5e 최종** | S1 | **34/40** | 7/10/8/9 | 40 · 40 · 40 · 40 · 34 | 0.049 | 0.18 m | held 40 |
| 5e 재현 | S1 | **33/40** | 7/9/9/8 | 40 · 38 · 40 · 40 · 35 | 0.050 | 0.17 m | held 38, timeout 2 |
| 5e | S2 | 7/40 | 3/1/0/3 | 33 · 8 · 40 · 31 · 20 | 0.091 | 0.40 m | **fallen 31**, held 8 |
| 5b 출발 | S1 | 32/40 | 10/8/7/7 | 40 · 34 · 39 · 40 · 37 | 0.054 | 0.18 m | held 34, timeout 6 |
| 5b 출발 | S2 | 10/40 | 4/2/3/1 | 33 · 14 · 39 · 28 · 32 | 0.104 | 0.19 m | fallen 22, held 14 |

- 5e S1 합산 **67/80 = 84 %**(Wilson 95 % 74~90 %), 전도 0/80. 목표 도착 평균 70 s, 반력 포화 0 %(51 기준 5 %).
- 실패 유형(5e S1, 6 + 7건): 전부 중간 체류 드리프트 경계 초과 0.31~0.41 m(11), 미홀드 timeout(2). 전도·이탈 0.
- S2 실패: 목표 홀드 중 0.3~2 m 미끄러진 뒤 전도(31). S1 전용 학습이라 5b(S2 10/40)보다 나빠짐.
- **홀드 룰 허점**: `held`에 목표 반경 조건이 없어 반경 밖 0.5~0.7 m에 정착해도 `held`. 엄격히 하려면 55/26 `held`에 `goal_dist ≤ radius` 추가.
- 평가 로그 `eval/logs/*.log`: `*>` 리다이렉트라 **UTF-16 LE**(한글 요약 라벨은 쓰기 시점에 깨져 있음, 숫자는 정상). 에피소드별 줄에 모양·cruise·soil·wp 도착 시각·goal·speed_err·mid_dwell·goal_hold10s·xtrack·feet L/R·sat·판정 플래그.
- 물리 타당성: 55가 반력 포화율을 집계(0~2 %, 기준 5 %). 51식 전체 카드(공중·침하)는 별도로 돌리지 않았다.
- 영상: 원본 `mars_s5e_S1_1018_1806_tile.mp4`(1280×720, 1:30, 모양별 1 ep 2×2 타일, 5e S1)는 용량 때문에 저장소에 넣지 않았고, 6배속 GIF `media/demo_s5e_S1.gif`로 대신한다.

## 8. 교훈·함정

**폐기한 시도** — §4 "실패했던 설계" 참조. 요약: 벌점 상향·연장·정지 자세 항·S1~S2 혼합 모두 S1 성능을 깎았다. 구 물리(25 mm·limbs) 결과(3단계 36/40 등)는 팀 물리 전환 후 11/40으로 떨어져 비교 불가.

**측정이 뒤집혔던 함정**
- 학습 지표(r_dwell, 대칭 손실, 전도율)가 좋아 보여도 평가는 퇴행(5d·5g). **40 ep 평가로만 판단**, 재현 1회 권장(5e는 34→33).
- `--waypoint-end-on-hold`를 학습에 켜면 성공 즉시 종료 = 생존 보상 박탈. 평가·녹화 전용.
- 목표 이탈 벌점이 정지 중에만 걸리면 정책이 반경 밖에서 서지 않고 계속 걸어 나간다(5단계 `off_patch` 11).
- 크립 하한 0.1 m/s는 체류점 앞에서 0.04~0.09 m/s로 기어가 시간 초과. 0.2로.
- 녹화 지터 ±0.5 m는 W 지그재그와 같은 크기라 영상에서 W가 안 보임 → 녹화만 지터 0.
- 평가 로그는 UTF-16(bash grep으로 대기 불가), `-Extra` 따옴표 중첩(§6), Windows 업데이트 자동 재시작으로 평가 중단(활성 시간 조정).
- 창 있는 녹화는 4번째 에피소드에서 VRAM OOM → 헤드리스 `--enable_cameras`. `--num-envs 4` + Kit 뷰포트 4개 방식은 10배 느리고 Hydra 동기화 깨짐 → 1 env 순차 녹화 + ffmpeg 타일.

**학습 지표와 평가가 어긋난 사례**: 5g(연장) 학습 말기 r_dwell −0.07·대칭 손실 0.15로 최고였으나 평가 20/40. 5h는 지표가 5e와 비슷했으나 S1 6/40.

**미해결·다음**
- S2(단단·점착 흙)에서 목표 홀드 중 미끄러져 전도. S1 정책 유지하며 S2 내성을 얻는 방법 없음(혼합·커리큘럼 모두 S1 손상).
- 중간 체류 드리프트 경계(0.3~0.4 m) 사례가 실패의 전부. 체류 벌점 상향은 역효과였으므로 다른 항 필요.
- 목표 통과 후 1.3~6 m 지나쳐 정지하는 사례(5h·5i) — 목표 래치 재설계 후보.
- 홀드 룰에 반경 조건 추가 여부(평가 표준 결정 사항).

## 9. 산출물 파일

- `checkpoints/`: `slope5e_final.pt`, `slope5b_start.pt`(각 7 MB). 원본은 `terrain/output/slope_course/<run>/`(미추적).
- `code/scripts/`(8개), `code/launchers/`(7개 .ps1), `code/params/{5e,5b}/`(agent·env·train_cli yaml).
- `eval/logs/`: `eval_s5e_S1.log`, `eval_s5e_S1_rep2.log`, `eval_s5e_S2.log`, `eval_s5b_S1.log`, `eval_s5b_S2.log`(각 11 MB, UTF-16 LE).
- 큰 파일(zip 미포함): 스냅샷 `gusev_highland_slope25_start_fine.pkl`(46 MB, 공유 드라이브 + §2 재생성 명령), 영상 `mars_s5e_S1_1018_1806_tile.mp4`(33 MB, 공유 드라이브), 지형 USD·팀 베드·앵커 보행기는 저장소.
- 문서: 이 README. 팀 문서는 `terrain/team_setup/*.md`, `terrain/TEAM_GUIDE.md`.

## 10. 최소 제출본 확인

1. 학습 한 줄 / 기준 해시: §0·§6. 패치 없음(브랜치 `vimf1/slope-descent` 361e8e1이 전부).
2. 최종·출발 체크포인트: `checkpoints/`.
3. 보상·성공 조건: §1·§4.
4. `[H1]` 항목: §3(팀 계약 동일 + 과제 상수 표).
5. 최종 결과: §7, `eval/logs/`.
