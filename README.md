# Computer Vision Term Project — Video Panorama

AIE3008 컴퓨터 비전 텀 프로젝트. 스마트폰 영상으로 파노라마를 만드는 파이프라인을 NumPy로 직접 구현했다.

detection → description → matching → RANSAC homography → chaining → warping → blending

라이브러리는 입출력, 색 변환, 그리기, `numpy.linalg`에만 썼다. OpenCV의 SIFT·`findHomography`는 결과 교차 확인(채점용 기준 H)에만 썼다.

## 최종 결과

| 파일 | 설명 |
| --- | --- |
| `results/final/panorama_set1_every60.jpg` | **최종 파노라마**. Set 1, 60프레임 간격 10장, 가운데 기준, band 50px |
| `results/final/panorama_set1_frames.jpg` | 같은 설정을 제출용 Set 1 프레임 4장에 적용 |
| `results/final/panorama_set2_frames.jpg` | 같은 설정을 Set 2(옆으로 걸으며 촬영, 18장)에 적용. 배경은 이어지지만 가까운 가방이 반투명하게 깨짐 (예상된 실패, E9) |
| `results/final/stats_*.json` | 크기, 잘림 비율, 쌍별 inlier 수, 고스트 |

최종 설정은 실험으로 골랐다.

| 단계 | 선택 | 근거 |
| --- | --- | --- |
| 검출 | SIFT | E1a |
| 디스크립터 | 강의 버전 + E1b 개선 9개 | E1b |
| 매칭 | NN + ratio 0.75 + mutual | E2 |
| 호모그래피 | RANSAC τ = 3px, inlier 재피팅 + Hartley 정규화 | E3, E4 |
| 워핑 | 역방향 + bilinear | E5 |
| 블렌딩 | band 50px | E6 |
| 프레임 간격 | 60프레임 | E7 |
| 기준 프레임 | 가운데 | E8 |

## 구조

```
panorama/          단계마다 함수 하나
  imgproc.py       가우시안 블러, 그래디언트, max filter, bilinear 샘플링
  detect.py        harris(), sift_detect() (+ refine_keypoints, edge_filter)
  describe.py      sift_describe() (강의 버전 + E1b 스위치)
  match.py         match_descriptors() (NN + ratio test, mutual)
  homography.py    dlt() (Hartley 정규화), ransac_homography() (4점 / 재피팅)
  chain.py         chain_homographies()
  warp.py          canvas_frame(), warp_inverse(), warp_forward()
  blend.py         blend_into() (band 폭 α 블렌딩)
  viz.py           매칭 그림
run.py             실험 실행 (실험마다 --exp 하나)
extract_frames.py  제공 스크립트 (수정 안 함)
test_pairs.py      제공 스크립트 (수정 안 함)
data/
  videos/          set1.mov (IMG_0612), set2.mov (IMG_0608)
  set1_frames/     Set 1 프레임 4장 + summary.json, manifest.csv
  set2_frames/     Set 2 프레임 18장 (every 30) + summary.json, manifest.csv
  set1_every{5,15,30,60}/   E7용 (jpg는 영상에서 다시 만듦, summary.json·manifest.csv만 포함)
  checkpoints.json 쌍마다 직접 찍은 대응점 5개 (E3, E4, E7 채점)
results/           실험별 stats.json, table.csv, 그림
notes/
  log.md           날짜별 작업·실패 로그
  ai_log.md        AI 사용 기록
```

## 설치

```bash
pip install -r requirements.txt     # numpy, opencv-python, matplotlib
```

확인한 버전: Python 3.11, numpy 2.5, opencv-python 5.0, matplotlib 3.11

## 데이터 준비

```bash
python extract_frames.py data/videos/set1.mov -o data/set1_frames
python extract_frames.py data/videos/set2.mov --set 2 --every 30 -o data/set2_frames
for n in 5 15 30 60; do python extract_frames.py data/videos/set1.mov --every $n -o data/set1_every$n; done
```

## 실험 실행

모든 실험은 `python run.py --exp <이름>`으로 돌리고, 결과는 `results/<이름>/`에 저장된다.

| 플래그 | 실험 | 주요 옵션 | 시간 |
| --- | --- | --- | --- |
| `--exp features` | 검출·디스크립터·매칭 확인 | `--detector harris\|sift` | 수 초 |
| `--exp homography` | DLT·RANSAC 확인 (합성 + 실제 프레임) | `--iters`, `--tau` | 수 초 |
| `--exp e1a` | Harris vs SIFT (축소본, 인접 쌍) | `--factors 1.5,2,3,4` | 약 1분 |
| `--exp e1b` | 디스크립터 개선 9개 누적 추가 / 하나씩 빼기 | | 약 2분 |
| `--exp e2` | ratio test 끄기 / 0.6 / 0.75 / 0.9 | | 약 1분 |
| `--exp e3` | 4점 vs 재피팅 × 정규화 유무 | `--checkpoints` | 약 1분 |
| `--exp e4` | RANSAC τ × 반복 횟수 | `--taus 1,3,10`, `--iters-list 20,100,500` | 약 2분 |
| `--exp e5` | 정방향 vs 역방향 × nearest vs bilinear | | 약 15초 |
| `--exp e6` | 블렌딩 band 폭 0 / 10 / 50 / 200px / 겹침 전체 | | 약 40초 |
| `--exp e7` | 프레임 간격 5 / 15 / 30 / 60 | (데이터 준비의 every 폴더 필요) | 약 5분 |
| `--exp e8` | 기준 프레임 0–3 | | 약 25초 |
| `--exp e9` | Set 2 (시차) | | 약 1분 |
| `--exp final` | 최종 파노라마 | `--frames data/set1_every60` 또는 `data/set2_frames`, `--band 50` | 10–60초 |

공통 옵션: `--frames` (기본 `data/set1_frames`), `--ratio 0.75`, `--iters 1000`, `--tau 3`, `--seed 0`, `--results results`

최종 파노라마 다시 만들기:

```bash
python run.py --exp final --frames data/set1_every60
```

## 촬영 설정

iPhone 18 Pro, 메인(1×) 렌즈, 3840×2160, 30fps, HDR 비디오 OFF, 안정화 향상 OFF, 카메라 잠금 ON, AE/AF 잠금 (기본 안정화는 기본 카메라 앱에서 끌 수 없음)

- Set 1 (`set1.mov` = IMG_0612): 제자리에서 손으로 약 80° 회전, 583프레임
- Set 2 (`set2.mov` = IMG_0608): 가까운 가방 앞을 옆으로 걸으며 촬영, 524프레임

촬영 시행착오는 `notes/log.md` 2026-12-14 항목에 있다.

## AI 사용

코드 초안은 전부 Claude(claude.ai)로 작성했다. 예측과 분석은 직접 썼고, AI 출력에서 찾은 오류와 수정 내용은 `notes/ai_log.md`에 날짜별로 기록했다. 실험별 예측·분석 원문(결과 보기 전 예측, 이후 분석과 수정, 시각 포함)은 `notes/predictions_analysis.md`에 그대로 남겼다.
