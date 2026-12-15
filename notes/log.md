# 작업 로그 (실패와 변경 사항)

## 2026-12-14 — 촬영
- IMG_0601 (Set 1 1차): extract_frames.py 경고 없음. 그러나 모든 프레임 아래쪽에 가까운 콘크리트 턱이 걸림(손으로 돌릴 때 생기는 평행이동 때문에 시차 우려), 회전 약 83°(규정 60–80° 초과), HDR(Dolby Vision) 켜짐 → 재촬영
- IMG_0603 (Set 2 1차): 가방을 가까운 물체로 사용. 기본 옵션(overlap 0.6)으로는 2장만 추출되고 둘 다 가방이 없음 → `--every 30`으로 추출해야 함을 확인. HDR 켜짐이라 Set 1과 조건을 맞추려 재촬영
- 설정 변경: HDR 비디오 OFF, 안정화 향상 OFF, 카메라 잠금 ON
- IMG_0606 (Set 1 2차): 턱 문제 해결, SDR. 회전 약 57°로 규정보다 좁음 → 재촬영
- IMG_0608 (Set 2 2차): 18프레임(every 30) 중 001–013에 가방 → **최종 Set 2**
- IMG_0612 (Set 1 3차): 회전 약 80°, 패닝 중앙값 4.3°/s(상위 10% 5.0°/s), 블러 프레임 0, 세로 흔들림 중앙값 0.25px → **최종 Set 1**

## 2026-12-15 — 검출·기술·매칭 (노션 2–5번)
- 구현: `panorama/imgproc.py`(NumPy 가우시안 블러·그래디언트·max filter·쌍선형 샘플링), `detect.py`(Harris, SIFT 검출), `describe.py`(강의 버전 SIFT 디스크립터), `match.py`(NN + ratio test). 확인: `python run.py --exp features`
- 가우시안 블러를 cv2.GaussianBlur와 비교: 최대 차이 0.0009 (0–1 스케일)
- SIFT contrast threshold: Lowe 값 0.03이면 프레임당 약 1,300개 → 0.0133(= 0.04/3, OpenCV 기본)으로 약 3,000개
- 관찰: 강의 버전 디스크립터로 frame 0–1 매칭 시 ratio 0.75에서 122개 매칭, 교차 검증용 cv2 RANSAC inlier 22개 (cv2 SIFT는 약 320개). 회전 복사본(15/30/90°)에서는 정확도가 85–99%로 높음 → 회전 불변성은 동작하고, 약점은 다른 데 있음. E1b 후보: 디스크립터 창 크기(키포인트 스케일에 비례), 가우시안 가중치, 정규화 후 0.2 클리핑 (간단히 시험했을 때 창 크기 변경만으로 inlier 22 → 61)
- 호모그래피 구현 (`panorama/homography.py`): Hartley 정규화 DLT + RANSAC(4점 모델, inlier 재피팅). 확인: `python run.py --exp homography`
  - 합성 데이터: 잡음 없으면 오차 ~1e-12 px(정규화) / ~1e-9 px(비정규화)
  - 실제 프레임(1000회, τ=3): inlier 14 / 24 / 21, inlier 비율 11–16% → p=0.99에 필요한 반복 7,600–26,500회. 강의 버전 디스크립터의 낮은 inlier 비율이 RANSAC 부담으로 이어짐 → E1b 개선 동기
