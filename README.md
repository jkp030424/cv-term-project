# Computer Vision Term Project — Video Panorama

스마트폰 영상으로 파노라마를 만드는 파이프라인 (detection → description → matching → RANSAC homography → chaining → warping → blending).

## 구조
- `panorama/` — 단계별 구현 (단계마다 함수 하나)
- `run.py` — 실험 실행 (`python run.py --exp e1a` 등)
- `extract_frames.py`, `test_pairs.py` — 제공 스크립트 (수정하지 않음)
- `data/` — 원본 영상, 추출 프레임과 summary.json, 체크 포인트(JSON)
- `results/` — 실험별 통계·그림, 최종 파노라마
- `notes/` — 날짜별 로그, AI 사용 기록

## 데이터 준비
```
python extract_frames.py data/videos/set1.mov -o data/set1_frames
python extract_frames.py data/videos/set2.mov --set 2 --every 30 -o data/set2_frames
```

## 촬영 설정
iPhone 18 Pro, 메인(1×) 렌즈, 3840×2160, 30fps, HDR 비디오 OFF, 안정화 향상 OFF, 카메라 잠금 ON, AE/AF 잠금
(기본 안정화는 기본 카메라 앱에서 끌 수 없음)
