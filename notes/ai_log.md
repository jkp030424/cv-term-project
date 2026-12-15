# AI 사용 기록

| 날짜 | 물어본 것 | 그대로 쓴 것 / 고친 것과 이유 | AI 출력에서 찾은 오류 |
|---|---|---|---|
| 2026-12-14 | 과제 안내서 번역, 촬영 방법, 촬영본 점검(extract_frames.py 실행) | | |
| 2026-12-15 | 파이프라인 1차 초안 코드 전체 작성 (Claude) | 초안은 모두 Claude가 작성: `panorama/imgproc.py`, `detect.py`(Harris, SIFT 검출), `describe.py`(강의 버전 SIFT 디스크립터), `match.py`(NN + ratio test), `viz.py`, `run.py --exp features`. 이후 내가 수정한 부분은 아래에 날짜별로 추가 | |

## 메모
- 2026-12-15: 코드 초안은 전부 Claude(claude.ai)로 작성. 이후 직접 읽고 수정·실험한 내용과, AI 출력에서 찾은 오류를 이 파일에 계속 추가할 것
