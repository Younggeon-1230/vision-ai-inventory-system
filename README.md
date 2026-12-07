# Vision AI Inventory System

Vision AI 파운데이션 모델을 이용한 **창고 재고 실사 시스템**입니다.
웹캠 화면에서 재고가 쌓이는 구역을 지정하면, 물품이 드나드는 움직임을 감지하고
움직임이 멈춘 뒤 비전 모델로 재고 높이를 다시 재서 재고율(%)을 갱신합니다.
재고율이 기준 아래로 내려가면 보충 알림을 띄웁니다.

## 시연 시나리오

책 더미를 A4 용지 재고라고 가정합니다.

1. 웹캠에 책 더미(높이 약 6~7cm)가 보이게 둡니다. 카메라는 **옆에서** 바라봅니다.
2. **[+ 구역 추가]** → 품목(예: A4 용지 · `book`)을 고르고 책이 쌓인 곳을 드래그합니다.
   아래쪽 경계를 바닥(책상 면)에 맞추고, 위쪽은 약 10cm 높이까지 잡습니다.
   구역의 아래쪽 = 0%, 위쪽 = 100%입니다.
3. 초기 실사로 현재 재고율(약 60~70%)이 표시됩니다.
4. 책을 **추가**하면 → 움직임 감지 → 손이 빠지고 안정되면 자동 실사 → 재고율 증가(입고 감지).
5. 책 여러 권을 **빼면** → 같은 방식으로 재고율 감소(반출 감지).
6. 재고율이 알림 기준(기본 35%) **미만**이 되면
   `A4 용지의 재고가 35% 미만입니다. 추가 보충이 필요합니다.` 알림이 뜹니다.

### 확장: 품목별 여러 구역

- 한 화면에 구역을 최대 6개까지 지정할 수 있습니다 (예: A4 용지, 복사용지 박스, 종이컵).
- 구역마다 프롬프트와 알림 기준이 따로 있고, 움직임이 생긴 구역만 다시 실사합니다.
- 구역마다 **측정 방향**을 고릅니다.
  - 쌓기 ↑ : 아래 0% → 위 100% (A4 용지, 박스, 종이컵)
  - 꽂기 → / ← : 한쪽 끝 0% → 반대쪽 100% (파일철·바인더처럼 세워 꽂는 물건)
  - 꽂기는 북엔드로 받쳐 두면 남은 물건이 쓰러져 빈자리를 메우는 오차를 줄일 수 있습니다.
- 카메라가 움직였으면 카드의 ✥ 버튼으로 구역 위치만 다시 지정합니다 (이름·기준·기록 유지).
- 오른쪽 카드에서 구역별 재고율·추이를 보고, 기준 변경·개별 실사·삭제를 할 수 있습니다.
- 시연 팁: 흰 책상·형광등 반사는 인식을 떨어뜨립니다. 책 밑에 어두운 천이나 매트를 까세요.

### 녹화 영상으로 시연하기 (발표용)

1. 휴대폰을 삼각대 등에 고정하고 **가로**로 촬영합니다 (1080p, 30fps). 촬영 중에는 카메라를 움직이지 않습니다.
2. 아이폰 영상(HEVC)은 Chrome에서 안 열릴 수 있으니 H.264 MP4로 바꿉니다.
   `ffmpeg -i input.mov -c:v libx264 -crf 20 -preset veryfast -an demo.mp4`
3. 웹 화면에서 **[동영상 불러오기]** → 첫 화면에서 멈춘 상태로 구역을 지정 → **[▶ 재생]**.
4. 재생되는 영상은 웹캠과 똑같이 서버로 전송되어 움직임 감지·SAM 3 실사가 진행됩니다.
5. 깨끗한 기록으로 찍으려면 `DATA_DIR=runtime_demo`처럼 새 폴더를 지정해 서버를 켭니다.

### 확장: 서버 재시작 비교

- 서버를 끌 때(Ctrl+C) 그 순간의 화면과 재고율을 DB에 저장합니다.
- 서버를 다시 켜고 카메라를 켜면 자동으로 한 번 실사해, 종료 시점과 재고율이 다르면
  두 화면을 나란히 보여 줍니다 ("서버가 꺼져 있던 동안 재고 변화").

## 동작 원리

```text
웹캠(브라우저) ─▶ /frame ─▶ 구역 움직임 감지 (프레임 차이 + Optical Flow)
                              │ 움직임이 멈추면
                              ▼
                       세그멘터로 물품 마스크 생성 (SAM 3 또는 배경차이)
                              ▼
               구역 안 마스크의 가장 높은 지점 → 재고율(%)
                              ▼
            증가/감소 기록 · 기준 미만이면 알림 · SQLite 저장
```

| 세그멘터 | 설정 | 용도 |
|---|---|---|
| `sam3` | `VISION_SEGMENTER=sam3` | 학교 PC(RTX 2080 SUPER). 프롬프트(예: `book`)로 물품을 찾아 분할 |
| `background` | 기본값 | GPU 불필요. 구역 위쪽 빈 공간의 색과 다른 픽셀을 물품으로 봄. 집 개발용·비상용 |

SAM 3 로드에 실패하면 자동으로 `background`로 전환합니다(`VISION_FALLBACK=1`).

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `SAM3_DTYPE` | 자동 | Ampere 이상 `bfloat16`, Turing(2080 SUPER) `float16` |
| `SAM3_SCORE_THRESHOLD` | `0.4` | 이 점수 이상인 SAM 3 결과만 재고로 봄 |
| `VISION_STILL_FRAMES` | `4` | 움직임 뒤 이만큼 잠잠하면 다시 실사 (약 0.1초 간격) |

## 실행 방법

### 집 PC (Windows, GPU 없음)

1. [Python 3.12](https://www.python.org/downloads/) 설치 (설치 화면에서 **Add python.exe to PATH** 체크)
2. 터미널(VS Code의 PowerShell)에서:

```powershell
git clone https://github.com/Younggeon-1230/vision-ai-inventory-system.git
cd vision-ai-inventory-system
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest          # 테스트 확인
python run.py             # http://127.0.0.1:5000 접속
```

웹캠이 없으면 **[사진 업로드]**로 사진을 넣고 구역을 지정해 시험할 수 있습니다.

### 학교 PC (WSL, sam3 환경)

```bash
conda activate sam3
cd ~/work/vision_ai/vision-ai-inventory-system
git pull
pip install "flask>=3.0" "opencv-python-headless>=4.8,<4.12"   # numpy<2 유지
python -c "import numpy; print(numpy.__version__)"              # 1.26.x 인지 확인
python tools/sam3_smoke_test.py data/books.jpg book              # SAM 3 단독 확인
VISION_SEGMENTER=sam3 python run.py
```

Windows 브라우저에서 `http://127.0.0.1:5000`을 엽니다.

## 폴더 구성

```text
app/        Flask 앱, 구역 감시 상태머신 (monitor.py)
vision/     재고율 계산(geometry), 움직임 감지(motion), 세그멘터(segmenters)
database/   SQLite 스키마와 저장소
templates/  웹 페이지
static/     CSS, JavaScript
tests/      단위·통합 테스트 (합성 장면으로 시연 흐름 검증)
tools/      SAM 3 단독 확인 스크립트
runtime/    실행 중 생성되는 DB와 스냅샷 (Git 제외)
```

## 기반 연구 프로젝트

이 저장소가 최종 프로젝트입니다. 아래 두 저장소는 앞선 실험 기록으로, 수정하지 않고 참고용으로 보존합니다.
코드를 통째로 복사하지 않고, 필요한 아이디어만 이 저장소 구조에 맞게 다시 작성했습니다.

| 저장소 | 내용 | 이 프로젝트에서 이어받은 것 |
|---|---|---|
| [SAM2.1](https://github.com/Younggeon-1230/SAM2.1) | SAM 2.1 웹캠 분할, Optical Flow, Async Hybrid 추적, 성능 계측 | 브라우저 웹캠 → Flask 프레임 전송 구조, Optical Flow 움직임 감지, "무거운 모델은 필요할 때만" 설계 |
| [grounding-dino-flask](https://github.com/Younggeon-1230/grounding-dino-flask) | Grounding DINO 1.6 Pro 텍스트 기반 다중 객체 검출 | 텍스트 프롬프트로 물품을 지정하는 방식 (SAM 3로 대체, 향후 교차 검증용) |

## 한계

- 단일 카메라이므로 실제 cm를 재지 않고, **구역 높이 대비 비율**만 계산합니다.
- 카메라와 구역 아래쪽 경계가 고정돼 있어야 합니다.
- 물품이 구역 밖으로 넘치거나 다른 물체가 구역 안에 남아 있으면 오차가 생깁니다.
- 모델 체크포인트, API 토큰, 실행 DB는 Git에 저장하지 않습니다.
