"""자동 품목 인식 확인 (sam3 환경, GPU 필요).

사용법:  python tools/sam3_autodetect_test.py <이미지> [--fill 품목=현재재고가정%]...
예:      python tools/sam3_autodetect_test.py frame.jpg --fill 딱풀=100 --fill 노트=100
결과: 후보 목록과 처리 시간을 출력하고, 후보를 그린 <이미지이름>_candidates.jpg를 같은 폴더에 저장한다.
        (탐지 원본 박스는 흰 실선, 후보 구역은 색 점선. OpenCV 글꼴이 한글을 못 그려 라벨은 #번호·프롬프트·점수)
"""
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.catalog import CATALOG  # noqa: E402
from vision.autodetect import build_candidates  # noqa: E402
from vision.segmenters import Sam3Segmenter  # noqa: E402

COLORS = [(40, 60, 230), (60, 170, 40), (230, 120, 30), (200, 40, 160), (20, 170, 220), (140, 140, 20)]

args = sys.argv[1:]
fills = {}
while "--fill" in args:  # --fill 이름=값 (여러 번 가능). 기본은 80
    i = args.index("--fill")
    try:
        name, value = args[i + 1].rsplit("=", 1)
        fills[name] = float(value)
    except (IndexError, ValueError):
        sys.exit("--fill 은 '품목=숫자' 형태로 주세요. 예: --fill 딱풀=100")
    del args[i : i + 2]
if len(args) != 1:
    sys.exit(__doc__)
path = Path(args[0])
frame = cv2.imread(str(path))
if frame is None:
    sys.exit(f"이미지를 읽을 수 없습니다: {path}")
h, w = frame.shape[:2]

seg = Sam3Segmenter()
t = time.perf_counter()
seg.load()
print(f"모델 로드 {time.perf_counter() - t:.1f}s · 이미지 {w}x{h} · score_threshold {seg.score_threshold}")

prompts = list(dict.fromkeys(i["prompt"] for i in CATALOG))
for run in range(2):  # 0번째는 예열
    t = time.perf_counter()
    dets = seg.detect(frame, prompts)
    ms = (time.perf_counter() - t) * 1000
    print(f"detect run{run}: {ms:.0f} ms ({len(prompts)}개 프롬프트)")

print("\n[프롬프트별 탐지]")
for p in prompts:
    print(f"  {p:16s} {len(dets[p])}개 " + ", ".join(f"{d[4]:.2f}" for d in dets[p]))

cands = build_candidates(dets, CATALOG, w, h, fills=fills)
print(f"현재 재고 가정: {fills or '기본 80%'}")
print(f"\n[후보 {len(cands)}개]")
out = frame.copy()
for i, c in enumerate(cands):
    print(f"  #{i + 1} {c['name']:8s} {c['prompt']:15s} {c['direction']:5s} x={c['x']} y={c['y']} w={c['w']} h={c['h']} score={c['score']} 인스턴스={c['instances']} 가정={c['assumed_fill']:g}%")
    color = COLORS[i % len(COLORS)]
    x, y, cw, ch = c["x"], c["y"], c["w"], c["h"]
    for sx in range(x, x + cw, 14):  # 점선
        for (yy) in (y, y + ch):
            cv2.line(out, (sx, yy), (min(sx + 8, x + cw), yy), color, 2)
    for sy in range(y, y + ch, 14):
        for (xx) in (x, x + cw):
            cv2.line(out, (xx, sy), (xx, min(sy + 8, y + ch)), color, 2)
    cv2.putText(out, f"#{i + 1} {c['prompt']} {c['score']:.2f}", (x + 4, max(18, y + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
for p in prompts:
    for d in dets[p]:
        cv2.rectangle(out, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (255, 255, 255), 1)
dest = path.with_name(path.stem + "_candidates.jpg")
cv2.imwrite(str(dest), out)
print(f"\n저장: {dest}")
