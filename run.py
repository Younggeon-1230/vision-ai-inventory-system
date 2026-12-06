"""서버 실행: python run.py

환경변수
  VISION_SEGMENTER  background(기본, GPU 불필요) | sam3(학교 PC)
  VISION_FALLBACK   1(기본): SAM 3 로드 실패 시 background로 자동 전환
  PORT              기본 5000
"""

import logging
import os

from app import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"\n  ▶ 브라우저에서 http://127.0.0.1:{port} 을 여세요\n")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)
