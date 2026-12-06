"""SAM 3 단독 동작 확인 (학교 PC, sam3 환경).

사용법:  python tools/sam3_smoke_test.py <이미지> <프롬프트> [score_threshold]
예:      python tools/sam3_smoke_test.py data/books.jpg book
"""
import sys
import time

import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

img_path, prompt = sys.argv[1], sys.argv[2]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

# 공식 예제와 같이 bfloat16 autocast로 실행한다 (없으면 BFloat16/Float dtype 오류)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
autocast = torch.autocast("cuda", dtype=torch.bfloat16)

print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0),
      torch.cuda.get_device_capability(0), "bf16:", torch.cuda.is_bf16_supported())

t = time.perf_counter()
with autocast:
    processor = Sam3Processor(build_sam3_image_model())
torch.cuda.synchronize()
print(f"load {time.perf_counter() - t:.1f}s")

image = Image.open(img_path).convert("RGB")
torch.cuda.reset_peak_memory_stats()
for i in range(4):  # run0은 예열
    t = time.perf_counter()
    with autocast:
        state = processor.set_image(image)
        out = processor.set_text_prompt(state=state, prompt=prompt)
    torch.cuda.synchronize()
    scores = out["scores"]
    print(f"run{i} {(time.perf_counter() - t) * 1000:.0f} ms  count={int((scores >= thr).sum())}  "
          f"masks shape={tuple(out['masks'].shape)} dtype={out['masks'].dtype}  scores={[round(float(s), 2) for s in scores]}")
print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
