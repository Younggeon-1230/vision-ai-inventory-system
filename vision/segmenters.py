"""물품 마스크를 만드는 세그멘터 어댑터.

모든 세그멘터는 같은 형태로 동작한다.
    segment(frame_bgr, roi, prompt) -> 구역 크기(roi.h, roi.w)의 bool 마스크

- ``Sam3Segmenter``      : SAM 3 텍스트 프롬프트 분할 (학교 PC, GPU 필요)
- ``BackgroundSegmenter``: 구역 위쪽 빈 공간의 색과 다른 픽셀을 물품으로 보는 고전적 방식
                           (GPU 없이 동작. 집 개발용이자 시연 비상용)
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Roi

log = logging.getLogger(__name__)


@dataclass
class SegmentResult:
    mask: np.ndarray  # (roi.h, roi.w) bool
    instances: int  # 찾은 객체 수 (배경차이 방식은 연결 영역 수)
    scores: list[float] = field(default_factory=list)


class BackgroundSegmenter:
    """구역 위쪽 기준 띠(빈 공간)의 색을 배경으로 보고, 그와 다른 픽셀을 물품으로 본다.

    구역을 지정할 때 위쪽에 빈 공간이 있어야 기준색을 잡을 수 있다
    (예: 책 높이 6~7cm, 구역 높이 10cm).
    """

    name = "background"

    def __init__(self, color_threshold: float = 28.0) -> None:
        self.color_threshold = color_threshold
        self._bg_lab: dict[int, np.ndarray] = {}

    def calibrate(
        self, zone_id: int, frame_bgr: np.ndarray, roi: Roi, band_ratio: float = 0.12, direction: str = "up"
    ) -> None:
        """비어 있는 쪽 띠의 색을 배경으로 기억한다 (쌓기: 위쪽, 꽂기: 채워지는 반대편 끝)."""
        crop = roi.crop(frame_bgr)
        if direction == "right":
            band = crop[:, -max(2, int(roi.w * band_ratio)) :]
        elif direction == "left":
            band = crop[:, : max(2, int(roi.w * band_ratio))]
        else:
            band = crop[: max(2, int(roi.h * band_ratio))]
        lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        self._bg_lab[zone_id] = np.median(lab, axis=0)

    def has_calibration(self, zone_id: int) -> bool:
        return zone_id in self._bg_lab

    def set_calibration(self, zone_id: int, lab: list[float]) -> None:
        self._bg_lab[zone_id] = np.asarray(lab, dtype=np.float32)

    def get_calibration(self, zone_id: int) -> list[float] | None:
        bg = self._bg_lab.get(zone_id)
        return None if bg is None else [float(v) for v in bg]

    def segment(
        self, frame_bgr: np.ndarray, roi: Roi, prompt: str, zone_id: int = 0, direction: str = "up"
    ) -> SegmentResult:
        if zone_id not in self._bg_lab:
            self.calibrate(zone_id, frame_bgr, roi, direction=direction)
        crop = roi.crop(frame_bgr)
        lab = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        dist = np.linalg.norm(lab - self._bg_lab[zone_id], axis=2)
        mask = (dist > self.color_threshold).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        count, _ = cv2.connectedComponents(mask)
        return SegmentResult(mask=mask.astype(bool), instances=max(0, count - 1))


class Sam3Segmenter:
    """SAM 3 텍스트 프롬프트 분할.

    구역을 약간 넓혀 잘라낸 이미지에 SAM 3를 실행하고, 점수가 기준 이상인
    모든 인스턴스 마스크를 합쳐 구역 크기로 돌려준다. 모델은 처음 쓸 때 한 번만 읽는다.
    공식 README의 ``build_sam3_image_model``/``Sam3Processor`` API만 사용한다.
    공식 예제 노트북처럼 autocast 안에서 실행한다
    (autocast 없이 실행하면 "mat1 and mat2 must have the same dtype" 오류가 난다).
    정밀도는 GPU 세대에 따라 고른다 (``sam3_autocast_dtype`` 참고).
    """

    name = "sam3"

    # SAM 3 프로세서가 이 값 미만은 아예 버린다. 점수를 진단용으로 보려고 낮게 둔다.
    _PROCESSOR_FLOOR = 0.1

    def __init__(self, score_threshold: float | None = None, margin_ratio: float = 0.15) -> None:
        if score_threshold is None:
            import os

            score_threshold = float(os.environ.get("SAM3_SCORE_THRESHOLD", "0.4"))
        self.score_threshold = score_threshold
        self.margin_ratio = margin_ratio
        self._processor = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._processor is not None

    def load(self) -> None:
        with self._lock:
            if self._processor is not None:
                return
            try:
                from sam3.model.sam3_image_processor import Sam3Processor
                from sam3.model_builder import build_sam3_image_model

                import torch

                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                log.info("SAM 3 모델을 불러오는 중... (autocast %s)", sam3_autocast_dtype())
                with self._autocast():
                    model = build_sam3_image_model()
                    self._processor = Sam3Processor(model, confidence_threshold=self._PROCESSOR_FLOOR)
                log.info("SAM 3 모델 준비 완료")
            except Exception as exc:  # pragma: no cover - 학교 PC에서만 실행
                self.load_error = f"{type(exc).__name__}: {exc}"
                log.exception("SAM 3 모델 로드 실패")
                raise

    @staticmethod
    def _autocast():
        import torch

        return torch.autocast("cuda", dtype=sam3_autocast_dtype())

    def segment(
        self, frame_bgr: np.ndarray, roi: Roi, prompt: str, zone_id: int = 0, direction: str = "up"
    ) -> SegmentResult:
        from PIL import Image

        self.load()
        frame_h, frame_w = frame_bgr.shape[:2]
        area = roi.expanded(self.margin_ratio, frame_w, frame_h)
        crop_rgb = cv2.cvtColor(area.crop(frame_bgr), cv2.COLOR_BGR2RGB)

        with self._lock, self._autocast():
            state = self._processor.set_image(Image.fromarray(crop_rgb))
            output = self._processor.set_text_prompt(state=state, prompt=prompt)

        masks = _to_numpy(output.get("masks"))
        scores = _to_numpy(output.get("scores"))
        if masks is None or masks.size == 0:
            return SegmentResult(mask=np.zeros((roi.h, roi.w), bool), instances=0)

        masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1]) > 0.5
        scores = scores.reshape(-1) if scores is not None else np.ones(len(masks))
        keep = scores >= self.score_threshold

        union = np.zeros(masks.shape[-2:], bool)
        for m in masks[keep]:
            union |= m
        if union.shape != (area.h, area.w):
            union = cv2.resize(union.astype(np.uint8), (area.w, area.h), interpolation=cv2.INTER_NEAREST).astype(bool)

        # 넓힌 영역 좌표 → 원래 구역 좌표로 잘라낸다.
        ox, oy = roi.x - area.x, roi.y - area.y
        roi_mask = union[oy : oy + roi.h, ox : ox + roi.w]
        return SegmentResult(
            mask=roi_mask,
            instances=int(keep.sum()),
            scores=[round(float(s), 3) for s in scores],
        )

    def detect(self, frame_bgr: np.ndarray, prompts: list[str]) -> dict[str, list[tuple]]:
        """화면 전체에서 프롬프트별 인스턴스 박스를 찾는다 (자동 품목 인식용).

        잘라내지 않은 전체 프레임을 넣고, 이미지 설정(set_image)은 한 번만 한 뒤 프롬프트만 바꿔
        여러 번 실행한다 (프로세서가 이미지 특징을 state에 보관한다).
        반환: {프롬프트: [(x1, y1, x2, y2, score), ...]}  (프레임 픽셀 좌표, score_threshold 이상만)
        """
        from PIL import Image

        self.load()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        found: dict[str, list[tuple]] = {}
        with self._lock, self._autocast():
            state = self._processor.set_image(Image.fromarray(rgb))
            for prompt in prompts:
                output = self._processor.set_text_prompt(state=state, prompt=prompt)
                boxes = _to_numpy(output.get("boxes"))
                scores = _to_numpy(output.get("scores"))
                rows: list[tuple] = []
                if boxes is not None and boxes.size and scores is not None:
                    for (x1, y1, x2, y2), s in zip(boxes.reshape(-1, 4), scores.reshape(-1)):
                        if s >= self.score_threshold:
                            rows.append((float(x1), float(y1), float(x2), float(y2), float(s)))
                found[prompt] = rows
        return found


def sam3_autocast_dtype():
    """SAM 3 autocast 정밀도를 고른다.

    - Ampere(8.x) 이상: bfloat16 (공식 예제와 같음)
    - Turing(7.x) 이하, 예: 학교 RTX 2080 SUPER: float16
      Turing은 bf16 연산 장치가 없고, bf16에서는 메모리 절약형 attention 커널을 못 써서
      느린 기본(math) 커널로 떨어진다. fp16이면 텐서 코어와 메모리 절약형 커널을 쓸 수 있다.
    - 환경변수 SAM3_DTYPE=bfloat16|float16 으로 강제할 수 있다.
    """
    import os

    import torch

    forced = os.environ.get("SAM3_DTYPE", "").strip().lower()
    if forced in ("bfloat16", "bf16"):
        return torch.bfloat16
    if forced in ("float16", "fp16", "half"):
        return torch.float16
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def create_segmenter(kind: str):
    kind = (kind or "background").lower()
    if kind == "sam3":
        return Sam3Segmenter()
    if kind == "background":
        return BackgroundSegmenter()
    raise ValueError(f"알 수 없는 세그멘터: {kind} (sam3 또는 background)")
