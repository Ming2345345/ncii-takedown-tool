"""可擴充人臉偵測與特徵辨識器介面。

目前正式啟用：
- ``arcface``：InsightFace ``buffalo_l``（SCRFD det_10g 偵測 ＋ w600k_r50 ArcFace 512 維特徵）

擴充介面：
- 保留 ``BaseFaceRecognizer`` 與 ``RECOGNIZER_REGISTRY`` 介面；若未來需要接入其他辨識模型，
  繼承 ``BaseFaceRecognizer`` 並向 ``RECOGNIZER_REGISTRY`` 註冊即可。
  （v5 評估已證實 AdaFace 與 ArcFace＋AdaFace 融合對低畫質換臉辨識無助益，故前端不顯示待整合選項。）
"""

from __future__ import annotations

import os
import platform
import threading
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


FALLBACK_MODEL_ROOT = Path.home() / ".insightface"


def resolve_model_root(explicit_root: str | Path | None = None) -> Path:
    """決定 InsightFace 模型根目錄。

    優先順序：
    1. 明確傳入參數或環境變數 ``FACE_CHECK_MODEL_ROOT``
    2. 使用者家目錄 ``~/.insightface``（不存在時由 InsightFace 自動下載 ``buffalo_l``）
    """
    env_root = os.environ.get("FACE_CHECK_MODEL_ROOT", "").strip()
    if explicit_root:
        root = Path(explicit_root).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        return root
    if env_root:
        root = Path(env_root).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        return root
    FALLBACK_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    return FALLBACK_MODEL_ROOT


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


@dataclass(frozen=True)
class RecognizerInfo:
    id: str
    label: str
    description: str
    available: bool
    status_note: str = ""
    default_suspect_thr: float = 0.26
    default_high_thr: float = 0.31

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "available": self.available,
            "status_note": self.status_note,
            "default_suspect_thr": self.default_suspect_thr,
            "default_high_thr": self.default_high_thr,
        }


@dataclass
class DetectedFace:
    box: np.ndarray        # shape (4,) float32: [x1, y1, x2, y2]
    score: float           # detection confidence
    kps: np.ndarray        # shape (5, 2) float32: 5 facial landmarks
    emb: np.ndarray        # L2-normalized embedding (or fused feature vector)


def host_name() -> str:
    """畫面上顯示的電腦系統名稱。"""
    system = platform.system()
    return "Mac" if system == "Darwin" else system


class BaseFaceRecognizer(ABC):
    """人臉偵測＋特徵抽取辨識器抽象介面。"""

    info: RecognizerInfo

    def __init__(self, model_root: Path | None = None, prefer_coreml: bool = True):
        self.model_root = resolve_model_root(model_root)
        self.prefer_coreml = prefer_coreml
        self.active_providers: list[str] = []
        self.device_short: str = "CPU"
        self.device_label: str = f"{host_name()} ／ CPU"
        self._loaded = False
        self._lock = threading.Lock()

    @abstractmethod
    def load(self) -> None:
        """載入模型權重並決定實際運算裝置（CoreML / CPU）。"""

    @abstractmethod
    def detect_and_embed(
        self,
        bgr_image: np.ndarray,
        det_size: int = 640,
        det_thresh: float = 0.5,
    ) -> list[DetectedFace]:
        """在單張 BGR 影像上偵測人臉並抽取 L2 正規化特徵。"""

    def build_template(self, embeddings: list[np.ndarray]) -> np.ndarray:
        """將多張參考照特徵合成單一樣板向量。子類（如融合模型）可覆寫此方法。"""
        if not embeddings:
            raise ValueError("沒有可用的人臉特徵，無法建立樣板")
        mean_vec = np.mean(np.stack(embeddings, axis=0), axis=0)
        return l2_normalize(mean_vec)

    def compute_similarity(self, emb: np.ndarray, template: np.ndarray) -> float:
        """計算單臉特徵與樣板的餘弦相似度。子類（如融合模型）可覆寫此方法。"""
        return float(np.dot(emb, template))


class ArcFaceBuffaloLRecognizer(BaseFaceRecognizer):
    """InsightFace buffalo_l（SCRFD det_10g ＋ ArcFace w600k_r50）。"""

    info = RecognizerInfo(
        id="arcface",
        label="ArcFace",
        description="InsightFace buffalo_l（SCRFD 偵測 ＋ ArcFace w600k_r50）",
        available=True,
        status_note="已啟用",
        default_suspect_thr=0.26,
        default_high_thr=0.31,
    )

    def __init__(self, model_root: Path | None = None, prefer_coreml: bool = True):
        super().__init__(model_root=model_root, prefer_coreml=prefer_coreml)
        self._app: Any = None

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            available_ort = ort.get_available_providers()
            provider_candidates: list[list[str]] = []
            if self.prefer_coreml and "CoreMLExecutionProvider" in available_ort:
                provider_candidates.append(["CoreMLExecutionProvider", "CPUExecutionProvider"])
            provider_candidates.append(["CPUExecutionProvider"])

            last_err: Exception | None = None
            app = None
            for providers in provider_candidates:
                try:
                    candidate = FaceAnalysis(
                        name="buffalo_l",
                        root=str(self.model_root),
                        allowed_modules=["detection", "recognition"],
                        providers=providers,
                    )
                    candidate.prepare(ctx_id=0, det_thresh=0.5, det_size=(640, 640))
                    # 簡單暖機確認實際可推論
                    candidate.det_model.detect(
                        np.zeros((320, 320, 3), dtype=np.uint8),
                        input_size=(640, 640),
                    )
                    candidate.models["recognition"].get_feat(
                        np.zeros((112, 112, 3), dtype=np.uint8)
                    )
                    app = candidate
                    break
                except Exception as exc:  # pragma: no cover - fallback to CPU
                    last_err = exc
                    continue

            if app is None:
                raise RuntimeError(f"無法載入 InsightFace buffalo_l 模型：{last_err}")

            self._app = app
            det_p = app.models["detection"].session.get_providers()
            rec_p = app.models["recognition"].session.get_providers()
            self.active_providers = sorted(set(det_p + rec_p))

            host_prefix = host_name()
            if "CoreMLExecutionProvider" in det_p and "CoreMLExecutionProvider" in rec_p:
                self.device_short = "CoreML"
                self.device_label = f"{host_prefix} ／ CoreML"
            elif "CoreMLExecutionProvider" in det_p or "CoreMLExecutionProvider" in rec_p:
                self.device_short = "CoreML + CPU"
                self.device_label = f"{host_prefix} ／ CoreML + CPU"
            else:
                self.device_short = "CPU"
                self.device_label = f"{host_prefix} ／ CPU"

            self._loaded = True

    def detect_and_embed(
        self,
        bgr_image: np.ndarray,
        det_size: int = 640,
        det_thresh: float = 0.5,
    ) -> list[DetectedFace]:
        if not self._loaded:
            self.load()
        from insightface.utils import face_align

        with self._lock:
            boxes, kps = self._app.det_model.detect(
                bgr_image,
                input_size=(det_size, det_size),
                det_thresh=det_thresh,
            )
            if boxes is None or len(boxes) == 0:
                return []
            rec = self._app.models["recognition"]
            results: list[DetectedFace] = []
            for box, pts in zip(boxes, kps if kps is not None else []):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    crop = face_align.norm_crop(bgr_image, landmark=pts, image_size=112)
                feat = rec.get_feat(crop).flatten()
                emb = l2_normalize(feat)
                results.append(
                    DetectedFace(
                        box=box[:4].astype(np.float32),
                        score=float(box[4]),
                        kps=pts.astype(np.float32),
                        emb=emb,
                    )
                )
            return results


RECOGNIZER_REGISTRY: dict[str, type[BaseFaceRecognizer]] = {
    "arcface": ArcFaceBuffaloLRecognizer,
}


def list_recognizers() -> list[dict[str, Any]]:
    return [cls.info.to_dict() for cls in RECOGNIZER_REGISTRY.values()]


def create_recognizer(
    model_id: str = "arcface",
    model_root: Path | None = None,
    prefer_coreml: bool = True,
) -> BaseFaceRecognizer:
    cls = RECOGNIZER_REGISTRY.get(model_id)
    if cls is None:
        raise ValueError(f"不支援的辨識模型：{model_id}")
    if not cls.info.available:
        raise ValueError(f"辨識模型「{cls.info.label}」目前未啟用，請使用 ArcFace。")
    return cls(model_root=model_root, prefer_coreml=prefer_coreml)
