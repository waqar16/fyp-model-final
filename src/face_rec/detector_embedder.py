"""Pure ONNX Runtime implementation of InsightFace (SCRFD-10G + ArcFace ResNet50).

Downloads and runs the official InsightFace `buffalo_l` ONNX models without
requiring Cython or C++ build tools on Windows.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import Settings, get_settings
from .index import l2_normalize
from .service import DetectedFace

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)

# Standard 5-point ArcFace reference landmarks for 112x112 aligned faces
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def ensure_buffalo_l_models(model_root: Path, pack_name: str = "buffalo_l") -> tuple[Path, Path]:
    """Ensure SCRFD (`det_10g.onnx`) and ArcFace (`w600k_r50.onnx`) exist locally."""
    pack_dir = model_root / pack_name
    det_path = pack_dir / "det_10g.onnx"
    rec_path = pack_dir / "w600k_r50.onnx"
    if det_path.exists() and rec_path.exists():
        return det_path, rec_path

    pack_dir.mkdir(parents=True, exist_ok=True)
    zip_path = model_root / f"{pack_name}.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(BUFFALO_L_URL, str(zip_path))

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            filename = Path(member).name
            if filename in {"det_10g.onnx", "w600k_r50.onnx"}:
                target = pack_dir / filename
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())

    try:
        zip_path.unlink(missing_ok=True)
    except OSError:
        pass

    if not det_path.exists() or not rec_path.exists():
        raise RuntimeError(
            f"Failed to locate det_10g.onnx and w600k_r50.onnx in {pack_dir}."
        )
    return det_path, rec_path


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1).reshape(-1, 5, 2)


def _nms(dets: np.ndarray, thresh: float = 0.4) -> list[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


def align_face(image_bgr: np.ndarray, landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Align and crop a face to 112x112 using a 5-point similarity transform."""
    src = landmarks.astype(np.float32)
    dst = ARCFACE_DST * (image_size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        # Fallback if landmark estimation fails
        return cv2.resize(image_bgr, (image_size, image_size))
    return cv2.warpAffine(image_bgr, M, (image_size, image_size), borderValue=0.0)


class SCRFDDetector:
    """SCRFD-10G ONNX face + 5-point landmark detector."""

    def __init__(
        self,
        model_path: Path,
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        providers: list[str] | None = None,
    ) -> None:
        self.det_size = det_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

        self.session = ort.InferenceSession(
            str(model_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def detect(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(bboxes, keypoints)` where bboxes is `(N, 5)` and keypoints is `(N, 5, 2)`."""
        input_w, input_h = self.det_size
        im_ratio = float(image_bgr.shape[0]) / float(image_bgr.shape[1])
        model_ratio = float(input_h) / float(input_w)
        if im_ratio > model_ratio:
            new_height = input_h
            new_width = max(1, int(new_height / im_ratio))
        else:
            new_width = input_w
            new_height = max(1, int(new_width * im_ratio))

        det_scale = float(new_height) / float(image_bgr.shape[0])
        resized_img = cv2.resize(image_bgr, (new_width, new_height))
        det_img = np.zeros((input_h, input_w, 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img

        blob = cv2.dnn.blobFromImage(
            det_img,
            scalefactor=1.0 / 128.0,
            size=(input_w, input_h),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        fmc = len(self.strides)
        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []

        for idx, stride in enumerate(self.strides):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = net_outs[idx + fmc * 2].reshape(-1, 10) * stride

            height = input_h // stride
            width = input_w // stride
            key = (height, width, stride)
            if key in self._center_cache:
                anchor_centers = self._center_cache[key]
            else:
                centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(
                    np.float32
                )
                centers = (centers * stride).reshape((-1, 2))
                anchor_centers = np.stack([centers] * self.num_anchors, axis=1).reshape(
                    (-1, 2)
                )
                self._center_cache[key] = anchor_centers

            pos_inds = np.where(scores >= self.det_thresh)[0]
            if pos_inds.size == 0:
                continue

            bboxes = _distance2bbox(anchor_centers, bbox_preds)
            kpss = _distance2kps(anchor_centers, kps_preds)

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            kpss_list.append(kpss[pos_inds])

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        scores_all = np.concatenate(scores_list)
        bboxes_all = np.concatenate(bboxes_list, axis=0) / det_scale
        kpss_all = np.concatenate(kpss_list, axis=0) / det_scale

        pre_det = np.hstack((bboxes_all, scores_all[:, None])).astype(np.float32)
        order = scores_all.argsort()[::-1]
        pre_det = pre_det[order]
        kpss_all = kpss_all[order]

        keep = _nms(pre_det, thresh=self.nms_thresh)
        return pre_det[keep], kpss_all[keep]


class ArcFaceEmbedder:
    """ArcFace ResNet50 (`w600k_r50.onnx`) 512-dim face embedding extractor."""

    def __init__(
        self,
        model_path: Path,
        providers: list[str] | None = None,
    ) -> None:
        self.session = ort.InferenceSession(
            str(model_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def get_embedding(self, aligned_face_bgr: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized 512-d float32 embedding for a 112x112 BGR face."""
        blob = cv2.dnn.blobFromImage(
            aligned_face_bgr,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        raw = self.session.run([self.output_name], {self.input_name: blob})[0][0]
        return l2_normalize(raw.astype(np.float32))


class InsightFaceEngine:
    """End-to-end SCRFD + 5-point alignment + ArcFace ONNX recognition engine."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        det_path, rec_path = ensure_buffalo_l_models(
            self.settings.model_root,
            pack_name=self.settings.model_pack,
        )
        self.detector = SCRFDDetector(
            model_path=det_path,
            det_size=self.settings.det_size,
            det_thresh=self.settings.det_thresh,
            providers=self.settings.providers,
        )
        self.embedder = ArcFaceEmbedder(
            model_path=rec_path,
            providers=self.settings.providers,
        )

    def analyze(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect all faces in `image_bgr`, align each, and compute ArcFace embeddings."""
        bboxes, kpss = self.detector.detect(image_bgr)
        results: list[DetectedFace] = []
        h, w = image_bgr.shape[:2]

        for bbox, kps in zip(bboxes, kpss):
            x1 = float(np.clip(bbox[0], 0.0, w))
            y1 = float(np.clip(bbox[1], 0.0, h))
            x2 = float(np.clip(bbox[2], 0.0, w))
            y2 = float(np.clip(bbox[3], 0.0, h))
            score = float(bbox[4])

            aligned = align_face(image_bgr, kps, image_size=112)
            embedding = self.embedder.get_embedding(aligned)
            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    det_score=score,
                    embedding=embedding,
                )
            )
        return results
