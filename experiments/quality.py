"""Measure apparent age and face similarity with independent ONNX models."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# InsightFace's canonical five landmarks for a 112 × 112 ArcFace crop.
ARCFACE_LANDMARKS = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
], dtype=np.float32)


class QualityMetrics:
    def __init__(self, weights: Path):
        self.detector = cv2.FaceDetectorYN_create(
            str(weights / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
        )
        self.age_model = cv2.dnn.readNetFromONNX(str(weights / "genderage.onnx"))
        self.identity_model = cv2.dnn.readNetFromONNX(str(weights / "w600k_mbf.onnx"))

    def _detect(self, image: Image.Image):
        sample = image.copy()
        sample.thumbnail((640, 640), Image.Resampling.LANCZOS)
        self.detector.setInputSize(sample.size)
        bgr = cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2BGR)
        _, faces = self.detector.detect(bgr)
        face = faces[0] if faces is not None and len(faces) == 1 else None
        return bgr, face

    def _age(self, bgr, face):
        left, top, width, height = face[:4]
        size = 96
        scale = size / (max(width, height) * 1.5)
        offset_x = size / 2 - (left + width / 2) * scale
        offset_y = size / 2 - (top + height / 2) * scale
        affine = np.array([[scale, 0, offset_x], [0, scale, offset_y]])
        crop = cv2.warpAffine(bgr, affine, (size, size))
        # The pinned GenderAge graph already normalizes 0–255 RGB pixels.
        self.age_model.setInput(cv2.dnn.blobFromImage(crop, swapRB=True))
        value = float(self.age_model.forward()[0, 2]) * 100
        return round(value, 2) if np.isfinite(value) else None

    def _embedding(self, bgr, face):
        size = 112
        landmarks = face[4:14].reshape(5, 2)
        affine, _ = cv2.estimateAffinePartial2D(landmarks, ARCFACE_LANDMARKS, method=cv2.LMEDS)
        if affine is None:
            return None
        crop = cv2.warpAffine(bgr, affine, (size, size))
        self.identity_model.setInput(cv2.dnn.blobFromImage(
            crop, 1 / 127.5, (size, size), (127.5, 127.5, 127.5), swapRB=True,
        ))
        features = self.identity_model.forward().flatten()
        norm = np.linalg.norm(features)
        return features / norm if np.isfinite(norm) and norm > 0 else None

    def measure(self, source: Image.Image, results: dict[int, Image.Image]):
        source_bgr, source_face = self._detect(source)
        original = self._embedding(source_bgr, source_face) if source_face is not None else None
        readings = {}
        for age, result in results.items():
            bgr, face = self._detect(result)
            estimated_age = cosine = None
            if face is not None:
                estimated_age = self._age(bgr, face)
                generated = self._embedding(bgr, face)
                if original is not None and generated is not None:
                    cosine = float(np.clip(np.dot(original, generated), -1, 1))
            readings[str(age)] = {"estimated_age": estimated_age, "cosine": cosine}
        return source_face is not None, readings
