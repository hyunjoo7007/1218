"""이미지 -> Inception v3 임베딩(Orange 서버) -> 로지스틱 회귀 예측."""
import io
import uuid
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).parent / "model" / "dog_breed_model.npz"
# Orange3의 Image Embedding 위젯이 사용하는 서버. 학습 때와 같은 임베딩을 얻기 위해 그대로 씁니다.
EMBED_URL = "https://api.garaza.io/image/inception-v3"
IMAGE_SIZE = (299, 299)


class EmbeddingError(RuntimeError):
    """임베딩 서버에서 결과를 받지 못했을 때."""


def load_model(path=MODEL_PATH):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("coef", "intercept", "classes")}


def encode_image(image: Image.Image) -> bytes:
    """Orange와 같은 전처리: RGB 변환, 299x299 LANCZOS 축소, JPEG 인코딩."""
    image = ImageOps.exif_transpose(image)  # 휴대폰 사진의 회전 정보 반영
    if image.mode != "RGB":
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS).save(buffer, format="JPEG")
    return buffer.getvalue()


def embed(jpeg: bytes, retries: int = 3) -> np.ndarray:
    session = uuid.uuid4().hex
    error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                EMBED_URL,
                params={"machine": "streamlit", "session": session, "retry": attempt},
                data=jpeg,
                headers={"Content-Type": "image/jpeg"},
                timeout=60,
            )
            response.raise_for_status()
            vector = np.asarray(response.json()["embedding"], dtype=float).ravel()
            if vector.size != 2048 or not np.isfinite(vector).all():
                raise ValueError("임베딩 형식이 올바르지 않습니다.")
            return vector
        except (requests.RequestException, ValueError, KeyError, TypeError) as ex:
            error = ex
    raise EmbeddingError(str(error)) from error


def predict_proba(model, vector: np.ndarray) -> np.ndarray:
    scores = model["coef"] @ vector + model["intercept"]
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()
