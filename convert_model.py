"""Orange3 모델(.pkcls)에서 예측에 필요한 가중치만 꺼내 model/dog_breed_model.npz로 저장합니다.

모델을 다시 학습했을 때만 실행하면 됩니다. Orange가 설치된 파이썬으로 실행하세요.
    python convert_model.py 모델파일.pkcls
"""
import pickle
import sys
from pathlib import Path

import numpy as np

with open(sys.argv[1], "rb") as f:
    model = pickle.load(f)

skl = model.skl_model
names = [a.name for a in model.domain.attributes]
if names != [f"n{i}" for i in range(2048)]:
    raise SystemExit("Inception v3 이미지 임베딩(n0~n2047)으로 학습한 모델이 아닙니다.")
if type(skl).__name__ != "LogisticRegression" or len(skl.classes_) < 3:
    raise SystemExit("클래스가 3개 이상인 로지스틱 회귀 모델만 변환할 수 있습니다.")

values = model.domain.class_var.values
out = Path(__file__).parent / "model" / "dog_breed_model.npz"
np.savez_compressed(
    out,
    coef=skl.coef_,
    intercept=skl.intercept_,
    classes=np.array([values[int(c)] for c in skl.classes_]),
)
print(f"저장 완료: {out} ({len(skl.classes_)}개 클래스)")
