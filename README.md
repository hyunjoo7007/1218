# 🐶 견종 분류기

Orange3에서 학습한 로지스틱 회귀 모델로 강아지 사진을 10개 견종으로 분류하는 Streamlit 앱입니다.

## 동작 방식

1. 사진을 299×299 JPEG로 변환합니다.
2. Orange 임베딩 서버(`api.garaza.io`)가 Inception v3로 2048개 특성을 추출합니다.
3. `model/dog_breed_model.npz`의 로지스틱 회귀 가중치로 견종별 확률을 계산합니다.

사진이 외부 서버로 전송되며, 인터넷 연결과 해당 서버가 있어야 동작합니다.

## 실행

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Streamlit Community Cloud 배포

1. 이 폴더의 파일을 GitHub 저장소 최상위에 올립니다.
2. https://share.streamlit.io 에서 저장소를 선택하고 Main file path에 `streamlit_app.py`를 입력합니다.

## 모델 교체

Orange가 설치된 파이썬으로 `python convert_model.py 새모델.pkcls`를 실행합니다.
Inception v3 임베딩으로 학습한 로지스틱 회귀 모델만 지원합니다.

## 정확도

학습 폴더의 967장 중 757장이 중복이어서, 중복을 뺀 210장으로 5겹 교차검증한 정확도는 약 96%입니다.
중복을 포함해 측정하면 같은 사진이 학습과 평가에 함께 들어가 100%로 부풀려집니다.
