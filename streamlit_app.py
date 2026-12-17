import streamlit as st
from PIL import Image

from predictor import EmbeddingError, embed, encode_image, load_model, predict_proba

KOREAN = {
    "Beagle": "비글",
    "Boxer": "복서",
    "Bulldog": "불도그",
    "Dachshund": "닥스훈트",
    "German_Shepherd": "저먼 셰퍼드",
    "Golden_Retriever": "골든 리트리버",
    "Labrador_Retriever": "래브라도 리트리버",
    "Poodle": "푸들",
    "Rottweiler": "로트와일러",
    "Yorkshire_Terrier": "요크셔 테리어",
}
LOW_CONFIDENCE = 0.6

st.set_page_config(page_title="견종 분류기", page_icon="🐶")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data(show_spinner=False, max_entries=100, ttl=3600)
def get_embedding(jpeg: bytes):
    return embed(jpeg)


def label(name: str) -> str:
    return KOREAN.get(name, name.replace("_", " "))


model = get_model()
classes = [str(c) for c in model["classes"]]

st.title("🐶 견종 분류기")
st.write("강아지 사진을 올리면 AI가 10개 견종 중 무엇에 가장 가까운지 알려 줍니다.")

with st.expander("분류할 수 있는 견종"):
    st.write(", ".join(label(c) for c in classes))

source = st.radio("사진 가져오기", ["파일 올리기", "카메라로 찍기"], horizontal=True)
if source == "파일 올리기":
    file = st.file_uploader("강아지 사진", type=["jpg", "jpeg", "png", "webp", "bmp"])
else:
    file = st.camera_input("강아지 사진")
st.caption(
    "사진은 분석을 위해 299×299 크기로 줄여 Orange 임베딩 서버(api.garaza.io)로 전송됩니다. "
    "얼굴이나 개인정보가 담긴 사진은 올리지 마세요."
)

if file is None:
    st.stop()

try:
    image = Image.open(file)
    jpeg = encode_image(image)
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("이미지를 읽을 수 없습니다. 다른 사진으로 시도해 주세요.")
    st.stop()

try:
    with st.spinner("사진을 분석하고 있습니다..."):
        probabilities = predict_proba(model, get_embedding(jpeg))
except EmbeddingError:
    st.error("이미지 분석 서버에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요.")
    if st.button("다시 시도"):
        st.rerun()
    st.stop()

result = sorted(
    zip((label(c) for c in classes), map(float, probabilities)),
    key=lambda row: row[1],
    reverse=True,
)
best_name, best_prob = result[0]

left, right = st.columns(2)
left.image(file, width="stretch")
with right:
    st.metric("예측 견종", best_name, f"확률 {best_prob:.1%}", delta_color="off", delta_arrow="off")
    if best_prob < LOW_CONFIDENCE:
        st.warning("확신이 낮은 결과입니다. 강아지가 크게 나온 사진으로 다시 시도해 보세요.")

st.subheader("견종별 확률")
for name, prob in result:
    st.progress(prob, text=f"{name} · {prob:.1%}")
st.caption("목록에 없는 견종이나 강아지가 아닌 사진도 10개 견종 중 하나로 분류됩니다.")
