from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "artifacts" / "model"

st.set_page_config(
    page_title="Fashion AI | 服装图像分类",
    page_icon="👕",
    layout="centered",
)

LABELS_ZH = [
    "T恤", "裤子", "套衫", "裙子", "外套",
    "凉鞋", "衬衫", "运动鞋", "包", "短靴"
]

@st.cache_resource
def load_model():
    if not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            "找不到模型文件。请确认仓库中存在 artifacts/model/config.json "
            "和 model.safetensors。"
        )
    processor = AutoImageProcessor.from_pretrained(
        str(MODEL_DIR), use_fast=False, local_files_only=True
    )
    model = AutoModelForImageClassification.from_pretrained(
        str(MODEL_DIR), local_files_only=True
    )
    model.eval()
    return processor, model

st.title("👕 Fashion AI：智能服装分类")
st.caption("基于 Fashion-MNIST 微调的 DeiT-Tiny Vision Transformer")
st.write(
    "上传一张服装图片，模型将从 T恤、裤子、套衫、裙子、外套、"
    "凉鞋、衬衫、运动鞋、包和短靴这 10 个类别中给出预测。"
)

uploaded = st.file_uploader(
    "上传图片（PNG / JPG / JPEG）",
    type=["png", "jpg", "jpeg"]
)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="待识别图片", use_container_width=True)

    if st.button("开始识别", type="primary", use_container_width=True):
        with st.spinner("正在加载模型并识别……"):
            try:
                processor, model = load_model()
                inputs = processor(images=image, return_tensors="pt")
                with torch.inference_mode():
                    logits = model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()

                ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
                best_idx, best_prob = ranked[0]
                st.success(f"预测结果：{LABELS_ZH[best_idx]}（{best_prob:.2%}）")

                st.subheader("各类别置信度")
                chart_data = {
                    LABELS_ZH[i]: float(probs[i]) for i in range(len(LABELS_ZH))
                }
                st.bar_chart(chart_data)

                with st.expander("查看前 5 名预测"):
                    for idx, prob in ranked[:5]:
                        st.write(f"{LABELS_ZH[idx]}：{prob:.2%}")

                st.info(
                    "说明：模型训练数据为 28×28 灰度的 Fashion-MNIST。"
                    "对真实生活照片、复杂背景或非服装图片的预测可能不准确。"
                )
            except Exception as exc:
                st.error(f"模型加载或预测失败：{exc}")
else:
    st.info("请先上传一张服装图片。")

with st.expander("实验信息"):
    st.markdown(
        """
        - 数据集：Fashion-MNIST
        - 模型：DeiT-Tiny（Vision Transformer）
        - 微调方式：预训练模型全参数微调
        - 本地独立测试集准确率：92.66%
        - 部署推理设备：CPU（云端免费实例）

        注：92.66% 是本地完整测试集的实验结果，不代表任意互联网图片的识别准确率。
        """
    )
