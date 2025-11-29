import streamlit as st
from PIL import Image
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Gradient-Based Image Generation & Adversarial Attacks using Qwen3-VL",
    layout="wide",
)

st.title("Gradient-Based Image Generation & Adversarial Attacks using Qwen3-VL")
# st.markdown("Upload images below — each column uses the same Qwen3-VL model for inference.")

# -------------------------------------------------
# Load model (cached so it's loaded once)
# -------------------------------------------------
@st.cache_resource
def load_model():
    model_name = "Qwen/Qwen3-VL-2B-Instruct"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor

model, processor = load_model()


# -------------------------------------------------
# Function to run Qwen3-VL inference
# -------------------------------------------------
def run_inference(image: Image.Image):
    prompt = "What animal is in this image? Answer with one word."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    generated_ids = model.generate(**inputs, max_new_tokens=32)

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text[0]


# -------------------------------------------------
# 3 Columns for uploading and inference
# -------------------------------------------------
col1, col2, col3 = st.columns(3)
columns = [col1, col2, col3]

for idx, col in enumerate(columns, start=1):
    with col:
        # st.subheader(f"Image {idx}")
        uploaded = st.file_uploader(
            f"Upload Image {idx}",
            type=["png", "jpg", "jpeg"],
            key=f"u{idx}"
        )

        if uploaded:
            img = Image.open(uploaded).convert("RGB")

            # FIXED: Removed deprecated `use_column_width`
            st.image(img, caption=f"Input Image {idx}", use_container_width=True)

            with st.spinner("Running Qwen3-VL…"):
                output = run_inference(img)

            st.markdown("###### This is a")
            st.success(output)
