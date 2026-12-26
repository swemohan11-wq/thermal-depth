import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go

from PIL import Image
from transformers import DPTImageProcessor, DPTForDepthEstimation

st.set_page_config(
    page_title="ThermoWound-AI",
    layout="wide"
)

st.title("ThermoWound-AI")
st.subheader("Wound Patch – Relative 3D Depth Visualisation")

st.warning(
    "Research prototype only. This model estimates relative image "
    "geometry, not validated wound depth in millimetres."
)

@st.cache_resource
def load_model():
    name = "Intel/dpt-hybrid-midas"

    processor = DPTImageProcessor.from_pretrained(name)
    model = DPTForDepthEstimation.from_pretrained(name)

    model.eval()
    return processor, model

uploaded = st.file_uploader(
    "Upload a wound patch image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    st.write("### Original wound image")
    st.image(image, use_container_width=True)

    with st.spinner("Estimating relative depth..."):

        processor, model = load_model()

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = model(**inputs)

        prediction = outputs.predicted_depth

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False
        )

        depth = prediction.squeeze().cpu().numpy()

        # Normalise for visualisation only
        depth = np.nan_to_num(depth)

        low = np.percentile(depth, 2)
        high = np.percentile(depth, 98)

        depth = np.clip(depth, low, high)

        depth = (
            (depth - depth.min()) /
            (depth.max() - depth.min() + 1e-8)
        )

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Relative depth map")
        st.image(
            depth,
            clamp=True,
            use_container_width=True
        )

    with col2:
        st.write("### 3D wound surface")

        # Reduce resolution for faster 3D rendering
        step = max(1, min(image.height, image.width) // 100)

        z = depth[::step, ::step]

        y, x = np.mgrid[
            0:z.shape[0],
            0:z.shape[1]
        ]

        fig = go.Figure(
            data=[
                go.Surface(
                    x=x,
                    y=y,
                    z=z,
                    colorscale="Viridis"
                )
            ]
        )

        fig.update_layout(
            scene=dict(
                xaxis_title="Image width",
                yaxis_title="Image height",
                zaxis_title="Relative depth",
                aspectratio=dict(x=1, y=1, z=0.35)
            ),
            height=550,
            margin=dict(l=0, r=0, t=20, b=0)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "The surface is a relative depth visualisation. "
        "It is not a measurement of wound-cavity depth."
    )

else:
    st.info("Upload a wound image to begin.")