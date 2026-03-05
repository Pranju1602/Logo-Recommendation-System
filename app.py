import streamlit as st
import os
import tempfile
import numpy as np
import fitz
import io
from PIL import Image
from src.features import svg_to_array, extract_features
from src.index import load_index, find_similar

st.set_page_config(
    page_title="Logo Similarity Finder",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Logo Similarity Finder")
st.markdown("Upload a logo SVG and find the most similar logos from 70,000+ database")

@st.cache_resource
def load_index_cached():
    if not os.path.exists("outputs/index/pca.pkl"):
        return None, None, None
    return load_index()

pca, reduced_features, paths = load_index_cached()

if pca is None:
    st.error("⚠️ Index not built yet! Please run `python setup.py` first.")
    st.stop()

st.success(f"✅ Index loaded! {len(paths):,} logos ready.")

# Sidebar
st.sidebar.header("⚙️ Settings")
top_k = st.sidebar.slider("Number of similar logos", min_value=3, max_value=20, value=6)
show_score = st.sidebar.checkbox("Show similarity score", value=True)

st.markdown("---")
uploaded_file = st.file_uploader("📁 Upload your SVG logo", type=["svg"])

if uploaded_file:
    col1, col2 = st.columns([1, 3])

    with col1:
        st.markdown("### Query Logo")
        svg_bytes = uploaded_file.read()

        # Display SVG as image
        try:
            doc = fitz.open(stream=svg_bytes, filetype="svg")
            page = doc[0]
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csRGB)
            img_data = pix.tobytes("png")
            doc.close()
            st.image(io.BytesIO(img_data), width=200)
        except Exception as e:
            st.error(f"Cannot render SVG: {e}")
            st.stop()

    with col2:
        st.markdown("### Similar Logos")
        with st.spinner("🔍 Finding similar logos..."):
            try:
                # Extract features from uploaded SVG
                doc = fitz.open(stream=svg_bytes, filetype="svg")
                page = doc[0]
                mat = fitz.Matrix(1, 1)
                pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
                img_np_data = pix.tobytes("png")
                doc.close()

                img = Image.open(io.BytesIO(img_np_data)).resize((128,128)).convert("RGB")
                img_np = np.array(img)

                query_feat = extract_features(img_np)
                results = find_similar(query_feat, pca, reduced_features, paths, top_k=top_k)

                # Show results in grid
                cols = st.columns(3)
                for i, (path, score) in enumerate(results):
                    with cols[i % 3]:
                        try:
                            doc = fitz.open(path)
                            page = doc[0]
                            pix = page.get_pixmap(matrix=fitz.Matrix(1,1), colorspace=fitz.csRGB)
                            img_data = pix.tobytes("png")
                            doc.close()
                            st.image(io.BytesIO(img_data))
                            if show_score:
                                st.caption(f"Score: {score:.4f}")
                            st.caption(os.path.basename(path))
                        except:
                            st.warning("Could not load image")

            except Exception as e:
                st.error(f"Error: {e}")