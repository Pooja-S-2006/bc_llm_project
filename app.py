"""
app.py - Breast Cancer Treatment Decision Support Web App

Run locally with:
    streamlit run app.py

This turns the command-line pipeline into a shareable website.
"""

import streamlit as st
import config
from indexing import build_index_from_file
from generate import generate_answer

# ---- Page setup ----
st.set_page_config(
    page_title="Breast Cancer Treatment Assistant",
    page_icon="🎗️",
    layout="centered",
)

st.title("🎗️ Breast Cancer Treatment Decision Support")
st.caption(
    "An AI assistant that answers treatment questions strictly based on a "
    "clinical breast cancer guideline (proof-of-concept, not for real medical use)."
)

st.warning(
    "⚠️ **Disclaimer:** This is an educational proof-of-concept project, not a "
    "certified medical device. It must NOT be used for real patient care or as a "
    "substitute for consulting a qualified doctor or tumor board.",
    icon="⚠️",
)


# ---- Load the index once and cache it (so it doesn't reload on every question) ----
@st.cache_resource
def load_index():
    return build_index_from_file("data/sample_guideline.txt")


# ---- Check API key is set ----
if not config.GEMINI_API_KEY:
    st.error(
        "No Gemini API key found. Set the GEMINI_API_KEY environment variable "
        "before running this app (see README for instructions)."
    )
    st.stop()

with st.spinner("Loading guideline and building search index..."):
    index = load_index()

st.success("Guideline loaded and ready.")

# ---- Question input ----
query = st.text_area(
    "Describe the patient case and ask your question:",
    placeholder=(
        "Example: 45-year-old patient with triple-negative breast cancer, "
        "tumor 3cm, node-negative. Should she receive chemotherapy?"
    ),
    height=100,
)

if st.button("Get Recommendation", type="primary"):
    if not query.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Searching guideline and generating answer..."):
            vector_results = index.vector_search(query, config.TOP_K_VECTOR)
            bm25_results = index.bm25_search(query, config.TOP_K_BM25)

            seen_ids = set()
            merged_chunks = []
            for chunk, score in vector_results + bm25_results:
                if chunk.id not in seen_ids:
                    merged_chunks.append(chunk)
                    seen_ids.add(chunk.id)
            top_chunks = merged_chunks[: config.TOP_K_FINAL]

            answer = generate_answer(query, top_chunks)

        st.subheader("Recommendation")
        st.write(answer)

        with st.expander("📄 View retrieved guideline sections (for transparency)"):
            for c in top_chunks:
                st.markdown(f"**{c.title}**")
                st.write(c.text)
                st.divider()

st.divider()
st.caption(
    "Built as a proof-of-concept inspired by: Griewing et al. (2024), "
    "'Proof-of-concept study of a small language model chatbot for breast "
    "cancer decision support', J Cancer Res Clin Oncol."
)
