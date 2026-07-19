import streamlit as st
from utils.pdf_loader import extract_text_from_pdf

st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Research Paper Assistant")

st.write("Upload a research paper PDF to begin.")

uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    text = extract_text_from_pdf(uploaded_file)

    st.success("PDF Uploaded Successfully!")

    st.subheader("Extracted Text")

    st.text_area(
        "Paper Content",
        text,
        height=500
    )