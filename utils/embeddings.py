import streamlit as st
from sentence_transformers import SentenceTransformer


# -------------------------------------------------
# Load Embedding Model (Loads Only Once)
# -------------------------------------------------
@st.cache_resource
def load_model():
    """
    Loads the SentenceTransformer model only once.
    Streamlit reuses this model across reruns.
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------------------------------
# Generate Embeddings
# -------------------------------------------------
@st.cache_data
def create_embeddings(chunks):
    """
    Converts a list of text chunks into embeddings.
    """

    # Get cached model
    model = load_model()

    # Generate embeddings
    embeddings = model.encode(chunks)

    return embeddings