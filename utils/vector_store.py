import streamlit as st
import faiss
import numpy as np

from utils.embeddings import create_embeddings


# -------------------------------------------------
# Create FAISS Vector Store (Cached)
# -------------------------------------------------
@st.cache_resource
def create_vector_store(embeddings):
    """
    Creates a FAISS index using Cosine Similarity.
    This function is cached so that the FAISS index
    is created only once for the same embeddings.
    """

    # Convert embeddings to float32
    embeddings = np.array(embeddings).astype("float32")

    # Normalize embeddings for Cosine Similarity
    faiss.normalize_L2(embeddings)

    # Get embedding dimension
    dimension = embeddings.shape[1]

    # Create FAISS Index (Inner Product = Cosine Similarity after normalization)
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to the index
    index.add(embeddings)

    return index


def search_similar_chunks(question, index, chunks, k=5):
    """
    Searches the FAISS index and returns the top-k
    most relevant chunks along with their similarity scores.
    """

    # Convert question into embedding
    question_embedding = create_embeddings([question])

    # Convert to float32
    question_embedding = np.array(question_embedding).astype("float32")

    # Normalize question embedding
    faiss.normalize_L2(question_embedding)

    # Search the FAISS index
    distances, indices = index.search(question_embedding, k)

    retrieved_chunks = []
    similarity_scores = []

    for score, idx in zip(distances[0], indices[0]):

        if 0 <= idx < len(chunks):

            retrieved_chunks.append(chunks[idx])

            similarity_scores.append(float(score))

    return retrieved_chunks, similarity_scores