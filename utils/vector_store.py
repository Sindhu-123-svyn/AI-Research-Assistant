import faiss
import numpy as np

from utils.embeddings import create_embeddings


def create_vector_store(embeddings):
    """
    Creates a FAISS index using Cosine Similarity.
    """

    # Convert embeddings to float32
    embeddings = np.array(embeddings).astype("float32")

    # Normalize embeddings for Cosine Similarity
    faiss.normalize_L2(embeddings)

    # Get embedding dimension
    dimension = embeddings.shape[1]

    # Create FAISS index using Inner Product
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to the index
    index.add(embeddings)

    return index


def search_similar_chunks(question, index, chunks, k=5):
    """
    Searches the FAISS index and returns the top-k most relevant chunks.
    """

    # Convert question into embedding
    question_embedding = create_embeddings([question])

    # Convert to float32
    question_embedding = np.array(question_embedding).astype("float32")

    # Normalize question embedding
    faiss.normalize_L2(question_embedding)

    # Search the FAISS index
    distances, indices = index.search(question_embedding, k)

    # Retrieve corresponding chunks
    retrieved_chunks = []

    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            retrieved_chunks.append(chunks[idx])

    return retrieved_chunks