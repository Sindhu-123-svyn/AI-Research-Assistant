import streamlit as st

from utils.pdf_loader import extract_text_from_pdf
from utils.chunking import chunk_text
from utils.embeddings import create_embeddings
from utils.vector_store import create_vector_store, search_similar_chunks
from utils.llm import generate_answer

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📄",
    layout="wide"
)

# -----------------------------
# Chat History Initialization
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------
# Title
# -----------------------------
st.title("📄 AI Research Paper Assistant")

st.write("Upload a research paper PDF to begin.")

# -----------------------------
# Upload PDF
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)

# -----------------------------
# Process PDF
# -----------------------------
if uploaded_file is not None:

    # Extract text
    text = extract_text_from_pdf(uploaded_file)

    st.success("✅ PDF Uploaded Successfully!")

    # -----------------------------
    # Document Information
    # -----------------------------
    st.subheader("📄 Document Information")

    st.write(f"**File Name:** {uploaded_file.name}")
    st.write(f"**File Size:** {uploaded_file.size / 1024:.2f} KB")

    # -----------------------------
    # Extracted Text
    # -----------------------------
    st.subheader("📜 Extracted Text")

    st.text_area(
        "Paper Content",
        text,
        height=300
    )

    # -----------------------------
    # Chunking
    # -----------------------------
    chunks = chunk_text(text)

    st.subheader("🧩 Chunk Information")
    st.write(f"**Total Chunks Created:** {len(chunks)}")

    for i, chunk in enumerate(chunks):
        with st.expander(f"Chunk {i+1}"):
            st.write(chunk)

    # -----------------------------
    # Generate Embeddings
    # -----------------------------
    embeddings = create_embeddings(chunks)

    st.subheader("🧠 Embedding Information")

    st.write(f"**Embedding Shape:** {embeddings.shape}")

    st.write("""
**Explanation**

- First number = Number of chunks
- Second number = Embedding Dimension
""")

    st.subheader("🔢 First Chunk Embedding")

    st.write(embeddings[0])

    st.success("✅ Embeddings Generated Successfully!")

    # -----------------------------
    # Create FAISS Vector Store
    # -----------------------------
    index = create_vector_store(embeddings)

    st.subheader("📚 Vector Store Information")

    st.write(f"**Total Vectors Stored:** {index.ntotal}")
    st.write(f"**Embedding Dimension:** {index.d}")

    st.success("✅ FAISS Vector Store Created Successfully!")

    # =====================================================
    # ASK QUESTION
    # =====================================================

    st.divider()

    st.header("💬 Ask Questions About Your Research Paper")

    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):

        if question.strip() == "":
            st.warning("⚠️ Please enter a question.")

        else:

            with st.spinner("Searching the research paper..."):

                # For summary questions
                if (
                    "summary" in question.lower()
                    or "summarize" in question.lower()
                    or "overview" in question.lower()
                ):
                    retrieved_chunks = chunks[:5]

                    similarity_scores = [1.0] * len(retrieved_chunks)

                else:
                    retrieved_chunks, similarity_scores = search_similar_chunks(
                        question,
                        index,
                        chunks)

                # Combine retrieved chunks
                context = "\n\n".join(retrieved_chunks)

                # Generate answer
                answer = generate_answer(
                    context,
                    question
                )

                # Save chat history
                st.session_state.chat_history.append(
                    {
                        "question": question,
                        "answer": answer,
                        "chunks": retrieved_chunks,
                        "scores": similarity_scores
                    }
                )

    # =====================================================
    # DISPLAY CHAT HISTORY
    # =====================================================

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()
    if len(st.session_state.chat_history) > 0:

        st.divider()
        st.header("💬 Chat History")

        for chat in st.session_state.chat_history:

            with st.chat_message("user"):
                st.write(chat["question"])

            with st.chat_message("assistant"):

                st.markdown(chat["answer"])

                with st.expander("📚 View Retrieved Chunks"):

                    for i, (chunk, score) in enumerate(
                        zip(chat["chunks"], chat["scores"])
                        ):
                        st.markdown(f"### 📄 Chunk {i+1}")
                        # Display similarity as percentage
                        st.metric(
                            label="🎯 Similarity",
                            value=f"{score * 100:.1f}%")
                        st.write(chunk)
                        st.markdown("---")