import streamlit as st

from utils.pdf_loader import extract_text_from_pdf
from utils.chunking import chunk_text
from utils.embeddings import create_embeddings
from utils.vector_store import (
    create_vector_store,
    search_similar_chunks
)
from utils.llm import generate_answer


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📄",
    layout="wide",
)

# ==========================================================
# SESSION STATE
# ==========================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ==========================================================
# TITLE
# ==========================================================

st.title("📄 AI Research Paper Assistant")

st.caption(
    "Upload AI research papers and ask intelligent questions using "
    "Retrieval-Augmented Generation (RAG)."
)

st.divider()

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("📚 AI Research Assistant")

    st.markdown(
        """
Welcome 👋

This application allows you to:

✅ Upload Research Papers

✅ Perform Semantic Search

✅ Ask Questions

✅ Retrieve Relevant Context

✅ Generate AI Answers

---
"""
    )

    st.info(
        """
**Technology Stack**

• Streamlit

• Sentence Transformers

• FAISS

• Groq Llama 3.3

• Retrieval-Augmented Generation
"""
    )

# ==========================================================
# UPLOAD SECTION
# ==========================================================

st.subheader("📄 Upload Research Paper")

st.write(
    "Supported format: **PDF**"
)

uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)

# ==========================================================
# PROCESS PDF
# ==========================================================

if uploaded_file is not None:

    with st.spinner("📖 Extracting text from PDF..."):

        text = extract_text_from_pdf(
            uploaded_file
        )

    with st.spinner("🧩 Splitting document into chunks..."):

        chunks = chunk_text(
            text
        )

    with st.spinner("🧠 Generating embeddings..."):

        embeddings = create_embeddings(
            chunks
        )

    with st.spinner("📚 Creating FAISS Vector Store..."):

        index = create_vector_store(
            embeddings
        )

    st.success("✅ Research paper processed successfully!")

    # ======================================================
    # DASHBOARD
    # ======================================================

    st.divider()

    st.subheader("📊 Document Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "🧩 Chunks",
            len(chunks)
        )

    with col2:

        st.metric(
            "📚 Vectors",
            index.ntotal
        )

    with col3:

        st.metric(
            "🧠 Embedding",
            embeddings.shape[1]
        )

    with col4:

        st.metric(
            "🤖 LLM",
            "Groq"
        )

    st.divider()

    # ======================================================
    # SIDEBAR DOCUMENT INFO
    # ======================================================

    with st.sidebar:

        st.header("📄 Document Information")

        st.write(
            f"**📂 File Name**\n\n{uploaded_file.name}"
        )

        st.write(
            f"**📦 File Size**\n\n{uploaded_file.size/1024:.2f} KB"
        )

        st.write(
            f"**🧩 Total Chunks**\n\n{len(chunks)}"
        )

        st.write(
            "**🧠 Embedding Model**"
        )

        st.success("all-MiniLM-L6-v2")

        st.write(
            "**🤖 LLM Model**"
        )

        st.success("Llama-3.3-70B")

        st.write(
            "**📚 Vector Database**"
        )

        st.success("FAISS")

        st.write(
            f"**📈 Stored Vectors**\n\n{index.ntotal}"
        )

    # ======================================================
    # OPTIONAL DEBUG SECTION
    # ======================================================

    st.subheader("⚙️ Developer Options")

    with st.expander("📜 View Extracted Text"):

        st.text_area(
            "Extracted Text",
            text,
            height=300
        )

    with st.expander("🧩 View Chunks"):

        st.write(
            f"Total Chunks : {len(chunks)}"
        )

        for i, chunk in enumerate(chunks):

            with st.expander(
                f"Chunk {i+1}"
            ):

                st.write(chunk)

    with st.expander("🧠 Embedding Details"):

        st.write(
            f"Embedding Shape : {embeddings.shape}"
        )

        st.write(
            """
First Number → Total Chunks

Second Number → Embedding Dimension
"""
        )

    with st.expander("📚 FAISS Details"):

        st.write(
            f"Total Stored Vectors : {index.ntotal}"
        )

        st.write(
            f"Embedding Dimension : {index.d}"
        )

    st.divider()

    # ======================================================
    # CHAT SECTION
    # ======================================================

    st.subheader("💬 AI Research Chat")

    st.info(
        "Ask anything about the uploaded research paper."
    )


        # ======================================================
    # CHAT INPUT
    # ======================================================

    question = st.chat_input(
        "💭 Ask anything about this research paper..."
    )

    if question:

        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(question)

        # ----------------------------------------------
        # Retrieve relevant chunks
        # ----------------------------------------------

        with st.spinner("🔍 Searching relevant information..."):

            if (
                "summary" in question.lower()
                or "summarize" in question.lower()
                or "overview" in question.lower()
            ):

                retrieved_chunks = chunks[:5]
                similarity_scores = [1.0] * len(retrieved_chunks)

            else:

                retrieved_chunks, similarity_scores = (
                    search_similar_chunks(
                        question,
                        index,
                        chunks
                    )
                )

        context = "\n\n".join(retrieved_chunks)

        # ----------------------------------------------
        # Generate AI Answer
        # ----------------------------------------------

        with st.spinner("🤖 Generating AI Answer..."):

            answer = generate_answer(
                context,
                question
            )

        # ----------------------------------------------
        # Save Chat
        # ----------------------------------------------

        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer,
                "chunks": retrieved_chunks,
                "scores": similarity_scores,
            }
        )

    # ======================================================
    # CLEAR CHAT BUTTON
    # ======================================================

    st.divider()

    col1, col2 = st.columns([8, 1])

    with col2:

        if st.button(
            "🗑️ Clear Chat",
            use_container_width=True
        ):

            st.session_state.chat_history = []

            st.rerun()

    # ======================================================
    # EMPTY CHAT MESSAGE
    # ======================================================

    if len(st.session_state.chat_history) == 0:

        st.info(
            """
### 💬 No conversations yet

Upload a research paper and ask your first question.

Example Questions:

• Summarize this paper

• What is the main contribution?

• Explain the methodology

• What datasets were used?

• What are the limitations?
"""
        )

    # ======================================================
    # CHAT HISTORY
    # ======================================================

    else:

        st.subheader("💬 Conversation")

        # Show latest conversation first
        for chat in reversed(st.session_state.chat_history):

            # ===========================================
            # USER MESSAGE
            # ===========================================

            with st.chat_message("user"):

                st.markdown(chat["question"])

            # ===========================================
            # AI MESSAGE
            # ===========================================

            with st.chat_message("assistant"):

                st.markdown("## 🤖 AI Answer")

                st.success(chat["answer"])

                st.markdown("---")

                st.markdown("## 📚 Sources Used")

                for i, (chunk, score) in enumerate(

                    zip(
                        chat["chunks"],
                        chat["scores"]
                    )

                ):

                    similarity = score * 100

                    with st.container():

                        col1, col2 = st.columns([4, 1])

                        with col1:

                            st.markdown(
                                f"### 📄 Source {i+1}"
                            )

                        with col2:

                            st.metric(
                                "Similarity",
                                f"{similarity:.1f}%"
                            )

                        preview = (
                            chunk[:350] + "..."
                            if len(chunk) > 350
                            else chunk
                        )

                        st.write(preview)

                        st.markdown("---")

    # ======================================================
    # FOOTER
    # ======================================================

    st.divider()

    st.caption(
        "🚀 Built with ❤️ using Streamlit • FAISS • Sentence Transformers • Groq • RAG"
    )