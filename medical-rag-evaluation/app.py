import sys
import json
import subprocess
from pathlib import Path
from src.ingestion.text_splitter import split_documents
from src.retrieval.vector_store import add_chunks_to_vector_store
import streamlit as st

# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw" / "medical_pdfs"
RESULT_PATH = PROJECT_ROOT / "generation_evaluation_results.json"

PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. BACKEND IMPORTS
# --------------------------------------------------

from src.ingestion.pdf_loader import load_pdf, load_pdf_from_s3
from src.ingestion.text_splitter import split_documents
from src.retrieval.vector_store import load_vector_store
from src.retrieval.hybrid_retriever import retrieve_hybrid_documents
from src.reranking.reranker import rerank_documents
from src.generation.llm_generator import generate_answer


# --------------------------------------------------
# 3. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 4. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #162447, #1f4068);
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 5px;
    }

    .hero p {
        color: #d6e4f0;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background-color: #1b263b;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #34445f;
    }

    .stButton button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = set()

if "last_retrieved_docs" not in st.session_state:
    st.session_state.last_retrieved_docs = []


# --------------------------------------------------
# 6. HELPER FUNCTIONS
# --------------------------------------------------
def ingest_documents(documents):

    # Step 1: Check extracted documents
    if not documents:
        raise ValueError("No document content was extracted.")

    # Step 2: Split documents into chunks
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were created from the PDF.")

    # Step 3: Verify document IDs
    for chunk in chunks:
        if not chunk.metadata.get("document_id"):
            raise ValueError(
                "Document ID missing. Cannot create stable chunk IDs."
            )

    # Step 4: Store chunks and get actual added count
    added_chunks = add_chunks_to_vector_store(chunks)

    # Step 5: Return actual added chunks
    return added_chunks


def read_generation_results():

    if not RESULT_PATH.exists():
        return []

    try:
        with open(RESULT_PATH, "r", encoding="utf-8") as file:
            results = json.load(file)

        return results if isinstance(results, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def read_retrieval_results():

    retrieval_path = (
        PROJECT_ROOT / "retrieval_evaluation_results.json"
    )

    if not retrieval_path.exists():
        return {}

    try:
        with open(retrieval_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


def calculate_average(results, metric_name):

    scores = [
        item[metric_name]
        for item in results
        if isinstance(item.get(metric_name), (int, float))
    ]

    if not scores:
        return "—"

    return f"{sum(scores) / len(scores):.2f}"


# --------------------------------------------------
# 7. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🩺 Medical RAG")

    st.caption("Document Intelligence System")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choose a section",
        [
            "Dashboard",
            "Upload Documents",
            "Ask Medical Document",
            "Evaluation"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### RAG Pipeline")

    st.success("BGE Embeddings")
    st.success("ChromaDB")
    st.success("Dense + BM25 Retrieval")
    st.success("RRF + Reranking")
    st.success("Groq LLM")

    st.divider()

    st.caption("Medical RAG Evaluation Project")


# --------------------------------------------------
# 8. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🩺 Medical RAG Assistant</h1>
        <p>
            Intelligent medical document question answering
            and RAG evaluation platform.
        </p>
    </div>
    """, unsafe_allow_html=True)

    results = read_generation_results()
    st.write("Project Root:", PROJECT_ROOT)
    st.write("JSON FILE PATH:",RESULT_PATH)
    st.write("JSON FILE EXISTS:",RESULT_PATH.exists())

    st.subheader("📊 Generation Evaluation Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Faithfulness",
            calculate_average(results, "faithfulness")
        )

    with col2:
        st.metric(
            "Answer Relevancy",
            calculate_average(results, "answer_relevancy")
        )

    with col3:
        st.metric(
            "Hallucination Score",
            calculate_average(results, "hallucination")
        )

    with col4:
        st.metric(
            "Completed Cases",
            len(results)
        )

    st.caption(
        "Scores are calculated from the saved generation evaluation results."
    )

    st.divider()

    st.subheader("⚙️ RAG Architecture")

    col1, col2 = st.columns(2)

    with col1:
        st.info("📄 Document Loading → Chunking → BGE Embeddings")

    with col2:
        st.info("🔎 Dense + BM25 → RRF → BGE Reranker")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🤖 Groq LLM → Context-based Answer")

    with col2:
        st.info("📈 DeepEval → RAG Performance Evaluation")

    st.divider()

    st.subheader("🚀 Get Started")

    st.write(
        "Upload a synthetic medical PDF or ask questions "
        "about documents already stored in ChromaDB."
    )


# --------------------------------------------------
# 9. DOCUMENT UPLOAD
# --------------------------------------------------

elif page == "Upload Documents":

    st.title("📄 Upload Medical Documents")

    st.write(
        "Upload a synthetic or de-identified medical PDF "
        "to add it to your RAG knowledge base."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    # ----------------------------------------------
    # LOCAL PDF UPLOAD
    # ----------------------------------------------

    if uploaded_file is not None:

        st.info(f"Selected file: {uploaded_file.name}")

        if st.button(
            "Process and Add to Knowledge Base",
            type="primary"
        ):

            if uploaded_file.name in st.session_state.ingested_files:

                st.warning(
                    "This file has already been processed in this session."
                )

            else:

                try:
                    with st.spinner(
                        "Processing PDF and creating embeddings..."
                    ):

                        file_path = PDF_DIRECTORY / uploaded_file.name

                        with open(file_path, "wb") as file:
                            file.write(uploaded_file.getbuffer())

                        documents = load_pdf(file_path)

                        chunk_count = ingest_documents(documents)

                        st.session_state.ingested_files.add(
                            uploaded_file.name
                        )

                    if chunk_count > 0:

                        st.success(
                            "Document successfully added to ChromaDB!"
                        )

                        st.metric(
                            "New Chunks Added",
                            chunk_count
                        )

                    else:

                        st.info(
                            "This document already exists in ChromaDB. "
                            "No duplicate chunks were added."
                        )

                    st.write("Document:", uploaded_file.name)

                except Exception as error:

                    st.error(
                        f"Document processing failed: {error}"
                    )

    st.divider()

    # ----------------------------------------------
    # AWS S3 DOCUMENT UPLOAD
    # ----------------------------------------------

    st.subheader("☁️ Load a Document from AWS S3")

    st.caption(
        "Enter the S3 object key, for example: "
        "documents/niramaya_digital_test.pdf"
    )

    s3_key = st.text_input(
        "S3 Object Key",
        placeholder="documents/example.pdf"
    )

    if st.button("Load from S3"):

        if not s3_key.strip():

            st.warning(
                "Please enter an S3 object key."
            )

        else:

            try:
                with st.spinner(
                    "Downloading and processing from S3..."
                ):

                    documents = load_pdf_from_s3(
                        s3_key.strip()
                    )

                    chunk_count = ingest_documents(documents)

                if chunk_count > 0:

                    st.success(
                        "S3 document successfully added to ChromaDB!"
                    )

                    st.metric(
                        "New Chunks Added",
                        chunk_count
                    )

                else:

                    st.info(
                        "This S3 document already exists in ChromaDB. "
                        "No duplicate chunks were added."
                    )

            except Exception as error:

                st.error(
                    f"S3 processing failed: {error}"
                )


# --------------------------------------------------
# 10. ASK MEDICAL DOCUMENT
# --------------------------------------------------

elif page == "Ask Medical Document":

    st.title("💬 Ask Your Medical Document")

    st.write(
        "Ask questions about the documents stored in your "
        "Medical RAG knowledge base."
    )

    known_sources = [
        "synthetic_cbc_medical_report.pdf",
        "niramaya_digital_test.pdf"
    ]

    local_sources = [
        file.name for file in PDF_DIRECTORY.glob("*.pdf")
    ]

    sources = list(dict.fromkeys(known_sources + local_sources))

    source_options = ["All Documents"] + sources

    selected_source = st.selectbox(
        "Choose document source",
        source_options
    )

    source_filter = (
        None if selected_source == "All Documents"
        else selected_source
    )

    st.divider()

    # Display chat history.

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    query = st.chat_input(
        "Ask a question about your medical document..."
    )

    if query:

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            try:

                with st.spinner("Searching documents and generating answer..."):

                    # Step 1: Hybrid Retrieval
                    retrieved_docs = retrieve_hybrid_documents(
                        query,
                        top_k=5,
                        source=source_filter
                    )

                    if not retrieved_docs:

                        answer = (
                            "I could not find relevant information "
                            "in the selected documents."
                        )

                    else:

                        # Step 2: Reranking
                        reranked_docs = rerank_documents(
                            query,
                            retrieved_docs,
                            top_k=3
                        )

                        # Step 3: LLM Answer Generation
                        answer = generate_answer(
                            query,
                            reranked_docs
                        )

                        st.session_state.last_retrieved_docs = (
                            reranked_docs
                        )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

                if st.session_state.last_retrieved_docs:

                    with st.expander("🔍 View Retrieved Context"):

                        for index, document in enumerate(
                            st.session_state.last_retrieved_docs,
                            start=1
                        ):

                            st.markdown(f"**Retrieved Chunk {index}**")

                            st.write(document["content"])

                            st.caption(
                                f"Source: "
                                f"{document.get('metadata', {}).get('source', 'Unknown')}"
                            )

                            st.divider()

            except Exception as error:

                error_message = f"Something went wrong: {error}"

                st.error(error_message)


# --------------------------------------------------
# 11. EVALUATION
# --------------------------------------------------

elif page == "Evaluation":

    st.title("📈 RAG Evaluation Dashboard")

    st.write(
        "Evaluate retrieval quality and answer generation "
        "using your existing DeepEval evaluation suite."
    )

    # ----------------------------------------------
    # 1. Load Generation Results
    # ----------------------------------------------

    results = read_generation_results()

    # ----------------------------------------------
    # 2. Load Retrieval Results
    # ----------------------------------------------

    retrieval_data = read_retrieval_results()

    retrieval_summary = retrieval_data.get(
        "summary", {}
    )

    retrieval_cases = retrieval_data.get(
        "test_cases", []
    )

    # ----------------------------------------------
    # 3. Generation Metrics
    # ----------------------------------------------

    st.subheader("Generation Metrics")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Faithfulness",
            calculate_average(results, "faithfulness")
        )

    with col2:

        st.metric(
            "Answer Relevancy",
            calculate_average(results, "answer_relevancy")
        )

    with col3:

        st.metric(
            "Hallucination Score",
            calculate_average(results, "hallucination")
        )

    st.caption(
        f"{len(results)} saved generation evaluation cases."
    )

    st.divider()

    # ----------------------------------------------
    # 4. Retrieval Metrics
    # ----------------------------------------------

    st.subheader("Retrieval Metrics")

    col1, col2 = st.columns(2)

    with col1:

        recall = retrieval_summary.get(
            "average_contextual_recall"
        )

        st.metric(
            "Contextual Recall",
            f"{recall:.2f}" if recall is not None else "N/A"
        )

    with col2:

        precision = retrieval_summary.get(
            "average_contextual_precision"
        )

        st.metric(
            "Contextual Precision",
            f"{precision:.2f}" if precision is not None else "N/A"
        )

    st.caption(
        f"{len(retrieval_cases)} saved retrieval evaluation cases."
    )

    st.divider()

    # ----------------------------------------------
    # 5. Run Evaluation Suite
    # ----------------------------------------------

    st.subheader("Run Evaluation Suite")

    st.warning(
        "This runs the existing retrieval and generation evaluation scripts. "
        "Generation evaluation requires available Groq API quota."
    )

    if st.button(
        "▶ Run Full Evaluation",
        type="primary"
    ):

        try:

            with st.spinner(
                "Running retrieval and generation evaluation..."
            ):

                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.evaluation.run_suite"
                    ],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=1800
                )

            st.subheader("Evaluation Output")

            if process.stdout:

                st.code(process.stdout)

            if process.stderr:

                with st.expander("Warnings and Error Logs"):

                    st.code(process.stderr)

            if process.returncode == 0:

                st.success(
                    "Evaluation suite finished."
                )

            else:

                st.warning(
                    "Evaluation suite did not complete successfully. "
                    "Check the output above, including any API quota errors."
                )

            st.rerun()

        except subprocess.TimeoutExpired:

            st.error(
                "Evaluation timed out."
            )

        except Exception as error:

            st.error(
                f"Evaluation failed: {error}"
            )

    st.divider()

    # ----------------------------------------------
    # 6. Generation Test Case Results
    # ----------------------------------------------

    st.subheader("Generation Test Case Results")

    if results:

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No saved generation results found yet."
        )

    st.divider()

    # ----------------------------------------------
    # 7. Retrieval Test Case Results
    # ----------------------------------------------

    st.subheader("Retrieval Test Case Results")

    if retrieval_cases:

        st.dataframe(
            retrieval_cases,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No saved retrieval results found yet. "
            "Run retrieval evaluation when Groq quota is available."
        )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Medical RAG Evaluation | Built with Streamlit, "
    "LangChain, ChromaDB, BGE, Groq and DeepEval."
)

st.caption(
    "For software development and synthetic/de-identified documents only. "
    "Not intended for clinical diagnosis or treatment."
)