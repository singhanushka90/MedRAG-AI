Medical RAG Evaluation System 🏥

An End-to-End Retrieval-Augmented Generation Pipeline for Medical Document Intelligence

A Medical Retrieval-Augmented Generation (RAG) system designed to ingest medical PDF documents, retrieve relevant information using hybrid search, rerank retrieved passages, and generate context-grounded answers using Large Language Models.

The project also integrates an evaluation framework using DeepEval to measure retrieval quality, answer faithfulness, answer relevancy, and hallucination.

Built with Python, LangChain, ChromaDB, Hugging Face, Groq, AWS S3, and Streamlit.

---

🚀 Overview

Medical documents often contain large amounts of structured and unstructured information. Extracting relevant information accurately from these documents can be challenging when relying on traditional keyword search or general-purpose LLMs.

This project implements an end-to-end RAG pipeline that combines dense retrieval, sparse retrieval, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking to improve the relevance of retrieved document context.

The retrieved context is then passed to a Groq-hosted LLM to generate answers grounded in the source documents.

In addition, the system evaluates both retrieval and generation quality through a golden test dataset and DeepEval metrics.

Key Objectives

- Build an end-to-end Medical RAG pipeline.
- Support PDF ingestion from local storage and AWS S3.
- Implement dense and sparse hybrid retrieval.
- Improve retrieval relevance using Reciprocal Rank Fusion.
- Apply Cross-Encoder reranking.
- Generate context-grounded answers using an LLM.
- Evaluate retrieval and generation quality using DeepEval.
- Provide an interactive interface using Streamlit.
- Prevent duplicate document ingestion in ChromaDB.

---

🏗️ System Architecture

flowchart TD
    A[Medical PDF Documents] --> B{Document Source}
    B --> C[Local PDF Upload]
    B --> D[AWS S3]

    C --> E[PDF Text Extraction]
    D --> E

    E --> F[Document Chunking]
    F --> G[BGE Embeddings]
    G --> H[ChromaDB Vector Store]

    I[User Query] --> J[Dense Retrieval]
    I --> K[Sparse Retrieval - BM25]

    H --> J
    J --> L[Reciprocal Rank Fusion]
    K --> L

    L --> M[Cross-Encoder Reranker]
    M --> N[Relevant Context]
    N --> O[Groq LLM]
    O --> P[Grounded Answer]

    Q[Golden Evaluation Dataset] --> R[DeepEval]
    P --> R
    L --> R

RAG Pipeline

1. Document Ingestion: Medical PDF documents are uploaded locally or retrieved from AWS S3.
2. Text Extraction: PyMuPDFLoader extracts text from PDF documents.
3. Chunking: RecursiveCharacterTextSplitter divides extracted text into smaller overlapping chunks.
4. Embedding Generation: BGE generates dense vector representations of document chunks.
5. Vector Storage: Chunks and embeddings are stored in ChromaDB.
6. Hybrid Retrieval: Dense vector search and BM25 sparse retrieval independently retrieve relevant passages.
7. Reciprocal Rank Fusion: RRF combines the rankings from both retrieval methods.
8. Reranking: A Cross-Encoder reranker scores and reorders retrieved passages.
9. Answer Generation: The Groq-hosted LLM generates an answer using the retrieved context.

---

🧰 Tech Stack

Category| Technology
Programming Language| Python 3.11
LLM Framework| LangChain
Embedding Model| BAAI/bge-small-en-v1.5
Reranking Model| BAAI/bge-reranker-base
Vector Database| ChromaDB
Sparse Retrieval| BM25
Hybrid Retrieval| Dense + Sparse + RRF
LLM Provider| Groq
LLM Model| openai/gpt-oss-20b
PDF Processing| PyMuPDF / PyMuPDFLoader
Evaluation| DeepEval
Frontend| Streamlit
Cloud Storage| AWS S3
AWS SDK| Boto3

---

✨ Features

1. PDF Document Ingestion

- Upload PDF documents through the Streamlit interface.
- Extract text using PyMuPDFLoader.
- Split documents into overlapping chunks.
- Maintain document metadata and source information.
- Support document ingestion from AWS S3.
- Prevent duplicate document ingestion using stable document identifiers.

2. BGE Embeddings

Uses the Hugging Face model:

"BAAI/bge-small-en-v1.5"

- Generates 384-dimensional embeddings.
- Uses normalized embeddings.
- Supports semantic similarity search.
- Converts document chunks and user queries into vector representations.

3. Hybrid Retrieval

Combines two retrieval approaches:

Dense Retrieval

- Uses semantic vector similarity.
- Retrieves context based on meaning rather than exact keyword matching.

Sparse Retrieval

- Uses BM25.
- Retrieves documents based on keyword relevance and term frequency.

4. Reciprocal Rank Fusion (RRF)

Combines dense and sparse retrieval rankings.

RRF formula:

[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
]

Where:

- "d" = retrieved document
- "R" = retrieval result lists
- "k" = ranking constant
- "rank" = position of a document in a result list

The implementation uses an RRF constant of 60.

5. Cross-Encoder Reranking

Uses:

"BAAI/bge-reranker-base"

The reranker evaluates the relevance between the user query and retrieved document passages, then reorders them based on relevance scores.

6. LLM-Based Answer Generation

Uses Groq with:

"openai/gpt-oss-20b"

The generation pipeline:

- Uses retrieved document context.
- Answers questions using the supplied context.
- Avoids inventing information.
- States when the requested information is unavailable.
- Avoids providing diagnosis or treatment advice.

7. DeepEval Evaluation Framework

The project evaluates retrieval and generation independently.

Retrieval Metrics

Metric| Purpose
Contextual Recall| Measures whether relevant expected information was retrieved.
Contextual Precision| Measures the relevance of retrieved context.

Generation Metrics

Metric| Purpose
Faithfulness| Checks whether generated answers are supported by retrieved context.
Answer Relevancy| Measures how relevant the answer is to the question.
Hallucination| Evaluates unsupported information in generated answers.

8. Streamlit Dashboard

The application provides:

- Dashboard for evaluation metrics.
- PDF upload and ingestion interface.
- AWS S3 document loading.
- Interactive document question-answering interface.
- Retrieved context inspection.
- Generation and retrieval evaluation results.
- Full evaluation suite execution.

---

📊 Evaluation Results

The evaluation pipeline was tested using a golden dataset containing six synthetic CBC-related test cases.

Retrieval Evaluation

Metric| Average Score
Contextual Recall| 1.00
Contextual Precision| 0.92

Generation Evaluation

Metric| Average Score
Faithfulness| 1.00
Answer Relevancy| 1.00
Hallucination Score| 1.00

Evaluation Dataset

The test dataset includes questions related to:

1. Haemoglobin level.
2. Total WBC count.
3. Platelet count.
4. MCV and MCH values.
5. CBC results below illustrative reference ranges.
6. RBC count.

Note: These results represent LLM-judge evaluation on a small synthetic dataset. They do not establish clinical accuracy, medical reliability, or performance on real-world patient documents.

---

📁 Project Structure

medical-rag-evaluation/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── data/
│   ├── raw/
│   │   └── medical_pdfs/
│   ├── processed/
│   └── temp/
│
├── datasets/
│   └── golden_dataset.json
│
├── chroma_db/
│
├── src/
│   ├── embeddings/
│   │   └── embedding_model.py
│   │
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   ├── text_splitter.py
│   │   └── s3_client.py
│   │
│   ├── retrieval/
│   │   ├── dense_retriever.py
│   │   ├── sparse_retriever.py
│   │   ├── hybrid_retriever.py
│   │   └── vector_store.py
│   │
│   ├── reranking/
│   │   └── reranker.py
│   │
│   ├── generation/
│   │   └── llm_generator.py
│   │
│   └── evaluation/
│       ├── dataset.py
│       ├── groq_judge.py
│       ├── evaluate_retrieval.py
│       ├── evaluate_generation.py
│       └── run_suite.py
│
├── retrieval_evaluation_results.json
└── generation_evaluation_results.json

The structure above describes the main project modules. Generated data, model caches, local databases, and environment files may be excluded from Git.

---

⚙️ Installation and Setup

Prerequisites

- Python 3.11
- Git
- AWS account (for S3 document integration)
- Groq API key
- Internet connection for model downloads and hosted LLM access

1. Clone the Repository

git clone <YOUR_GITHUB_REPOSITORY_URL>

cd medical-rag-evaluation

2. Create a Virtual Environment

Windows:

python -m venv venv

Activate it:

.\venv\Scripts\activate

3. Install Dependencies

pip install -r requirements.txt

4. Configure Environment Variables

Create a ".env" file in the project root.

Add your Groq API key:

GROQ_API_KEY=your_groq_api_key

Configure AWS credentials using your local AWS CLI profile or environment variables.

Never commit API keys, AWS credentials, or other secrets to GitHub.

5. Configure AWS S3

Create or use an existing S3 bucket and configure appropriate IAM permissions.

The application uses Boto3 to access documents stored in S3.

Example S3 object key:

documents/example.pdf

Ensure your AWS region and bucket configuration match the settings in "src/ingestion/s3_client.py".

---

▶️ Running the Application

Option 1: Streamlit Application

Start the interactive application:

streamlit run app.py

Open the local URL displayed in the terminal.

Option 2: Run RAG Through Terminal

python main.py

Enter a question when prompted.

The application will:

1. Retrieve relevant document chunks.
2. Apply reranking.
3. Generate an answer using the Groq LLM.
4. Display the final answer in the terminal.

---

🧪 Running Evaluations

Run Retrieval Evaluation

python -m src.evaluation.evaluate_retrieval

Run Generation Evaluation

python -m src.evaluation.evaluate_generation

Run the Complete Evaluation Suite

python -m src.evaluation.run_suite

The complete evaluation suite executes retrieval evaluation first, followed by generation evaluation.

Previously completed test cases are reused where supported by the evaluation scripts.

Evaluation requires available Groq API quota.

---

🔐 Security and Responsible Use

- Do not upload real patient records or personally identifiable medical information.
- Use synthetic or properly de-identified documents only.
- Keep ".env" and AWS credentials private.
- Follow least-privilege IAM policies for S3 access.
- Avoid committing medical PDFs, credentials, or local database files.
- LLM-generated answers must not be treated as medical advice.
- The project is intended for software development, experimentation, and RAG evaluation.

---

⚠️ Limitations

- Evaluation currently uses a small synthetic golden dataset.
- Retrieval and generation scores depend on the evaluation dataset and LLM judge.
- Cross-Encoder reranking cannot recover information that was not retrieved initially.
- The application currently uses local ChromaDB storage.
- AWS S3 is used for document storage; the complete RAG application is not deployed on AWS infrastructure.
- The project is not clinically validated and is not intended for diagnosis or treatment.

---

🔮 Future Improvements

- Expand the golden evaluation dataset.
- Add more document types, including prescriptions and discharge summaries.
- Improve source-aware retrieval and document isolation.
- Add OCR support for scanned PDFs.
- Implement document versioning and update handling.
- Add metadata-based filtering and advanced retrieval strategies.
- Add experiment tracking and evaluation history.
- Introduce automated regression testing.
- Explore deployment using AWS-managed infrastructure.
- Add authentication and role-based access control.

---

🎯 Learning Outcomes

This project demonstrates practical implementation and integration of:

- Retrieval-Augmented Generation (RAG).
- Dense and sparse information retrieval.
- Embedding models and vector databases.
- Reciprocal Rank Fusion.
- Cross-Encoder reranking.
- LLM-based question answering.
- LLM evaluation using DeepEval.
- Cloud document storage using AWS S3.
- Python backend integration.
- Interactive AI application development using Streamlit.

---

👩‍💻 Author

Anushka Singh

B.Tech – Artificial Intelligence and Data Science

GitHub: "singhanushka90" (https://github.com/singhanushka90)

LinkedIn: "Anushka Singh" (https://www.linkedin.com/in/anushka-singh-5b6874353/)

---

📄 License

Add an appropriate open-source license before distributing this repository publicly.

---

Built as a practical exploration of Hybrid RAG, LLM Evaluation, and Cloud-Based Document Ingestion.