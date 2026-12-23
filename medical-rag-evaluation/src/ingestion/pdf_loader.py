from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw" / "medical_pdfs"


def load_pdf(pdf_path: Path):
    """Load a single PDF and return LangChain Document objects."""
    loader = PyMuPDFLoader(str(pdf_path))
    documents = loader.load()
    for document in documents:
        document.metadata["source"] = pdf_path.name
        document.metadata["document_id"] = pdf_path.stem

    return documents

def load_all_pdfs():
    """Load all PDF files from the medical_pdfs directory."""
    all_documents = []
    pdf_files = list(PDF_DIRECTORY.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {PDF_DIRECTORY}"
        )

    for pdf_path in pdf_files:
        documents = load_pdf(pdf_path)
        all_documents.extend(documents)
        print(
            f"Loaded {pdf_path.name}: "
            f"{len(documents)} pages"
        )
    print(f"\nTotal pages loaded: {len(all_documents)}")

    return all_documents

def load_pdf_from_s3(object_key: str):
    from src.ingestion.s3_client import download_pdf_from_s3

    local_path = download_pdf_from_s3(object_key)

    documents = load_pdf(local_path)

    return documents