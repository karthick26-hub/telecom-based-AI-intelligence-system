
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# -----------------------------------
# Project Directory
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DOCS_DIR = BASE_DIR / "telecom_docs"


# -----------------------------------
# Knowledge Base Documents
# -----------------------------------

files = [
    "billing_policy.txt",
    "network_policy.txt",
    "broadband_guide.txt",
    "customer_support.txt",
    "cloud_services.txt"
]


# -----------------------------------
# Load Documents
# -----------------------------------

documents = []

for filename in files:

    file_path = DOCS_DIR / filename

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Knowledge base document missing: {file_path}"
        )

    loader = TextLoader(
        str(file_path),
        encoding="utf-8"
    )

    documents.extend(loader.load())


if not documents:
    raise ValueError(
        "No documents were loaded into the RAG knowledge base."
    )


# -----------------------------------
# Split Documents
# -----------------------------------

text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

texts = text_splitter.split_documents(documents)


if not texts:
    raise ValueError(
        "Document splitting produced no text chunks."
    )


# -----------------------------------
# Create Embeddings
# -----------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -----------------------------------
# Create FAISS Vector Database
# -----------------------------------

vectorstore = FAISS.from_documents(
    texts,
    embeddings
)

print("RAG system ready")


# -----------------------------------
# Retrieve Relevant Documents
# -----------------------------------

def retrieve_documents(query):

    if not query or not query.strip():
        return ""

    results = vectorstore.similarity_search(
        query,
        k=2
    )

    retrieved_text = ""

    for result in results:

        retrieved_text += (
            result.page_content + "\n"
        )

    return retrieved_text.strip()


# -----------------------------------
# Test RAG System
# -----------------------------------

if __name__ == "__main__":

    query = "My internet speed is slow"

    result = retrieve_documents(query)

    print("\nUser Query:")
    print(query)

    print("\nRetrieved Documents:")
    print(result)
