from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingestion.load_documents import load_medical_documents


def split_documents():

    print("Loading documents...")
    documents = load_medical_documents()

    print("Splitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    print("Total chunks created:", len(chunks))

    return chunks


if __name__ == "__main__":
    split_documents()