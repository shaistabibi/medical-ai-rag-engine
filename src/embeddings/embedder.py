from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.processing.chunk_documents import split_documents


def create_vector_database():

    print("Loading chunks...")
    chunks = split_documents()

    print("Creating embeddings model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Creating FAISS vector database...")

    vector_db = FAISS.from_documents(chunks, embeddings)

    vector_db.save_local("vectorstore")

    print("Vector database created successfully!")


if __name__ == "__main__":
    create_vector_database()