from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import UnstructuredXMLLoader


def load_medical_documents():

    print("Starting document loading...")

    loader = DirectoryLoader(
        "data/raw/MedQuAD",
        glob="**/*.xml",
        loader_cls=UnstructuredXMLLoader
    )

    documents = loader.load()

    print("Finished loading documents")
    print("Total documents loaded:", len(documents))

    return documents


if __name__ == "__main__":
    load_medical_documents()