from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from gpt4all import GPT4All


def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_db


def load_llm():
    print("Loading local LLM...")
    model = GPT4All("mistral-7b-instruct-v0.1.Q4_0.gguf")
    return model


def run_chatbot():
    print("Loading vector database...")
    vector_db = load_vector_db()

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    model = load_llm()

    print("\nMedical AI Chatbot Ready")
    print("Type 'exit' to stop\n")

    while True:
        query = input("User: ")

        if query.lower() == "exit":
            print("Exiting chatbot...")
            break

        # Step 1: Retrieve relevant documents
        docs = retriever.invoke(query)

        # Step 2: Create context
        context = "\n".join([doc.page_content for doc in docs])

        # Step 3: Extract sources
        sources = [doc.metadata.get("source", "Unknown") for doc in docs]

        # Step 4: Improved prompt
        prompt = f"""
You are a medical assistant AI.

Use ONLY the provided context to answer the question.
If the answer is not in the context, say "I don't know".

Provide a clear, structured, and helpful answer.

Context:
{context}

Question:
{query}

Answer:
"""

        # Step 5: Generate response
        response = model.generate(prompt)

        # Step 6: Print response
        print("\nAI:", response.strip())

        # Step 7: Print sources
        print("\nSources:")
        for src in sources:
            print("-", src)

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    run_chatbot()