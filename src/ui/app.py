import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from gpt4all import GPT4All

@st.cache_resource
def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )
@st.cache_resource
def load_llm():
    return GPT4All("mistral-7b-instruct-v0.1.Q4_0.gguf")


# UI setup
st.set_page_config(page_title="Medical AI Chatbot", layout="wide")
st.title("🧠 MedAssist AI - RAG Powered Medical Chatbot")

# Load models
vector_db = load_vector_db()
retriever = vector_db.as_retriever(search_kwargs={"k": 3})
model = load_llm()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    
# Display chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
# User input
if prompt := st.chat_input("Ask a medical question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs = retriever.invoke(prompt)
            context = "\n".join([doc.page_content for doc in docs])
            sources = [doc.metadata.get("source", "Unknown") for doc in docs]
            full_prompt = f"""
You are a medical assistant AI.
Use ONLY the provided context.
If not found, say "I don't know".

Context:
{context}

Question:
{prompt}

Answer:
"""

            response = model.generate(full_prompt)
            answer = response.strip()
            st.markdown(answer)
            # Show sources
            with st.expander("📚 Sources"):
                for src in sources:
                    st.write(f"- {src}")
    # Save AI message
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.warning("⚠️ This AI provides informational responses only. Consult a doctor for medical advice.")
    