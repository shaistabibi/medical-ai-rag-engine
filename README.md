#  MedAssist AI - RAG Powered Medical Chatbot

An end-to-end **Medical AI Assistant** built using **Retrieval-Augmented Generation (RAG)** with a **local LLM (no API cost)**.  
This system answers medical questions using trusted datasets and provides **source-backed responses**.

---

##  Features

-  Retrieval-Augmented Generation (RAG)
-  Local LLM (GPT4All / Mistral - No API cost)
-  Source citation for transparency
-  ChatGPT-style UI using Streamlit
-  Fast similarity search using FAISS
-  Medical dataset (MedQuAD)

---

##  Tech Stack

- Python
- LangChain
- FAISS (Vector Database)
- GPT4All (Local LLM)
- Streamlit (UI)
- HuggingFace Embeddings

---

##  Project Structure

medical-ai-rag-engine/
│
├── data/ # Raw medical dataset (MedQuAD)
├── src/
│ ├── ingestion/ # Load documents
│ ├── processing/ # Chunking
│ ├── embeddings/ # Vector DB creation
│ ├── chatbot/ # CLI chatbot
│ └── ui/ # Streamlit app
│
├── vectorstore/ # FAISS index (ignored in git)
├── requirements.txt
└── README.md


---

##  Setup Instructions

### 1. Clone Repo
```bash
git clone https://github.com/shaistabibi/medical-ai-rag-chatbot.git
cd medical-ai-rag-chatbot

2. Create Virtual Environment
python -m venv .venv
.venv\Scripts\activate

3. Install Dependencies
pip install -r requirements.txt

▶️ Run the App
streamlit run src/ui/app.py
---

🧠 How It Works

1. Loads medical dataset (MedQuAD)

2. Splits into chunks

3. Converts text → embeddings

4. Stores in FAISS vector DB

5. Retrieves top relevant documents

6. Sends context to Local LLM

7. Generates answer with sources

⚠️ Disclaimer

This AI provides informational responses only.
It is not a substitute for professional medical advice.
---

 Demo

<img width="789" height="347" alt="image" src="https://github.com/user-attachments/assets/84e938d0-2100-47c5-b42e-591c884a93fc" />

---
 Future Improvements

Chat history memory

Better UI/UX

Deployment (Streamlit Cloud / Hugging Face)

Multi-language support

---

 Author
Shaista bibi
Machine Learning Engineer / AI Engineer

⭐ If you like this project, give it a star!

---

