# genai_assignment7 — Document QA with Streamlit & LangChain

A conversational question-answering application that lets you upload a PDF or plain-text document and ask questions about its content using OpenAI and LangChain.

## Features

- 📄 Upload **PDF** or **TXT** documents
- 💬 Multi-turn conversational chat with memory
- 🔍 Semantic search via **FAISS** vector store
- ⚡ Powered by **LangChain** + **OpenAI** (`gpt-3.5-turbo`)
- 🖥️ Clean **Streamlit** UI

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/pranitgarje/genai_assignment7.git
cd genai_assignment7
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your OpenAI API key

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
# then edit .env and set OPENAI_API_KEY=sk-...
```

Alternatively you can paste your API key directly in the app sidebar.

## Running the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. Enter your **OpenAI API key** in the sidebar (or set it in `.env`).
2. **Upload** a PDF or TXT file using the sidebar uploader.
3. Wait for the document to be processed (chunked and embedded).
4. **Type a question** in the chat input at the bottom of the page.
5. Receive an AI-generated answer sourced from your document.
6. Continue the conversation — the app remembers previous messages.
7. Use **Clear conversation** to start fresh with the same or a new document.

## Project structure

```
genai_assignment7/
├── app.py            # Streamlit application
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variable template
└── README.md
```