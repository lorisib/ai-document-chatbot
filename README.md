# AI Document Chatbot (RAG)

A Python command-line chatbot that answers questions only from a provided PDF or TXT document using a Retrieval-Augmented Generation (RAG) pipeline.

## Features

- Load PDF or TXT documents
- Document chunking
- Semantic retrieval using embeddings
- Answers only from the uploaded document
- Coverage assessment (Yes / Partial / No)
- Exam question generation
- CSV logging
- Gemini API integration

## Technologies

- Python
- Google Gemini API
- pdfplumber
- python-dotenv

## Installation

```bash
git clone https://github.com/yourusername/ai-document-chatbot.git

cd ai-document-chatbot

pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=YOUR_API_KEY
```

Run:

```bash
python chatbot.py document.pdf
```

## Example

```
Question:
What is Retrieval-Augmented Generation?

Coverage: Yes

Answer:
...
```

## Future Improvements

- FAISS / ChromaDB
- MCP integration
- Streamlit UI
- OCR support
- Quizizz/Kahoot integration