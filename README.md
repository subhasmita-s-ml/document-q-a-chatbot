# Document Q&A Chatbot

A chat app which answers questions about a PDF you upload, using only the content of that document, and shows the pages it used as sources.
Built with Python, Streamlit and the Google Gemini API.

[Live demo](https://which-page-says-bot.streamlit.app)

## Screenshot

![Screenshot](q&a_screenshot.png)

## Problem

Long documents such as study guides, reports and papers are slow to search by hand. Asking a chatbot is faster, but a chatbot may invent answers. This project answers from the uploaded document only and shows where each answer came from, so it can be checked.

## How it works (RAG)

Retrieval-Augmented Generation (RAG) finds the relevant passages first and then asks the language model to answer from them.

1. **Read:** the PDF text is extracted page by page, keeping page numbers
2. **Chunk:** each page is cut into pieces of about 800 characters, with a
   150-character overlap so sentences are not lost at the edges
3. **Embed:** each chunk is converted into a vector of 3,072 numbers with the
   Gemini embedding model, so that passages with similar meaning have
   similar vectors
4. **Retrieve:** the question is embedded in the same way, and the 4 chunks
   with the highest cosine similarity are selected (NumPy)
5. **Generate:** the chunks and the question are sent to Gemini, with
   instructions to use only those excerpts, cite page numbers, and say when
   the answer is not in them
6. **Show sources:** the retrieved passages appear under each answer

## Features

- PDF upload and indexing in the browser
- Answers grounded in the document, with page references
- Expandable **Sources** box under each answer
- Refuses to answer when the document does not contain the answer
- Simple chat interface

## Tech stack

Python, Streamlit, Google Gemini API (`google-genai`), pypdf, NumPy

## Security

The API key is stored in Streamlit secrets and is never saved in the code
or in this repository.

## Limitations

- Works only with PDFs that contain real text. Scanned documents need OCR,
  which is not included
- Tables are read as plain text, so answers that depend on table columns
  can be less accurate
- Chunks are cut within a page, so an idea that runs across two pages may be
  split
- Only the first 50 pages of a document are used, to stay within the free API limits
- Depends on a third-party API: free-tier rate limits can slow or block
  answers, and model names are retired from time to time
- Retrieval can return a near-miss passage (for example, a cover page)
  alongside the correct one
- The model can still make mistakes, so check important answers against the
  cited pages
- The index is kept in memory only, and uploading a new file replaces it

## Improvements

- OCR for scanned PDFs
- Chunking by paragraph or heading instead of fixed length
- A vector database (FAISS or Chroma) for long documents
- Combine keyword search with embeddings, and re-rank the results
- Support for several documents, and for Word and text files
- Conversation memory for follow-up questions

## How to run
pip install -r requirements.txt
streamlit run app.py

Add your key in `.streamlit/secrets.toml`:

GEMINI_API_KEY = "your-key-here"

## Files

- `app.py` – the Streamlit app
- `requirements.txt` – libraries needed
- `doc_q&a.ipynb` – step-by-step notebook: reading, chunking, embeddings, search and answers
