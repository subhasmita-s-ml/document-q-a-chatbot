import time
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

MODEL_NAME = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
MAX_PAGES = 50

st.set_page_config(page_title="Document Q&A", layout="centered")

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .stApp, [data-testid="stHeader"], [data-testid="stBottom"],
    [data-testid="stBottom"] > div {background-color: #FFFFFF !important;}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {background-color: #F3F4F6 !important;}
    .stApp, .stApp p, .stApp label, .stApp span, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {color: #1F2937 !important;}
    h1 {font-size: 1.6rem !important; font-weight: 600 !important;}
    .stButton > button {
        background-color: #1E3A5F !important; border: 1px solid #1E3A5F !important;
        border-radius: 6px !important; width: 100%;
    }
    .stButton > button p, .stButton > button span {color: #FFFFFF !important;}
    .stButton > button:hover {background-color: #16304F !important;}
    [data-baseweb="textarea"], [data-baseweb="base-input"], [data-baseweb="input"] {
        background-color: #FFFFFF !important; border-color: #D1D5DB !important;
    }
    textarea, input {background-color: #FFFFFF !important; color: #1F2937 !important;}
    [data-testid="stFileUploader"] section {background-color: #FFFFFF !important; border: 1px dashed #9CA3AF;}
    [data-testid="stFileUploader"] section * {color: #1F2937 !important;}
    [data-testid="stChatMessage"] {
        background-color: #F9FAFB !important; border: 1px solid #E5E7EB;
        border-radius: 8px; padding: 0.8rem 1rem;
    }
    [data-testid="stChatInput"] {
        background-color: #FFFFFF !important; border: 1px solid #D1D5DB !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Document Q&A")
api_key = None
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Your document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    if api_key is None:
        api_key = st.text_input("Gemini API key", type="password")
    if st.button("Clear chat"):
        st.session_state.messages = []


def make_chunks(pages, chunk_size=800, overlap=150):
    chunks = []
    for p in pages:
        text = " ".join(p["text"].split())
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size]
            if piece.strip():
                chunks.append({"page": p["page"], "text": piece})
            start += chunk_size - overlap
    return chunks


def embed_texts(client, texts, task_type, batch_size=50, pause=1):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend([e.values for e in res.embeddings])
        if pause:
            time.sleep(pause)
    return np.array(vectors)


def normalize(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def process_pdf(file):
    client = genai.Client(api_key=api_key)
    reader = PdfReader(file)
    total = len(reader.pages)
    pages = []
    for i in range(min(total, MAX_PAGES)):
        pages.append({"page": i + 1, "text": reader.pages[i].extract_text() or ""})
    chunks = make_chunks(pages)
    if not chunks:
        return None
    vectors = normalize(
        embed_texts(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    )
    return {"chunks": chunks, "vectors": vectors, "pages": total}


def search(question, top_k=4):
    doc = st.session_state.doc
    client = genai.Client(api_key=api_key)
    q = normalize(embed_texts(client, [question], "RETRIEVAL_QUERY", pause=0))
    scores = doc["vectors"] @ q[0]
    best = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "page": doc["chunks"][i]["page"],
            "text": doc["chunks"][i]["text"],
            "score": float(scores[i]),
        }
        for i in best
    ]


def answer(question):
    hits = search(question)
    context = ""
    for h in hits:
        context += "[Page " + str(h["page"]) + "]\n" + h["text"] + "\n\n"
    prompt = (
        "You answer questions about a document. Use only the excerpts below. "
        "If the answer is not in the excerpts, reply exactly: "
        "'I could not find that in the document.' "
        "Keep the answer short and mention the page numbers you used, like [Page 12].\n\n"
        "EXCERPTS:\n" + context + "QUESTION: " + question
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text, hits
if uploaded is not None and api_key:
    doc_id = uploaded.name + "-" + str(uploaded.size)
    if (
        st.session_state.get("doc_id") != doc_id
        and st.session_state.get("failed_id") != doc_id
    ):
        doc = None
        try:
            with st.spinner("Reading and indexing your document..."):
                doc = process_pdf(uploaded)
        except Exception:
            st.session_state.failed_id = doc_id
            st.error("Could not index the document. Check the API key, or wait a minute and upload the file again.")
        else:
            if doc is None:
                st.session_state.failed_id = doc_id
                st.error("No readable text found. This may be a scanned PDF.")
        if doc is not None:
            st.session_state.doc = doc
            st.session_state.doc_id = doc_id
            st.session_state.doc_name = uploaded.name
            st.session_state.messages = []

if "doc" in st.session_state:
    st.sidebar.markdown(
        "**Loaded:** " + st.session_state.doc_name + "  \n"
        + str(st.session_state.doc["pages"]) + " pages, "
        + str(len(st.session_state.doc["chunks"])) + " chunks"
    )
    if st.session_state.doc["pages"] > MAX_PAGES:
        st.sidebar.caption("Only the first " + str(MAX_PAGES) + " pages are used.")
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("Hello. Upload a PDF in the sidebar, then ask me questions about it. I will answer from the document and show where the answer came from.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown("**Page " + str(s["page"]) + "**")
                    st.caption(s["text"][:300] + "...")
question = st.chat_input("Ask a question about your document")
if question:
    if not api_key:
        st.warning("Add your API key in the sidebar.")
    elif "doc" not in st.session_state:
        st.warning("Upload a PDF in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        try:
            with st.spinner("Searching the document..."):
                reply, hits = answer(question)
            if "could not find" in reply.lower():
                hits = []
        except Exception as e:
            reply = "Error: " + str(e)[:400]
            hits = []
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": hits}
        )
        st.rerun()