import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
import tempfile
import os

load_dotenv()

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

# ─── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background: #0d0d0d; }
[data-testid="stSidebar"] {
    background: #111111;
    border-right: 1px solid #FF6B35;
}
.header-card {
    background: linear-gradient(135deg, #FF6B35 0%, #FF4500 100%);
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 8px 32px rgba(255, 107, 53, 0.3);
}
.header-card h1 { color: white; font-size: 2rem; font-weight: 700; margin: 0; }
.header-card p { color: rgba(255,255,255,0.85); margin: 8px 0 0 0; font-size: 1rem; }
.user-msg {
    background: linear-gradient(135deg, #FF6B35, #FF4500);
    color: white;
    padding: 15px 20px;
    border-radius: 18px 18px 5px 18px;
    margin: 10px 0;
    margin-left: 80px;
    box-shadow: 0 4px 15px rgba(255, 107, 53, 0.3);
    font-size: 0.95rem;
    line-height: 1.5;
}
.ai-msg {
    background: #1a1a1a;
    color: #f0f0f0;
    padding: 15px 20px;
    border-radius: 18px 18px 18px 5px;
    margin: 10px 0;
    margin-right: 80px;
    border-left: 4px solid #FF6B35;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    font-size: 0.95rem;
    line-height: 1.6;
}
.msg-label { font-size: 0.75rem; font-weight: 600; margin-bottom: 5px; opacity: 0.8; }
[data-testid="stFileUploader"] {
    background: #1a1a1a;
    border-radius: 12px;
    border: 2px dashed #FF6B35;
    padding: 10px;
}
[data-testid="stChatInput"] {
    background: #1a1a1a !important;
    border: 2px solid #FF6B35 !important;
    border-radius: 25px !important;
    color: white !important;
}
.stButton button {
    background: linear-gradient(135deg, #FF6B35, #FF4500) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] * { color: #f0f0f0 !important; }
.sidebar-info {
    background: #1a1a1a;
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    border-left: 3px solid #FF6B35;
    color: #f0f0f0;
    font-size: 0.85rem;
}
.ready-badge {
    background: #1a3a1a;
    border: 1px solid #00ff00;
    border-radius: 8px;
    padding: 10px;
    color: #00ff00;
    text-align: center;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────
st.markdown("""
<div class="header-card">
    <h1>📚 PDF Chatbot</h1>
    <p>Upload your PDF and ask questions — AI will answer in your language!</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📎 PDF Upload")
    uploaded_file = st.file_uploader(
        "Select your PDF file",
        type="pdf",
        help="Max size: 200MB"
    )

    st.markdown("---")

    st.markdown("""
    <div class="sidebar-info">
        <b>🔧 How It Works:</b><br><br>
        1️⃣ Upload your PDF<br>
        2️⃣ AI will read it<br>
        3️⃣ Ask your question<br>
        4️⃣ AI will answer!
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-info">
        <b>💡 Tips:</b><br><br>
        • Ask clear questions<br>
        • You can ask for page numbers<br>
        • You can ask for summaries<br>
        • Supports all languages!
    </div>
    """, unsafe_allow_html=True)

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.session_state.qa_chain = None
        st.rerun()

# ─── Session State ─────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# ─── LLM Setup ─────────────────────────────────────────────
llm = ChatGroq(model="llama-3.3-70b-versatile")

# ─── PDF Processing ────────────────────────────────────────
if uploaded_file and st.session_state.qa_chain is None:
    with st.spinner("📖 Reading your PDF... please wait!"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(pages)

        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        vectorstore = Chroma.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever
        )
        st.session_state.pdf_name = uploaded_file.name
        os.unlink(tmp_path)

# ─── PDF Status ────────────────────────────────────────────
if st.session_state.qa_chain:
    st.markdown(f"""
    <div class="ready-badge">
        ✅ "{st.session_state.pdf_name}" is ready — Ask me anything!
    </div>
    """, unsafe_allow_html=True)

# ─── Welcome Message ───────────────────────────────────────
if not st.session_state.chat_history:
    if st.session_state.qa_chain:
        st.markdown("""
        <div class="ai-msg">
            <div class="msg-label">🤖 AI</div>
            PDF is ready! Ask me anything — I will answer in your language!
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="ai-msg">
            <div class="msg-label">🤖 AI</div>
            Hello! 👋 Please upload a PDF from the sidebar to get started.
        </div>
        """, unsafe_allow_html=True)

# ─── Chat History ──────────────────────────────────────────
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="user-msg">
            <div class="msg-label">👤 You</div>
            {msg["content"]}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="ai-msg">
            <div class="msg-label">🤖 AI</div>
            {msg["content"]}
        </div>
        """, unsafe_allow_html=True)

# ─── Chat Input ────────────────────────────────────────────
if st.session_state.qa_chain:
    user_input = st.chat_input("Ask anything about your PDF...")

    if user_input:
        st.markdown(f"""
        <div class="user-msg">
            <div class="msg-label">👤 You</div>
            {user_input}
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("🔍 Searching through your PDF..."):
            result = st.session_state.qa_chain.invoke(
                {"query": user_input}
            )
            answer = result["result"]

        st.markdown(f"""
        <div class="ai-msg">
            <div class="msg-label">🤖 AI</div>
            {answer}
        </div>
        """, unsafe_allow_html=True)

        st.session_state.chat_history.append(
            {"role": "user", "content": user_input}
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )
else:
    st.info("👈 Please upload a PDF from the sidebar first!")