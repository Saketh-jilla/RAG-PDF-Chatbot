import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()

st.title("PDF Q&A Chatbot")

@st.cache_resource
def load_models():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    llm = ChatGroq(model="openai/gpt-oss-20b")
    return embeddings, llm

embeddings, llm = load_models()

if "vector_db" not in st.session_state:
    st.session_state.vector_db = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
    st.session_state.pdf_name = "test.pdf"

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file and st.button("Process PDF"):
        with st.spinner("Reading and indexing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            pages = PyPDFLoader(tmp_path).load()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(pages)

            st.session_state.vector_db = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings
            )
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.messages = []
            os.unlink(tmp_path)

        st.success(f"Done. {len(pages)} pages, {len(chunks)} chunks")

st.write(f"Current PDF: **{st.session_state.pdf_name}**")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a question from the PDF")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"): 
        st.write(question)

    results = st.session_state.vector_db.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in results])
    pages = sorted(set([doc.metadata["page"] + 1 for doc in results]))

    prompt = f"""
Answer only from the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
"""

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(prompt)
            answer = response.content + f"\n\nSources pages: {pages}"
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})