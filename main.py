import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

llm = ChatGroq(model="openai/gpt-oss-20b")
def process_pdf(file_path):
    global vector_db

    pages = PyPDFLoader(file_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(pages)

    # Clear old PDF data so answers don't mix
    vector_db.delete_collection()

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    return {"pages": len(pages), "chunks": len(chunks)}
def ask_rag(question):
    results_with_score = vector_db.similarity_search_with_score(question, k=3)

    if not results_with_score or results_with_score[0][1] > 1.7:
        return {"answer": "I don't know.", "sources": []}

    results = [doc for doc, score in results_with_score]
    context = "\n\n".join([doc.page_content for doc in results])
    # rest of your function stays same from prompt onwards

    prompt = f"""
Answer only from the context below.
If the context is not related to the question, say "I don't know".

Context:
{context}

Question: {question}
"""

    response = llm.invoke(prompt)
    sources = sorted(set([doc.metadata.get("page", 0) + 1 for doc in results]))

    return {"answer": response.content, "sources": sources}

if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (type exit to stop): ")
        if question.lower() == "exit":
            break
        result = ask_rag(question)
        print("\nANSWER:")
        print(result["answer"])
        print("Sources pages:", result["sources"])