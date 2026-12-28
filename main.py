import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

llm = ChatGroq(model="openai/gpt-oss-20b")

while True:
    question = input("\nAsk a question (type exit to stop): ")

    if question.lower() == "exit":
        break

    results = vector_db.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in results])

    prompt = f"""
Answer only from the context below.
If the context is not related to the question, say "I don't know".

Context:
{context}

Question: {question}
"""

    response = llm.invoke(prompt)

    print("\nANSWER:")
    print(response.content)
    print("Sources pages:", [doc.metadata["page"] + 1 for doc in results])