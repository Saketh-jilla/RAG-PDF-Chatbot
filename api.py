import os
import tempfile
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from main import ask_rag, process_pdf

app = FastAPI()

class Question(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "My AI API is running"}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Only PDF files are allowed"}

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    result = process_pdf(tmp_path)
    os.unlink(tmp_path)

    return {"filename": file.filename, **result}

@app.post("/ask")
def ask(q: Question):
    return ask_rag(q.question)