from fastapi import FastAPI
from pydantic import BaseModel
from main import ask_rag

app = FastAPI()

class Question(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "My AI API is running"}

@app.post("/ask")
def ask(q: Question):
    return ask_rag(q.question)