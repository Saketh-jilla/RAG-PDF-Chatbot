from main import vector_db

test_cases = [
    {"question": "What projects has Saketh built?", "expected_word": "RAG"},
    {"question": "What is Saketh's email?", "expected_word": "saketh"},
    {"question": "What skills does Saketh have?", "expected_word": "Python"},
    {"question": "What is the capital of France?", "expected_word": "Paris"},
]

passed = 0

for case in test_cases:
    results = vector_db.similarity_search(case["question"], k=3)
    context = " ".join([doc.page_content for doc in results])

    if case["expected_word"].lower() in context.lower():
        print(f"PASS: {case['question']}")
        passed += 1
    else:
        print(f"FAIL: {case['question']}")

print(f"\nScore: {passed}/{len(test_cases)}")

from main import ask_rag

result = ask_rag("What is the capital of France?")
print("\nParis answer:", result["answer"])

if "don't know" in result["answer"].lower():
    print("PASS: LLM did not hallucinate")
else:
    print("FAIL: LLM hallucinated")

for q in ["What projects has Saketh built?", "What is the capital of France?"]:
    results = vector_db.similarity_search_with_score(q, k=3)
    print("\n", q)
    for doc, score in results:
        print(round(score, 3), doc.page_content[:60])