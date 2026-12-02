import requests
import math

from embeddings import get_embedding
from retrieval import search, cosine_similarity
from generation import generate_answer



if __name__ == "__main__":
    documents = [
        "Python — высокоуровневый язык программирования.",
        "Linux — семейство операционных систем.",
        "DMA позволяет передавать данные без участия процессора.",
        "FastAPI — фреймворк для разработки REST API.",
        "STM32 — семейство микроконтроллеров.",
        "Для изучения программирования необходимо освоить "
        "синтаксис Python, алгоритмы, структуры данных "
        "и регулярно создавать собственные проекты."
    ]

    database = []

    for text in documents:
        database.append({
            "text": text,
            "embedding": get_embedding(text)
        })

    question = input("Введите вопрос: ")

    results = search(question, database, top_k=1)

    for result in results:
        print(f"{result['score']:.4f} | {result['text']}")


    answer = generate_answer(question, results)

    print("\nОтвет нейросети:")
    print(answer)

