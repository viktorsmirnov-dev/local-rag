import requests
import math

OLLAMA_URL = "http://192.168.3.191:11434"
EMBEDDING_MODEL = "bge-m3"

def get_embedding(text: str) -> list[float]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json = {
            "model": EMBEDDING_MODEL,
            "input": text,
        },
        timeout = 60,
    )

    response.raise_for_status()

    return response.json()["embeddings"][0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x**2 for x in a))
    norm_b = math.sqrt(sum(y**2 for y in b))

    return dot_product / (norm_a * norm_b)


def search(
        question: str,
        database: list[dict],
        top_k: int = 3
) -> list[dict]:

    question_vector = get_embedding(question)
    results = []

    for document in database:
        score = cosine_similarity(
            question_vector,
            document["embedding"]
        )

        results.append({
            "text": document["text"],
            "score": score,
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]


def generate_answer(question: str, results: list[dict]) -> str:
    context = "\n".join(item["text"] for item in results)

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": "qwen3.5:4b-q4_K_M",
            "stream": False,
            "think": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Отвечай только на основе предоставленного контекста. "
                        "Если информации недостаточно, сообщи об этом."
                    )
                },
                {
                    "role": "user",
                    "content": f"Контекст:\n{context}\n\nВопрос: {question}"
                }
            ]
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["message"]["content"]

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

