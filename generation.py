import requests

from config import OLLAMA_URL, GENERATION_MODEL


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