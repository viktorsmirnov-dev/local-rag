import requests

from config import EMBEDDING_MODEL, OLLAMA_EMBEDDING_URL


def get_embedding(text: str) -> list[float]:
    response = requests.post(
        f"{OLLAMA_EMBEDDING_URL}/api/embed",
        json = {
            "model": EMBEDDING_MODEL,
            "input": text,
        },
        timeout = 60,
    )

    response.raise_for_status()

    return response.json()["embeddings"][0]