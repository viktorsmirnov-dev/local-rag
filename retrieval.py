import math

from embeddings import get_embedding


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