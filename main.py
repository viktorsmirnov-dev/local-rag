from loader import load_pdf
from chunking import split_text
from embeddings import get_embedding
from retrieval import search
from generation import generate_answer


if __name__ == "__main__":
    text = load_pdf("documents/test.pdf")

    chunks = split_text(
        text,
        chunk_size=200,
        overlap=50
    )

    database = []

    for chunk in chunks:
        database.append({
            "text": chunk,
            "embedding": get_embedding(chunk)
        })

    print(f"Загружено фрагментов: {len(database)}")

    question = input("Введите вопрос: ")

    results = search(question, database, top_k=2)

    for result in results:
        print(f"{result['score']:.4f} | {result['text']}")

    answer = generate_answer(question, results)

    print("\nОтвет нейросети:")
    print(answer)