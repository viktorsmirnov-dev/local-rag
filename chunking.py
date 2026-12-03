def split_text(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
) -> list[str]:

    if not 0 <= overlap < chunk_size:
        raise ValueError("Некорректный размер перекрытия")

    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)

        if i + chunk_size >= len(text):
            break

    return chunks

if __name__ == "__main__":
    from loader import load_pdf

    text = load_pdf("documents/test.pdf")
    chunks = split_text(text, chunk_size=200, overlap=100)

    for i, chunk in enumerate(chunks, start=1):
        print(f"\nЧанк №{i}:")
        print(chunk)