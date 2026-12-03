from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import QDRANT_URL, COLLECTION_NAME, VECTOR_SIZE
from embeddings import get_embedding


client = QdrantClient(url=QDRANT_URL)


def create_collection() -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )


def add_document(
    document_id: int,
    text: str,
    source: str
) -> None:

    vector = get_embedding(text)

    point = PointStruct(
        id=document_id,
        vector=vector,
        payload={
            "text": text,
            "source": source
        }
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[point],
        wait=True
    )


if __name__ == "__main__":
    create_collection()

    add_document(
        document_id=1,
        text="Python — высокоуровневый язык программирования.",
        source="experiment"
    )

    add_document(
        document_id=2,
        text="DMA позволяет передавать данные без участия процессора.",
        source="experiment"
    )

    add_document(
        document_id=3,
        text="Linux — семейство операционных систем.",
        source="experiment"
    )

    print("Документы сохранены!")