import uuid
from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels


async def ensure_kb_collection(
    qdrant: AsyncQdrantClient,
    *,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the shared tenant-partitioned Qdrant Knowledge Base collection if absent."""
    if await qdrant.collection_exists(collection_name):
        return

    await qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=vector_size,
            distance=qmodels.Distance.COSINE,
        ),
        on_disk_payload=True,
    )
    await qdrant.create_payload_index(
        collection_name=collection_name,
        field_name="tenant_id",
        field_schema=qmodels.KeywordIndexParams(
            type=qmodels.KeywordIndexType.KEYWORD,
            is_tenant=True,
        ),
        wait=True,
    )
    await qdrant.create_payload_index(
        collection_name=collection_name,
        field_name="source_id",
        field_schema=qmodels.PayloadSchemaType.KEYWORD,
        wait=True,
    )


async def upsert_source_chunks(
    qdrant: AsyncQdrantClient,
    *,
    collection_name: str,
    tenant_id: uuid.UUID,
    source_id: uuid.UUID,
    title: str,
    source_type: str,
    chunks: Sequence[str],
    vectors: Sequence[Sequence[float]],
) -> None:
    """Upsert chunk vectors for a single Tenant Knowledge Base source."""
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have equal length")
    if not chunks:
        return

    points = [
        qmodels.PointStruct(
            id=str(uuid.uuid5(source_id, str(index))),
            vector=list(vector),
            payload={
                "tenant_id": str(tenant_id),
                "source_id": str(source_id),
                "chunk_index": index,
                "title": title,
                "source_type": source_type,
                "text": chunk,
            },
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    await qdrant.upsert(collection_name=collection_name, points=points, wait=True)


async def delete_source_chunks(
    qdrant: AsyncQdrantClient,
    *,
    collection_name: str,
    tenant_id: uuid.UUID,
    source_id: uuid.UUID,
) -> None:
    """Remove all Qdrant points belonging to one Tenant Knowledge Base source."""
    if not await qdrant.collection_exists(collection_name):
        return

    await qdrant.delete(
        collection_name=collection_name,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="tenant_id",
                        match=qmodels.MatchValue(value=str(tenant_id)),
                    ),
                    qmodels.FieldCondition(
                        key="source_id",
                        match=qmodels.MatchValue(value=str(source_id)),
                    ),
                ]
            )
        ),
        wait=True,
    )


async def delete_tenant_chunks(
    qdrant: AsyncQdrantClient,
    *,
    collection_name: str,
    tenant_id: uuid.UUID,
) -> None:
    """Remove all Qdrant points belonging to a Tenant."""
    if not await qdrant.collection_exists(collection_name):
        return

    await qdrant.delete(
        collection_name=collection_name,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="tenant_id",
                        match=qmodels.MatchValue(value=str(tenant_id)),
                    )
                ]
            )
        ),
        wait=True,
    )
