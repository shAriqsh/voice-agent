import base64
import json
import uuid
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from redis.asyncio import Redis

from voice_agent.kb.types import KBJobStatus, KBSourceType

KB_INGESTION_QUEUE_KEY = "voice_agent:kb:ingestion:queue"
KB_JOB_TTL_SECONDS = 7 * 24 * 60 * 60
KB_PAYLOAD_TTL_SECONDS = 24 * 60 * 60


def job_hash_key(job_id: uuid.UUID | str) -> str:
    """Return the Redis hash key storing live ingestion job metadata."""
    return f"voice_agent:kb:job:{job_id}"


def job_payload_key(job_id: uuid.UUID | str) -> str:
    """Return the Redis string key storing raw base64-encoded ingestion payload bytes."""
    return f"voice_agent:kb:job:{job_id}:payload"


@dataclass(frozen=True)
class QueuedIngestionJob:
    """Deserialized ingestion job popped from the Redis queue."""

    job_id: uuid.UUID
    tenant_id: uuid.UUID
    source_id: uuid.UUID
    source_type: KBSourceType
    title: str
    source_uri: str | None


@dataclass(frozen=True)
class IngestionJobRecord:
    """Live ingestion job status record stored in Redis."""

    job_id: uuid.UUID
    source_id: uuid.UUID
    tenant_id: uuid.UUID
    source_type: KBSourceType
    status: KBJobStatus
    error: str | None
    chunk_count: int
    byte_count: int
    created_at: datetime
    updated_at: datetime


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


async def enqueue_ingestion_job(
    redis: Redis,
    *,
    job_id: uuid.UUID,
    tenant_id: uuid.UUID,
    source_id: uuid.UUID,
    source_type: KBSourceType,
    title: str,
    source_uri: str | None,
    raw_bytes: bytes | None,
) -> datetime:
    """Atomically store job state, optional raw payload bytes, and enqueue job onto Redis."""
    now = datetime.now(UTC)
    now_iso = now.isoformat()
    job_key = job_hash_key(job_id)
    queue_payload = json.dumps(
        {
            "job_id": str(job_id),
            "tenant_id": str(tenant_id),
            "source_id": str(source_id),
            "source_type": source_type,
            "title": title,
            "source_uri": source_uri,
        }
    )

    async with redis.pipeline(transaction=True) as pipe:
        pipe.hset(
            job_key,
            mapping={
                "job_id": str(job_id),
                "source_id": str(source_id),
                "tenant_id": str(tenant_id),
                "source_type": source_type,
                "status": "pending",
                "error": "",
                "chunk_count": "0",
                "byte_count": "0",
                "created_at": now_iso,
                "updated_at": now_iso,
            },
        )
        pipe.expire(job_key, KB_JOB_TTL_SECONDS)
        if raw_bytes is not None:
            p_key = job_payload_key(job_id)
            pipe.set(
                p_key,
                base64.b64encode(raw_bytes).decode("ascii"),
                ex=KB_PAYLOAD_TTL_SECONDS,
            )
        pipe.rpush(KB_INGESTION_QUEUE_KEY, queue_payload)
        await pipe.execute()

    return now


async def get_job_record(redis: Redis, job_id: uuid.UUID) -> IngestionJobRecord | None:
    """Fetch live ingestion job metadata from Redis, or None if missing."""
    raw = await cast(Awaitable[dict[str, str]], redis.hgetall(job_hash_key(job_id)))
    if not raw:
        return None
    data = raw
    error_val = data.get("error", "")
    return IngestionJobRecord(
        job_id=uuid.UUID(data["job_id"]),
        source_id=uuid.UUID(data["source_id"]),
        tenant_id=uuid.UUID(data["tenant_id"]),
        source_type=cast(KBSourceType, data["source_type"]),
        status=cast(KBJobStatus, data["status"]),
        error=error_val if error_val else None,
        chunk_count=int(data.get("chunk_count", "0")),
        byte_count=int(data.get("byte_count", "0")),
        created_at=datetime.fromisoformat(data["created_at"]),
        updated_at=datetime.fromisoformat(data["updated_at"]),
    )


async def update_job_status(
    redis: Redis,
    job_id: uuid.UUID,
    *,
    status: KBJobStatus,
    error: str | None = None,
    chunk_count: int | None = None,
    byte_count: int | None = None,
) -> None:
    """Update live job state fields in the Redis job hash."""
    mapping: dict[str | bytes, str | bytes | int | float] = {
        "status": status,
        "updated_at": _utc_now_iso(),
        "error": error or "",
    }
    if chunk_count is not None:
        mapping["chunk_count"] = str(chunk_count)
    if byte_count is not None:
        mapping["byte_count"] = str(byte_count)

    key = job_hash_key(job_id)
    async with redis.pipeline(transaction=True) as pipe:
        pipe.hset(key, mapping=cast(Mapping[Any, Any], mapping))
        pipe.expire(key, KB_JOB_TTL_SECONDS)
        await pipe.execute()


async def pop_ingestion_job(redis: Redis, *, timeout_s: float = 0.0) -> QueuedIngestionJob | None:
    """Pop the next ingestion job from Redis FIFO queue (blocking when timeout_s > 0)."""
    raw_item: str | None = None
    if timeout_s > 0:
        blpop_res = await cast(
            Awaitable[Any],
            redis.blpop([KB_INGESTION_QUEUE_KEY], timeout=max(1, int(timeout_s))),
        )
        if isinstance(blpop_res, (list, tuple)) and len(blpop_res) == 2:
            raw_item = str(blpop_res[1])
    else:
        popped = await cast(Awaitable[Any], redis.lpop(KB_INGESTION_QUEUE_KEY))
        if isinstance(popped, str):
            raw_item = popped

    if raw_item is None:
        return None

    data = json.loads(raw_item)
    return QueuedIngestionJob(
        job_id=uuid.UUID(data["job_id"]),
        tenant_id=uuid.UUID(data["tenant_id"]),
        source_id=uuid.UUID(data["source_id"]),
        source_type=cast(KBSourceType, data["source_type"]),
        title=str(data["title"]),
        source_uri=data.get("source_uri"),
    )


async def get_job_payload(redis: Redis, job_id: uuid.UUID) -> bytes | None:
    """Retrieve and decode raw payload bytes for an ingestion job."""
    encoded = await redis.get(job_payload_key(job_id))
    if encoded is None:
        return None
    return base64.b64decode(str(encoded).encode("ascii"))


async def delete_job_payload(redis: Redis, job_id: uuid.UUID) -> None:
    """Delete raw payload bytes once ingestion finishes or fails."""
    await redis.delete(job_payload_key(job_id))
