import asyncio
import logging

import httpx
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from voice_agent.clients import create_qdrant_client, create_redis_client, create_redis_pool
from voice_agent.config import Settings
from voice_agent.db.models import KnowledgeSource, Tenant
from voice_agent.db.session import create_db_engine, create_session_factory
from voice_agent.kb.chunker import chunk_text
from voice_agent.kb.embeddings import EmbeddingProvider, get_shared_embedding_provider
from voice_agent.kb.extractors import extract_source_text
from voice_agent.kb.qdrant_store import (
    delete_source_chunks,
    ensure_kb_collection,
    upsert_source_chunks,
)
from voice_agent.kb.queue import (
    QueuedIngestionJob,
    delete_job_payload,
    get_job_payload,
    pop_ingestion_job,
    update_job_status,
)
from voice_agent.kb.types import bump_tenant_kb_version, publish_kb_updated

logger = logging.getLogger(__name__)


class QuotaExceededError(Exception):
    """Raised when ingesting a source would exceed a Tenant's chunk or byte quota."""


class KnowledgeBaseWorker:
    """Async Redis worker that extracts, chunks, embeds, and indexes Knowledge Base sources."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        redis_client: Redis,
        qdrant_client: AsyncQdrantClient,
        embedding_provider: EmbeddingProvider,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._redis = redis_client
        self._qdrant = qdrant_client
        self._embedder = embedding_provider
        self._settings = settings
        self._http_client = http_client

    async def process_next_job(self, *, timeout_s: float = 0.0) -> bool:
        """Pop and process a single queued ingestion job. Returns False if queue is empty."""
        job = await pop_ingestion_job(self._redis, timeout_s=timeout_s)
        if job is None:
            return False
        await self._process_job(job)
        return True

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        """Continuously process queued ingestion jobs until stopped."""
        while stop_event is None or not stop_event.is_set():
            try:
                await self.process_next_job(timeout_s=1.0)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error in KnowledgeBaseWorker loop")
                await asyncio.sleep(0.5)

    async def _mark_source_processing(self, job: QueuedIngestionJob) -> bool:
        """Mark source processing; returns False if the source was already deleted."""
        async with self._session_factory() as session:
            updated_id = (
                await session.scalars(
                    update(KnowledgeSource)
                    .where(KnowledgeSource.id == job.source_id)
                    .values(status="processing", error_message=None)
                    .returning(KnowledgeSource.id)
                )
            ).first()
            await session.commit()
        if updated_id is None:
            return False
        await update_job_status(self._redis, job.job_id, status="processing")
        return True

    async def _mark_job_failed(self, job: QueuedIngestionJob, reason: str) -> None:
        await update_job_status(self._redis, job.job_id, status="failed", error=reason)
        async with self._session_factory() as session:
            await session.execute(
                update(KnowledgeSource)
                .where(KnowledgeSource.id == job.source_id)
                .values(status="failed", error_message=reason)
            )
            await session.commit()

    async def _check_tenant_quota(
        self,
        session: AsyncSession,
        job: QueuedIngestionJob,
        *,
        new_chunks: int,
        new_bytes: int,
    ) -> None:
        stmt = select(
            func.coalesce(func.sum(KnowledgeSource.chunk_count), 0),
            func.coalesce(func.sum(KnowledgeSource.byte_count), 0),
        ).where(
            KnowledgeSource.tenant_id == job.tenant_id,
            KnowledgeSource.status == "completed",
            KnowledgeSource.id != job.source_id,
        )
        existing_chunks_raw, existing_bytes_raw = (await session.execute(stmt)).one()
        existing_chunks = int(existing_chunks_raw)
        existing_bytes = int(existing_bytes_raw)

        if existing_chunks + new_chunks > self._settings.kb_max_chunks_per_tenant:
            raise QuotaExceededError(
                f"Tenant Knowledge Base chunk quota exceeded "
                f"({existing_chunks} + {new_chunks} > {self._settings.kb_max_chunks_per_tenant})"
            )
        if existing_bytes + new_bytes > self._settings.kb_max_bytes_per_tenant:
            raise QuotaExceededError(
                f"Tenant Knowledge Base byte quota exceeded "
                f"({existing_bytes} + {new_bytes} > {self._settings.kb_max_bytes_per_tenant})"
            )

    async def _process_job(self, job: QueuedIngestionJob) -> None:
        try:
            exists = await self._mark_source_processing(job)
            if not exists:
                await update_job_status(
                    self._redis,
                    job.job_id,
                    status="failed",
                    error="KnowledgeSource was deleted before ingestion",
                )
                return

            raw_bytes = await get_job_payload(self._redis, job.job_id)
            extracted_text = await extract_source_text(
                source_type=job.source_type,
                raw_bytes=raw_bytes,
                source_uri=job.source_uri,
                http_client=self._http_client,
                timeout_s=self._settings.kb_url_fetch_timeout_s,
                allow_private_urls=self._settings.kb_allow_private_urls,
                max_url_bytes=self._settings.kb_max_upload_bytes,
            )
            byte_count = len(extracted_text.encode("utf-8"))
            chunks = chunk_text(
                extracted_text,
                max_chars=self._settings.kb_chunk_size_chars,
                overlap_chars=self._settings.kb_chunk_overlap_chars,
            )
            if not chunks:
                raise ValueError("Document produced zero chunks after text segmentation")

            async with self._session_factory() as session:
                await self._check_tenant_quota(
                    session,
                    job,
                    new_chunks=len(chunks),
                    new_bytes=byte_count,
                )

            await ensure_kb_collection(
                self._qdrant,
                collection_name=self._settings.qdrant_kb_collection,
                vector_size=self._embedder.dimensions,
            )
            vectors = await self._embedder.embed_documents(chunks)
            await upsert_source_chunks(
                self._qdrant,
                collection_name=self._settings.qdrant_kb_collection,
                tenant_id=job.tenant_id,
                source_id=job.source_id,
                title=job.title,
                source_type=job.source_type,
                chunks=chunks,
                vectors=vectors,
            )

            try:
                async with self._session_factory() as session:
                    tenant_row = (
                        await session.execute(
                            select(Tenant).where(Tenant.id == job.tenant_id).with_for_update()
                        )
                    ).scalar_one_or_none()
                    if tenant_row is None:
                        raise RuntimeError("Tenant was deleted during ingestion")

                    await self._check_tenant_quota(
                        session,
                        job,
                        new_chunks=len(chunks),
                        new_bytes=byte_count,
                    )

                    source = (
                        await session.execute(
                            select(KnowledgeSource).where(KnowledgeSource.id == job.source_id)
                        )
                    ).scalar_one_or_none()
                    if source is None:
                        raise RuntimeError("KnowledgeSource was deleted during ingestion")

                    source.status = "completed"
                    source.chunk_count = len(chunks)
                    source.byte_count = byte_count
                    source.error_message = None
                    new_kb_version = await bump_tenant_kb_version(
                        session, tenant_id=job.tenant_id
                    )
                    await session.commit()
            except Exception:
                await delete_source_chunks(
                    self._qdrant,
                    collection_name=self._settings.qdrant_kb_collection,
                    tenant_id=job.tenant_id,
                    source_id=job.source_id,
                )
                raise

            await update_job_status(
                self._redis,
                job.job_id,
                status="completed",
                chunk_count=len(chunks),
                byte_count=byte_count,
            )
            await publish_kb_updated(
                self._redis,
                tenant_id=job.tenant_id,
                kb_version=new_kb_version,
            )
        except Exception as exc:
            await self._mark_job_failed(job, str(exc))
        finally:
            await delete_job_payload(self._redis, job.job_id)


async def run_worker(settings: Settings | None = None) -> None:
    """Start a standalone Knowledge Base ingestion worker process."""
    resolved = settings or Settings()
    engine = create_db_engine(resolved.database_url)
    session_factory = create_session_factory(engine)
    redis_pool = create_redis_pool(resolved.redis_url)
    redis_client = create_redis_client(redis_pool)
    qdrant_client = create_qdrant_client(resolved.qdrant_url)
    embedder = get_shared_embedding_provider(resolved)

    worker = KnowledgeBaseWorker(
        session_factory=session_factory,
        redis_client=redis_client,
        qdrant_client=qdrant_client,
        embedding_provider=embedder,
        settings=resolved,
    )
    try:
        await worker.run_forever()
    finally:
        await qdrant_client.close()
        await redis_client.aclose()
        await redis_pool.aclose()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(run_worker())
