import uuid
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import AnyHttpUrl, TypeAdapter, ValidationError
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile

from voice_agent.api.auth import require_admin_key
from voice_agent.api.schemas import (
    KBJobResponse,
    KBSourceCreateRequest,
    KBSourceEnqueueResponse,
    KBSourceResponse,
)
from voice_agent.clients import get_qdrant_client, get_redis_client
from voice_agent.config import Settings
from voice_agent.db.models import KnowledgeSource, Tenant
from voice_agent.db.session import get_db_session
from voice_agent.kb.qdrant_store import delete_source_chunks
from voice_agent.kb.queue import enqueue_ingestion_job, get_job_record
from voice_agent.kb.types import (
    SUPPORTED_SOURCE_TYPES,
    KBJobStatus,
    KBSourceType,
    bump_tenant_kb_version,
    publish_kb_updated,
)

DbSession = Annotated[AsyncSession, Depends(get_db_session)]
RedisClient = Annotated[Redis, Depends(get_redis_client)]
QdrantClientDep = Annotated[AsyncQdrantClient, Depends(get_qdrant_client)]

_HTTP_URL_ADAPTER = TypeAdapter(AnyHttpUrl)

kb_router = APIRouter(
    prefix="/tenants/{tenant_id}/knowledge-base",
    tags=["knowledge-base"],
    dependencies=[Depends(require_admin_key)],
)

jobs_router = APIRouter(
    prefix="/jobs",
    tags=["jobs"],
    dependencies=[Depends(require_admin_key)],
)


async def _ensure_tenant_exists(session: AsyncSession, tenant_id: uuid.UUID) -> None:
    result = await session.execute(select(Tenant.id).where(Tenant.id == tenant_id))
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found")


def _infer_upload_source_type(
    filename: str | None,
    content_type: str | None,
    explicit_type: str | None,
) -> KBSourceType:
    if explicit_type is not None:
        if explicit_type not in SUPPORTED_SOURCE_TYPES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unsupported source_type: {explicit_type!r}",
            )
        return explicit_type

    lower_name = (filename or "").lower()
    lower_ct = (content_type or "").lower()
    if lower_name.endswith(".pdf") or "pdf" in lower_ct:
        return "pdf"
    if lower_name.endswith((".md", ".markdown")) or "markdown" in lower_ct:
        return "markdown"
    if lower_name.endswith(".txt") or "text/plain" in lower_ct:
        return "text"
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail="Could not determine source_type from file extension or content type",
    )


def _resolve_title(raw_title: object, fallback: str) -> str:
    if isinstance(raw_title, str) and raw_title.strip():
        return raw_title.strip()[:255]
    return fallback[:255]


def _enforce_upload_size(raw_bytes: bytes, settings: Settings) -> bytes:
    if len(raw_bytes) > settings.kb_max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded content exceeds maximum upload size",
        )
    return raw_bytes


async def _parse_source_submission(
    request: Request,
    settings: Settings,
) -> tuple[KBSourceType, str, str | None, bytes | None]:
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            body = await request.json()
            parsed = KBSourceCreateRequest.model_validate(body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors(),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid JSON payload",
            ) from exc

        if parsed.source_type == "url":
            assert parsed.url is not None
            return "url", parsed.title, str(parsed.url), None

        assert parsed.content is not None
        raw_bytes = _enforce_upload_size(parsed.content.encode("utf-8"), settings)
        return parsed.source_type, parsed.title, None, raw_bytes

    if (
        "multipart/form-data" in content_type
        or "application/x-www-form-urlencoded" in content_type
    ):
        form = await request.form()
        upload = form.get("file")
        raw_title = form.get("title")
        raw_type = form.get("source_type")
        raw_url = form.get("url")
        raw_content = form.get("content")

        explicit_type = str(raw_type).strip() if isinstance(raw_type, str) and raw_type else None

        if isinstance(upload, UploadFile):
            source_type = _infer_upload_source_type(
                upload.filename, upload.content_type, explicit_type
            )
            raw_bytes = _enforce_upload_size(await upload.read(), settings)
            title = _resolve_title(raw_title, upload.filename or "Untitled Source")
            return source_type, title, upload.filename, raw_bytes

        if explicit_type == "url" or (isinstance(raw_url, str) and raw_url.strip()):
            url_str = str(raw_url or "").strip()
            try:
                validated_url = str(_HTTP_URL_ADAPTER.validate_python(url_str))
            except ValidationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=exc.errors(),
                ) from exc
            return "url", _resolve_title(raw_title, validated_url), validated_url, None

        if isinstance(raw_content, str) and raw_content.strip():
            source_type = _infer_upload_source_type(None, None, explicit_type or "text")
            if source_type not in ("text", "markdown"):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Inline content is only supported for text or markdown sources",
                )
            raw_bytes = _enforce_upload_size(raw_content.encode("utf-8"), settings)
            return source_type, _resolve_title(raw_title, "Untitled Source"), None, raw_bytes

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide a file upload, url, or inline content",
        )

    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail="Expected application/json or multipart/form-data",
    )


@kb_router.post(
    "/sources",
    response_model=KBSourceEnqueueResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_knowledge_source(
    tenant_id: uuid.UUID,
    request: Request,
    session: DbSession,
    redis_client: RedisClient,
) -> KBSourceEnqueueResponse:
    """Create a pending Knowledge Base source and enqueue an async Redis ingestion job."""
    await _ensure_tenant_exists(session, tenant_id)
    settings: Settings = request.app.state.settings
    source_type, title, source_uri, raw_bytes = await _parse_source_submission(request, settings)

    source_id = uuid.uuid4()
    job_id = uuid.uuid4()

    source = KnowledgeSource(
        id=source_id,
        tenant_id=tenant_id,
        title=title,
        source_type=source_type,
        source_uri=source_uri,
        status="pending",
        latest_job_id=job_id,
    )
    session.add(source)
    await session.flush()

    try:
        await enqueue_ingestion_job(
            redis_client,
            job_id=job_id,
            tenant_id=tenant_id,
            source_id=source_id,
            source_type=source_type,
            title=title,
            source_uri=source_uri,
            raw_bytes=raw_bytes,
        )
    except Exception as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to enqueue Knowledge Base ingestion job",
        ) from exc

    await session.commit()

    return KBSourceEnqueueResponse(
        job_id=job_id,
        source_id=source_id,
        tenant_id=tenant_id,
        title=title,
        source_type=source_type,
        status="pending",
    )


@kb_router.get("/sources", response_model=list[KBSourceResponse])
async def list_knowledge_sources(
    tenant_id: uuid.UUID,
    session: DbSession,
) -> list[KnowledgeSource]:
    """List all Knowledge Base sources belonging to a Tenant."""
    await _ensure_tenant_exists(session, tenant_id)
    result = await session.execute(
        select(KnowledgeSource)
        .where(KnowledgeSource.tenant_id == tenant_id)
        .order_by(KnowledgeSource.created_at.desc())
    )
    return list(result.scalars().all())


@kb_router.delete("/sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_source(
    tenant_id: uuid.UUID,
    source_id: uuid.UUID,
    request: Request,
    session: DbSession,
    redis_client: RedisClient,
    qdrant_client: QdrantClientDep,
) -> Response:
    """Delete a Knowledge Base source, remove its Qdrant vectors, and bump kb_version."""
    result = await session.execute(
        select(KnowledgeSource).where(
            KnowledgeSource.id == source_id,
            KnowledgeSource.tenant_id == tenant_id,
        )
    )
    source = result.scalar_one_or_none()
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge Base source not found",
        )

    settings: Settings = request.app.state.settings
    await delete_source_chunks(
        qdrant_client,
        collection_name=settings.qdrant_kb_collection,
        tenant_id=tenant_id,
        source_id=source_id,
    )

    await session.delete(source)
    new_kb_version = await bump_tenant_kb_version(session, tenant_id=tenant_id)
    await session.commit()
    await publish_kb_updated(
        redis_client,
        tenant_id=tenant_id,
        kb_version=new_kb_version,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@jobs_router.get("/{job_id}", response_model=KBJobResponse)
async def get_ingestion_job(
    job_id: uuid.UUID,
    session: DbSession,
    redis_client: RedisClient,
) -> KBJobResponse:
    """Return live Knowledge Base ingestion job state and failure reason if any."""
    record = await get_job_record(redis_client, job_id)
    if record is not None:
        return KBJobResponse(
            job_id=record.job_id,
            source_id=record.source_id,
            tenant_id=record.tenant_id,
            source_type=record.source_type,
            status=record.status,
            error=record.error,
            chunk_count=record.chunk_count,
            byte_count=record.byte_count,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    result = await session.execute(
        select(KnowledgeSource).where(KnowledgeSource.latest_job_id == job_id)
    )
    source = result.scalar_one_or_none()
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    return KBJobResponse(
        job_id=job_id,
        source_id=source.id,
        tenant_id=source.tenant_id,
        source_type=cast(KBSourceType, source.source_type),
        status=cast(KBJobStatus, source.status),
        error=source.error_message,
        chunk_count=source.chunk_count,
        byte_count=source.byte_count,
        created_at=source.created_at,
        updated_at=source.updated_at,
    )
