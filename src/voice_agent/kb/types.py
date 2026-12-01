import json
import uuid
from typing import Literal

from redis.asyncio import Redis
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from voice_agent.clients import KB_UPDATES_CHANNEL
from voice_agent.db.models import Tenant

KBSourceType = Literal["text", "markdown", "pdf", "url"]
KBJobStatus = Literal["pending", "processing", "completed", "failed"]

SUPPORTED_SOURCE_TYPES: tuple[KBSourceType, ...] = ("text", "markdown", "pdf", "url")


async def bump_tenant_kb_version(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
) -> int:
    """Atomically increment a Tenant's kb_version inside the active DB transaction."""
    return (
        await session.scalars(
            update(Tenant)
            .where(Tenant.id == tenant_id)
            .values(kb_version=Tenant.kb_version + 1)
            .returning(Tenant.kb_version)
        )
    ).one()


async def publish_kb_updated(
    redis_client: Redis,
    *,
    tenant_id: uuid.UUID,
    kb_version: int,
) -> None:
    """Publish a kb_updated notification over Redis pub/sub."""
    await redis_client.publish(
        KB_UPDATES_CHANNEL,
        json.dumps(
            {
                "event": "kb_updated",
                "tenant_id": str(tenant_id),
                "kb_version": kb_version,
            }
        ),
    )
