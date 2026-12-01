from typing import Annotated, cast

from fastapi import Depends, Request
from qdrant_client import AsyncQdrantClient
from redis.asyncio import ConnectionPool, Redis

from voice_agent.config import Settings

PROFILE_UPDATES_CHANNEL = "voice_agent:profile_updates"
KB_UPDATES_CHANNEL = "voice_agent:kb_updates"


def get_settings(request: Request) -> Settings:
    """Return the application Settings from FastAPI application state."""
    return cast(Settings, request.app.state.settings)


SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_redis_client(request: Request) -> Redis:
    """Return the shared async Redis client from FastAPI application state."""
    return cast(Redis, request.app.state.redis_client)


RedisClientDep = Annotated[Redis, Depends(get_redis_client)]


def get_qdrant_client(request: Request) -> AsyncQdrantClient:
    """Return the shared async Qdrant client from FastAPI application state."""
    return cast(AsyncQdrantClient, request.app.state.qdrant_client)


QdrantClientDep = Annotated[AsyncQdrantClient, Depends(get_qdrant_client)]


def create_redis_pool(redis_url: str) -> ConnectionPool:
    """Create a bounded async Redis connection pool with explicit timeouts."""
    return ConnectionPool.from_url(
        redis_url,
        max_connections=50,
        socket_connect_timeout=2.0,
        socket_timeout=5.0,
        decode_responses=True,
    )


def create_redis_client(pool: ConnectionPool) -> Redis:
    """Create an async Redis client backed by the shared connection pool."""
    return Redis(connection_pool=pool)


def create_qdrant_client(qdrant_url: str) -> AsyncQdrantClient:
    """Create an async Qdrant client with a bounded request timeout."""
    return AsyncQdrantClient(url=qdrant_url, timeout=3)
