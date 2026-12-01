from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from voice_agent.clients import QdrantClientDep, RedisClientDep
from voice_agent.db.session import DbEngineDep

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(
    db_engine: DbEngineDep,
    redis_client: RedisClientDep,
    qdrant_client: QdrantClientDep,
) -> JSONResponse:
    """Check live connectivity to PostgreSQL, Redis, and Qdrant."""
    deps: dict[str, str] = {}

    # PostgreSQL
    try:
        async with db_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        deps["postgres"] = "ok"
    except Exception:
        deps["postgres"] = "unavailable"

    # Redis
    try:
        pong = await redis_client.ping()
        deps["redis"] = "ok" if pong else "unavailable"
    except Exception:
        deps["redis"] = "unavailable"

    # Qdrant
    try:
        await qdrant_client.get_collections()
        deps["qdrant"] = "ok"
    except Exception:
        deps["qdrant"] = "unavailable"

    all_ok = all(v == "ok" for v in deps.values())
    return JSONResponse(
        status_code=status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "ok" if all_ok else "degraded",
            "dependencies": deps,
        },
    )
