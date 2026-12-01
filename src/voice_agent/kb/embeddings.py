import asyncio
import os
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, runtime_checkable

from fastembed import TextEmbedding
from huggingface_hub import snapshot_download

from voice_agent.config import Settings


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Abstract interface for text embedding providers."""

    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


def _resolve_local_model_dir(model_name: str, cache_dir: str | None) -> Path:
    """Ensure model files are materialized in a symlink-free local directory."""
    desc = TextEmbedding._get_model_description(model_name)
    hf_repo = desc.sources.hf
    if not hf_repo:
        raise ValueError(f"Model {model_name!r} does not define a Hugging Face source")

    configured_cache = cache_dir or os.environ.get("EMBEDDING_CACHE_DIR")
    if configured_cache:
        local_dir = Path(configured_cache)
    else:
        local_dir = (
            Path(tempfile.gettempdir()) / "voice_agent_fastembed" / hf_repo.replace("/", "--")
        )
    model_path = local_dir / desc.model_file
    required_files = [model_path, *(local_dir / f for f in desc.additional_files)]

    if all(p.is_file() for p in required_files):
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
        desc.model_file,
        *desc.additional_files,
    ]
    snapshot_download(
        repo_id=hf_repo,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    return local_dir


class FastEmbedProvider:
    """Shared local INT8 fastembed embedding provider with a bounded worker queue."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        threads: int = 2,
        cache_dir: str | None = None,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be >= 1")
        desc = TextEmbedding._get_model_description(model_name)
        if desc.dim is None:
            raise ValueError(f"Embedding dimension unknown for model {model_name!r}")

        self._model_name = model_name
        self._threads = threads
        self._dimensions = int(desc.dim)
        # Single-worker executor serializes ONNX calls safely across any asyncio event loop.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fastembed")

        local_model_dir = _resolve_local_model_dir(model_name, cache_dir)
        self._model = TextEmbedding(
            model_name=model_name,
            threads=threads,
            specific_model_path=str(local_model_dir),
        )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def threads(self) -> int:
        return self._threads

    def _embed_documents_sync(self, texts: Sequence[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(list(texts))]

    def _embed_query_sync(self, text: str) -> list[float]:
        vectors = list(self._model.query_embed(text))
        return [float(x) for x in vectors[0].tolist()]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document chunks through the serialized inference worker."""
        if not texts:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._embed_documents_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query through the serialized inference worker."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._embed_query_sync, text)


_PROVIDER_CACHE: dict[tuple[str, int, str], FastEmbedProvider] = {}
_PROVIDER_CACHE_LOCK = threading.Lock()


def get_shared_embedding_provider(settings: Settings) -> FastEmbedProvider:
    """Return the singleton FastEmbedProvider for the configured model and thread budget."""
    resolved_cache = settings.embedding_cache_dir or os.environ.get("EMBEDDING_CACHE_DIR") or ""
    key = (
        settings.embedding_model_name,
        settings.embedding_threads,
        resolved_cache,
    )
    with _PROVIDER_CACHE_LOCK:
        provider = _PROVIDER_CACHE.get(key)
        if provider is None:
            provider = FastEmbedProvider(
                model_name=settings.embedding_model_name,
                threads=settings.embedding_threads,
                cache_dir=settings.embedding_cache_dir,
            )
            _PROVIDER_CACHE[key] = provider
        return provider
