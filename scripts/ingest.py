"""CLI entrypoint to build or rebuild the FAISS index and SQLite metadata DB."""

from __future__ import annotations

import argparse
import logging
import sys
from functools import lru_cache

from app.core.config import get_settings
from app.llm.factory import create_model_adapter
from app.services.ingestion import run_ingestion

logger = logging.getLogger("secure_kb.ingest")


@lru_cache(maxsize=1)
def _settings_for_cli():
    """Return settings without pinning to import-time env (helps tests patch `get_settings`)."""
    return get_settings()


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ingest`` CLI argument parser.

    Returns:
        Configured ``ArgumentParser``.
    """
    parser = argparse.ArgumentParser(description="Ingest docs/ into SQLite + FAISS.")
    parser.add_argument(
        "--granularity",
        choices=("subsection", "chapter"),
        default="subsection",
        help="Section split level. 'chapter' is for the Part G chunking experiment.",
    )
    parser.add_argument("--chunk-size", type=int, default=1200, help="Max characters per chunk.")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="Chunk overlap in characters.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a full idempotent ingest and print a short summary.

    Args:
        argv: Optional argv (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    if args.chunk_overlap >= args.chunk_size:
        logger.error("chunk-overlap must be smaller than chunk-size")
        return 2

    settings = _settings_for_cli()
    adapter = create_model_adapter(settings)
    try:
        stats = run_ingestion(
            docs_dir=settings.docs_dir,
            data_dir=settings.data_dir,
            adapter=adapter,
            granularity=args.granularity,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except ValueError as exc:
        # WHY: validation failures happen before any write, so the existing index is untouched.
        logger.error("Ingestion refused, existing index left unchanged: %s", exc)
        return 1

    logger.info(
        "Ingest complete: files=%s docs=%s active=%s sections=%s chunks=%s vectors=%s",
        stats.files_ingested,
        stats.documents,
        stats.active_documents,
        stats.sections,
        stats.chunks,
        stats.vectors,
    )
    for warning in stats.warnings:
        logger.warning(warning)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())