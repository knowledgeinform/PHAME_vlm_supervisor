from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from phame.config import DEFAULT_CONFIG_PATH, load_default_config


DEFAULT_ARTIFACT_DIR = REPO_ROOT / "tests" / "unit" / "artifacts" / "windchill_clip_retrieval"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Windchill CLIP retrieval agent in isolation using the default "
            "YAML configuration."
        )
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Text query to send to the retrieval agent. If omitted, interactive mode starts.",
    )
    parser.add_argument(
        "--image",
        dest="images",
        action="append",
        default=[],
        help="Reference image path to include with the query. Repeat for multiple images.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override the configured WINDCHILL_TOP_K value.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable retrieval JSON log writing for this run.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=str(DEFAULT_ARTIFACT_DIR),
        help="Directory for retrieval JSON logs when logging is enabled.",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the resolved config values before running the query.",
    )
    return parser


def _resolve_image_paths(raw_paths: list[str]) -> tuple[str, ...]:
    resolved: list[str] = []
    missing: list[str] = []

    for raw in raw_paths:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if path.exists():
            resolved.append(str(path))
        else:
            missing.append(str(path))

    if missing:
        joined = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"One or more image paths were not found:\n{joined}")

    return tuple(dict.fromkeys(resolved))


def _print_config(cfg, *, top_k: int, image_paths: tuple[str, ...], log_dir: Path | None) -> None:
    print("Windchill retrieval runner configuration:")
    print(f"  config_path: {DEFAULT_CONFIG_PATH}")
    print(f"  windchill_persist: {cfg.windchill_chroma_persist}")
    print(f"  windchill_export_dir: {cfg.windchill_export_dir}")
    print(f"  windchill_embedding_model: {cfg.windchill_embedding_model}")
    print(f"  librarian_chat_model: {cfg.librarian_chat_model}")
    print(f"  top_k: {top_k}")
    print(f"  image_paths: {len(image_paths)}")
    print(f"  retrieval_log_dir: {log_dir if log_dir is not None else 'disabled'}")


def _build_agent_deps(top_k: int, image_paths: tuple[str, ...], log_dir: Path | None):
    from phame.agents.utils import build_windchill_deps
    from phame.agents.windchill_clip_retrieval import WindchillClipRetrievalDeps

    cfg = load_default_config()
    windchill_deps = build_windchill_deps(
        persist_path=cfg.windchill_chroma_persist,
        export_dir=cfg.windchill_export_dir,
        embedding_model=cfg.windchill_embedding_model,
        top_k=top_k,
    )
    return WindchillClipRetrievalDeps(
        windchill_deps=windchill_deps,
        active_query_image_paths=image_paths,
        top_k=top_k,
        retrieval_log_dir=log_dir,
    )


def _run_query(
    query: str,
    *,
    top_k: int,
    image_paths: tuple[str, ...],
    log_dir: Path | None,
) -> int:
    from phame.agents.windchill_clip_retrieval import windchill_clip_retrieval_agent

    deps = _build_agent_deps(top_k=top_k, image_paths=image_paths, log_dir=log_dir)
    result = windchill_clip_retrieval_agent.run_sync(query, deps=deps)
    output = getattr(result, "output", None) or getattr(result, "data", "")
    backend_name = deps.windchill_deps.reference_store._backend_name

    print()
    print("Windchill retrieval result:")
    print(f"  backend: {backend_name}")
    print(f"  top_k: {top_k}")
    if image_paths:
        print(f"  query_images: {len(image_paths)}")
    print()
    print(output)
    print()

    refs = deps.windchill_deps.search_references(query, top_k=top_k, image_paths=image_paths)
    print(f"Matched references: {len(refs)}")
    for idx, ref in enumerate(refs, start=1):
        print(f"  {idx}. {ref.model or ref.canonical_id} | score={ref.score or 0.0:.4f}")

    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    cfg = load_default_config()
    top_k = args.top_k or cfg.windchill_top_k
    image_paths = _resolve_image_paths(args.images)
    log_dir = None if args.no_log else Path(args.log_dir).expanduser().resolve()

    if args.show_config:
        _print_config(cfg, top_k=top_k, image_paths=image_paths, log_dir=log_dir)
        print()

    if args.query:
        return _run_query(
            args.query,
            top_k=top_k,
            image_paths=image_paths,
            log_dir=log_dir,
        )

    print("Interactive Windchill retrieval runner. Type `exit` or `quit` to stop.")
    while True:
        query = input("\nwindchill-query> ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            return 0
        _run_query(
            query,
            top_k=top_k,
            image_paths=image_paths,
            log_dir=log_dir,
        )


if __name__ == "__main__":
    raise SystemExit(main())
