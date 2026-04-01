from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from pydantic_ai import Agent, RunContext

from phame.agents.utils import WindchillDeps
from phame.config import load_default_config
from phame.llm.utils import _build_openai_model


cfg = load_default_config()
default_agent_thinking_model_str = cfg.librarian_chat_model


@dataclass
class WindchillClipRetrievalDeps:
    windchill_deps: WindchillDeps
    active_query_image_paths: tuple[str, ...] = ()
    top_k: int | None = None
    retrieval_log_dir: Path | None = None


def _format_reference_results(refs, backend_name: str) -> str:
    if not refs:
        return "No Windchill references found."

    blocks = []
    for i, ref in enumerate(refs, start=1):
        block = [f"Reference {i}", ref.to_prompt_block()]
        if ref.score_breakdown:
            compact = ", ".join(
                f"{k}={v:.4f}" for k, v in ref.score_breakdown.items() if k != "backend_is_lexical_fallback"
            )
            if compact:
                block.append(f"Score Breakdown: {compact}")
            if ref.score_breakdown.get("backend_is_lexical_fallback", 0.0) > 0:
                block.append("Retrieval Backend: lexical fallback (install CLIP dependencies for true multimodal retrieval)")
            else:
                block.append(f"Retrieval Backend: {backend_name}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _write_retrieval_log(
    retrieval_log_dir: Path | None,
    *,
    question: str,
    image_paths: Sequence[str],
    top_k: int,
    backend_name: str,
    formatted_output: str,
    refs,
) -> None:
    if retrieval_log_dir is None:
        return

    logs_dir = Path(retrieval_log_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"windchill_clip_retrieval_{ts}_{uuid4().hex[:8]}.json"

    payload = {
        "timestamp": ts,
        "question": question,
        "image_paths": list(image_paths),
        "top_k": top_k,
        "backend_name": backend_name,
        "formatted_output": formatted_output,
        "references": [
            {
                "canonical_id": ref.canonical_id,
                "model": ref.model,
                "program": ref.program,
                "description": ref.description,
                "step_path": ref.step_path,
                "reference_image_paths": list(ref.reference_image_paths),
                "step_preview_paths": list(ref.step_preview_paths),
                "score": ref.score,
                "score_breakdown": ref.score_breakdown,
            }
            for ref in refs
        ],
    }
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


agent_chat_model = _build_openai_model(default_agent_thinking_model_str)

windchill_clip_retrieval_agent = Agent(
    agent_chat_model,
    deps_type=WindchillClipRetrievalDeps,
    system_prompt=(
        "You are the Windchill CLIP Retrieval Agent.\n"
        "Use your retrieval tool to fetch the most relevant Windchill multimodal reference packet.\n"
        "The current query may include active image paths supplied in your deps.\n"
        "Return the retrieved reference packet directly.\n"
        "If nothing relevant is found, say that no Windchill references were found."
    ),
)


@windchill_clip_retrieval_agent.tool
def windchill_clip_retrieval(ctx: RunContext[WindchillClipRetrievalDeps], question: str) -> str:
    """Retrieve Windchill multimodal references using the current text query and active image paths."""
    refs = ctx.deps.windchill_deps.search_references(
        question,
        top_k=ctx.deps.top_k,
        image_paths=ctx.deps.active_query_image_paths,
    )

    backend_name = ctx.deps.windchill_deps.reference_store._backend_name
    formatted_output = _format_reference_results(refs, backend_name)

    _write_retrieval_log(
        ctx.deps.retrieval_log_dir,
        question=question,
        image_paths=ctx.deps.active_query_image_paths,
        top_k=ctx.deps.top_k or ctx.deps.windchill_deps.top_k,
        backend_name=backend_name,
        formatted_output=formatted_output,
        refs=refs,
    )
    return formatted_output
