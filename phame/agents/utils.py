from __future__ import annotations
import json
import yaml
import sys
import logging
import re
import textwrap

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Union, Optional, Sequence
from abc import ABC, abstractmethod

from phame.config import load_default_config
from phame.haystack.cad_query_rag import build_query_pipeline
from phame.haystack.windchill_rag import (
    WindchillReference,
    WindchillReferenceStore,
    build_windchill_reference_store,
)
from phame.haystack.trusted_references_rag import make_chroma_document_store

_DEFAULT_CONFIG = load_default_config()

# getting cadquery models
CADQUERY_EXAMPLES_CHROMA_PERSIST = _DEFAULT_CONFIG.cadquery_examples_chroma_persist
CADQUERY_EXAMPLES_EMBED_MODEL = _DEFAULT_CONFIG.cadquery_examples_embedding_model
WINDCHILL_CHROMA_PERSIST = _DEFAULT_CONFIG.windchill_chroma_persist
WINDCHILL_EXPORT_DIR = _DEFAULT_CONFIG.windchill_export_dir
WINDCHILL_EMBED_MODEL = _DEFAULT_CONFIG.windchill_embedding_model
WINDCHILL_TOP_K = _DEFAULT_CONFIG.windchill_top_k
document_store = make_chroma_document_store(CADQUERY_EXAMPLES_CHROMA_PERSIST)
metadata_path = Path(CADQUERY_EXAMPLES_CHROMA_PERSIST) / "metadata.yaml"
if metadata_path.exists():
    with metadata_path.open("r", encoding="utf-8") as fp:
        metadata = yaml.safe_load(fp) or {}
else:
    metadata = {}

indexed_embed_model = metadata.get("embedding_model")
if indexed_embed_model and indexed_embed_model != CADQUERY_EXAMPLES_EMBED_MODEL:
    raise ValueError(
        "CADQuery examples DB embedding model does not match config: "
        f"{indexed_embed_model!r} in {metadata_path} vs "
        f"{CADQUERY_EXAMPLES_EMBED_MODEL!r} in default_config.yaml. "
        "Rebuild the DB or update the config so they match."
    )

EMBED_MODEL = indexed_embed_model or CADQUERY_EXAMPLES_EMBED_MODEL

cq_rag_pipeline = build_query_pipeline(document_store, EMBED_MODEL)



@dataclass(frozen=True, slots=True)
class ExampleFile:
    """A single example file loaded from disk."""
    path: Path
    content: str

@dataclass(frozen=True, slots=True)
class ExampleCQFile:
    """A single example file loaded from disk."""
    description: str
    code: str

## Use this if there is any need for abstraction between Cad Generation classes
@dataclass 
class CadGenerationAgentDeps(ABC):
    
    @abstractmethod
    def load_examples(self) -> list[ExampleFile]:
        """Return the examples this CAD agent should use as reference."""
        raise NotImplementedError
    
@dataclass(slots=True)
class CadQueryGenDeps(CadGenerationAgentDeps):

    def load_examples(self, design: str, top_k: int=3) -> list[ExampleCQFile]:

        result = cq_rag_pipeline.run(
            {
                "text_embedder": {"text": design},  # must be string
                "retriever": {"top_k": top_k},
            }
        )
        docs = result["retriever"]["documents"]

        out = []
        for d in docs:
            out.append(ExampleCQFile(description=d.content, code=d.meta['cad_code']))

        return out


@dataclass(slots=True)
class WindchillDeps:
    reference_store: WindchillReferenceStore
    top_k: int = WINDCHILL_TOP_K

    def search_references(
        self,
        design: str,
        top_k: int | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> list[WindchillReference]:
        return self.reference_store.query(
            query=design,
            top_k=top_k or self.top_k,
            image_paths=image_paths,
        )

    def format_references(
        self,
        design: str,
        top_k: int | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> str:
        return self.reference_store.format(
            query=design,
            top_k=top_k or self.top_k,
            image_paths=image_paths,
        )


@dataclass(slots=True)
class WindchillCadGenDeps(CadGenerationAgentDeps):
    cadquery_deps: CadQueryGenDeps
    windchill_deps: WindchillDeps
    active_query_image_paths: tuple[str, ...] = field(default_factory=tuple)

    def load_examples(self, design: str, top_k: int = 3) -> list[ExampleCQFile]:
        return self.cadquery_deps.load_examples(design, top_k)

    def load_windchill_references(
        self,
        design: str,
        top_k: int | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> list[WindchillReference]:
        return self.windchill_deps.search_references(
            design,
            top_k=top_k,
            image_paths=image_paths or self.active_query_image_paths,
        )

    def format_windchill_references(
        self,
        design: str,
        top_k: int | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> str:
        return self.windchill_deps.format_references(
            design,
            top_k=top_k,
            image_paths=image_paths or self.active_query_image_paths,
        )

@dataclass(slots=True)
class SolidworksExampleDeps(CadGenerationAgentDeps):
    """
    Deps container for a macro/code-generator agent.

    Provide one or more directories containing example files. At runtime,
    the agent/tool can call .load_examples() to read them into memory.
    """

    example_dirs: list[Path] = field(default_factory=list)

    # Optional filters / safety limits
    include_globs: tuple[str, ...] = ("**/*.py",)
    exclude_globs: tuple[str, ...] = ("**/.git/**", "**/__pycache__/**", "**/*.pyc", "**/*.vba", "**/*.bas", "**/*.txt", "**/*.md")
    max_files: int = 50
    max_bytes_per_file: int = 200_000  # ~200 KB per file

    def add_dir(self, path: str | Path) -> None:
        p = Path(path).expanduser().resolve()
        self.example_dirs.append(p)

    def iter_example_paths(self) -> Iterable[Path]:
        """Yield candidate example files from example_dirs applying include/exclude globs."""
        seen: set[Path] = set()

        def excluded(p: Path) -> bool:
            s = p.as_posix()
            for g in self.exclude_globs:
                # cheap-ish glob-like check: use Path.match for patterns
                if p.match(g):
                    return True
            return False

        for d in self.example_dirs:
            d = d.expanduser().resolve()
            if not d.exists() or not d.is_dir():
                continue

            for g in self.include_globs:
                for p in d.glob(g):
                    if not p.is_file():
                        continue
                    p = p.resolve()
                    if p in seen:
                        continue
                    if excluded(p):
                        continue
                    seen.add(p)
                    yield p

    def load_examples(self) -> list[ExampleFile]:
        """
        Read example files into memory (bounded by max_files and max_bytes_per_file).
        """
        out: list[ExampleFile] = []
        for i, p in enumerate(self.iter_example_paths()):
            if i >= self.max_files:
                break
            try:
                data = p.read_bytes()
            except OSError:
                continue

            if len(data) > self.max_bytes_per_file:
                # Skip huge files; you can also truncate instead if you prefer.
                continue

            # Decode with a forgiving strategy; most macros/examples will be utf-8.
            text = data.decode("utf-8", errors="replace")
            out.append(ExampleFile(path=p, content=text))

        return out

    def load_examples_text(self, header: bool = True) -> str:
        """
        Convenience: return a single string blob suitable to inject into prompts.
        """
        examples = self.load_examples()
        parts: list[str] = []
        for ex in examples:
            if header:
                parts.append(f"\n### {ex.path.name}\n")
            parts.append(ex.content)
        return "\n".join(parts).strip()


CadGenAgentDeps = Union[CadQueryGenDeps, SolidworksExampleDeps, WindchillCadGenDeps]

"""
###############################################################################
Event Handler for Logging
###############################################################################

TODO - consider adding a log to file mechanism

"""

from collections.abc import AsyncIterable
from pydantic_ai import (
    AgentStreamEvent,
    PartStartEvent,
    PartEndEvent,
    PartDeltaEvent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ThinkingPart,
    TextPart,
    TextPartDelta,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)
from phame.llm.utils import _dump_obj, pretty_print_ctx_messages, format_ctx_summary, format_message

_AGENT_LOGGERS: dict[str, logging.Logger] = {}
TRACE_LEVEL_NUM = 5
DEFAULT_EVENT_LOG_LEVEL = logging.DEBUG

if not hasattr(logging, "TRACE"):
    logging.addLevelName(TRACE_LEVEL_NUM, "TRACE")

    def trace(self, message, *args, **kwargs):
        if self.isEnabledFor(TRACE_LEVEL_NUM):
            self._log(TRACE_LEVEL_NUM, message, args, **kwargs)

    logging.Logger.trace = trace  # type: ignore[attr-defined]

def _sanitize_logger_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).strip("_") or "agent"

def _resolve_log_level(log_level: int | str | None) -> int:
    if log_level is None:
        return DEFAULT_EVENT_LOG_LEVEL
    if isinstance(log_level, int):
        return log_level

    normalized = str(log_level).strip().upper()
    if normalized == "TRACE":
        return TRACE_LEVEL_NUM

    value = logging.getLevelName(normalized)
    if isinstance(value, int):
        return value

    return DEFAULT_EVENT_LOG_LEVEL

def _get_agent_logger(
    agent_label: str,
    agent_logs_dir: Path | None,
    log_level: int | str | None = None,
) -> logging.Logger | None:
    if agent_logs_dir is None:
        return None

    logs_dir = Path(agent_logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    safe_label = _sanitize_logger_name(agent_label)
    log_file = (logs_dir / f"{safe_label}.log").resolve()
    cache_key = f"{safe_label}:{log_file}"

    if cache_key in _AGENT_LOGGERS:
        _AGENT_LOGGERS[cache_key].setLevel(_resolve_log_level(log_level))
        return _AGENT_LOGGERS[cache_key]

    logger = logging.getLogger(f"phame.agent.{cache_key}")
    logger.setLevel(_resolve_log_level(log_level))
    logger.propagate = False

    handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    logger.addHandler(handler)

    _AGENT_LOGGERS[cache_key] = logger
    return logger

def _format_ctx_messages_for_log(ctx, width: int = 80) -> str:
    msgs = getattr(ctx, "messages", None) or []
    out = [format_ctx_summary(ctx, width=width), f"ctx.messages ({len(msgs)}):"]
    for i, m in enumerate(msgs):
        out.append(f"\n--- message[{i}] ---")
        out.append(format_message(m, width=width))
    return "\n".join(out)

def _wrap_for_log(text: str, width: int = 80) -> str:
    if width <= 0:
        return text
    wrapped: list[str] = []
    for line in str(text).splitlines() or [""]:
        wrapped.append(
            textwrap.fill(
                line,
                width=width,
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
    return "\n".join(wrapped)


def _format_labeled_block(title: str, value, width: int = 80) -> str:
    text = str(value).strip() if value is not None else ""
    if not text:
        text = "(empty)"
    return f"{title}:\n{_wrap_for_log(text, width)}"


def _format_structured_payload_for_log(payload, width: int = 80) -> str:
    normalized = payload if isinstance(payload, str) else _dump_obj(payload)

    if isinstance(normalized, str):
        stripped = normalized.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                normalized = json.loads(stripped)
            except json.JSONDecodeError:
                return _wrap_for_log(normalized, width)
        else:
            return _wrap_for_log(normalized, width)

    if isinstance(normalized, dict):
        keys = set(normalized.keys())

        if {"title", "issues", "rationale", "fix", "plan"}.issubset(keys):
            return "\n\n".join(
                [
                    _format_labeled_block("Title", normalized.get("title"), width),
                    _format_labeled_block("Issues", normalized.get("issues"), width),
                    _format_labeled_block("Rationale", normalized.get("rationale"), width),
                    _format_labeled_block("Fix", normalized.get("fix"), width),
                    _format_labeled_block("Revised Plan", normalized.get("plan"), width),
                ]
            )

        if {"title", "rationale", "plan"}.issubset(keys):
            return "\n\n".join(
                [
                    _format_labeled_block("Title", normalized.get("title"), width),
                    _format_labeled_block("Rationale", normalized.get("rationale"), width),
                    _format_labeled_block("Plan", normalized.get("plan"), width),
                ]
            )

        if {"verdict", "strengths", "issues", "fix_instructions"}.issubset(keys):
            return "\n\n".join(
                [
                    _format_labeled_block("Verdict", normalized.get("verdict"), width),
                    _format_labeled_block("Strengths", normalized.get("strengths"), width),
                    _format_labeled_block("Issues", normalized.get("issues"), width),
                    _format_labeled_block("Fix Instructions", normalized.get("fix_instructions"), width),
                ]
            )

        if {"summary", "alignment", "requested_changes", "next_prompt"}.issubset(keys):
            return "\n\n".join(
                [
                    _format_labeled_block("Summary", normalized.get("summary"), width),
                    _format_labeled_block("Alignment", normalized.get("alignment"), width),
                    _format_labeled_block("Requested Changes", normalized.get("requested_changes"), width),
                    _format_labeled_block("Next Prompt", normalized.get("next_prompt"), width),
                ]
            )

        return json.dumps(normalized, indent=2, ensure_ascii=False)

    if isinstance(normalized, list):
        return json.dumps(normalized, indent=2, ensure_ascii=False)

    return _wrap_for_log(str(normalized), width)


def log_agent_note(
    agent_label: str,
    agent_logs_dir: Path | str | None,
    heading: str,
    body: str,
    *,
    log_level: int | str | None = None,
    entry_level: int | str = logging.INFO,
) -> None:
    logs_dir = Path(agent_logs_dir) if agent_logs_dir else None
    logger = _get_agent_logger(agent_label, logs_dir, log_level=log_level)
    if logger is None:
        return
    logger.log(_resolve_log_level(entry_level), "%s %s:\n%s", agent_label, heading, body)


def _pending_tool_name(event) -> str | None:
    if isinstance(event, FunctionToolCallEvent):
        return getattr(event.part, "tool_name", None)
    if isinstance(event, PartEndEvent) and isinstance(event.part, ToolCallPart):
        return getattr(event.part, "tool_name", None)
    return None


def _flush_delta_buffers(
    logger: logging.Logger | None,
    agent_label: str,
    delta_buffers: dict[str, str],
    tool_name: str | None = None,
    wrap_col: int = 80,
) -> None:
    if not logger:
        for k in delta_buffers:
            delta_buffers[k] = ""
        return

    if delta_buffers["text"]:
        logger.debug("%s text stream:\n%s", agent_label, _wrap_for_log(delta_buffers["text"], wrap_col))
        logger.trace("%s text stream repr: %r", agent_label, delta_buffers["text"])
        delta_buffers["text"] = ""

    if delta_buffers["thinking"]:
        logger.debug("%s thinking stream:\n%s", agent_label, _wrap_for_log(delta_buffers["thinking"], wrap_col))
        logger.trace("%s thinking stream repr: %r", agent_label, delta_buffers["thinking"])
        delta_buffers["thinking"] = ""

    if delta_buffers["tool_args"]:
        label = "final result payload" if tool_name == "final_result" else "tool args"
        if tool_name and tool_name != "final_result":
            label = f"tool args ({tool_name})"
        logger.debug(
            "%s %s:\n%s",
            agent_label,
            label,
            _format_structured_payload_for_log(delta_buffers["tool_args"], wrap_col),
        )
        logger.trace("%s tool args stream repr: %r", agent_label, delta_buffers["tool_args"])
        delta_buffers["tool_args"] = ""

def build_on_events(
    agent_label: str,
    agent_logs_dir: Path | str | None = None,
    log_level: int | str | None = None,
    wrap_col: int = 80,
):
    logs_dir = Path(agent_logs_dir) if agent_logs_dir else None

    async def _on_events(ctx, event_stream: AsyncIterable[AgentStreamEvent]):
        await on_events(
            ctx,
            event_stream,
            agent_label=agent_label,
            agent_logs_dir=logs_dir,
            log_level=log_level,
            wrap_col=wrap_col,
        )
    return _on_events

async def on_events(
    ctx,
    event_stream: AsyncIterable[AgentStreamEvent],
    agent_label: str = "supervisor",
    agent_logs_dir: Path | None = None,
    log_level: int | str | None = None,
    wrap_col: int = 80,
):
    logger = _get_agent_logger(agent_label, agent_logs_dir, log_level=log_level)
    delta_buffers = {"text": "", "thinking": "", "tool_args": ""}

    async for e in event_stream:
        if not isinstance(e, PartDeltaEvent):
            _flush_delta_buffers(
                logger,
                agent_label,
                delta_buffers,
                tool_name=_pending_tool_name(e),
                wrap_col=wrap_col,
            )

        if isinstance(e, FunctionToolCallEvent):
            print(f"\n[{agent_label} tool-call] {e.part.tool_name} args={e.part.args}", flush=True)
            pretty_print_ctx_messages(ctx)
            if logger:
                logger.info("%s tool-call %s", agent_label, e.part.tool_name)
                logger.debug(
                    "%s tool-call args:\n%s",
                    agent_label,
                    _format_structured_payload_for_log(e.part.args, wrap_col),
                )
                logger.debug("%s ctx summary:\n%s", agent_label, format_ctx_summary(ctx, width=wrap_col))
                logger.trace("%s ctx dump:\n%s", agent_label, _format_ctx_messages_for_log(ctx, width=wrap_col))
                logger.trace("%s raw-event=%r", agent_label, e)
            
        elif isinstance(e, FunctionToolResultEvent):
            print(f"\n[{agent_label} tool-result] {e.tool_call_id}", flush=True)
            pretty_print_ctx_messages(ctx)
            if logger:
                tool_name = getattr(e.result, "tool_name", None)
                tool_suffix = f" ({tool_name})" if tool_name else ""
                logger.info("%s tool-result %s%s", agent_label, e.tool_call_id, tool_suffix)
                logger.debug(
                    "%s tool-result payload:\n%s",
                    agent_label,
                    _format_structured_payload_for_log(e.result.content, wrap_col),
                )
                if e.content is not None:
                    logger.debug(
                        "%s tool-result follow-up content:\n%s",
                        agent_label,
                        _format_structured_payload_for_log(e.content, wrap_col),
                    )
                logger.debug("%s ctx summary:\n%s", agent_label, format_ctx_summary(ctx, width=wrap_col))
                logger.trace("%s ctx dump:\n%s", agent_label, _format_ctx_messages_for_log(ctx, width=wrap_col))
                logger.trace("%s raw-event=%r", agent_label, e)
            
        elif isinstance(e, PartDeltaEvent):        
            if isinstance(e.delta, TextPartDelta):
                sys.stdout.write(e.delta.content_delta)
                sys.stdout.flush()
                delta_buffers["text"] += e.delta.content_delta
                if logger:
                    logger.trace("%s text-delta-chunk len=%d", agent_label, len(e.delta.content_delta))
            elif isinstance(e.delta, ThinkingPartDelta):
                # print(f"\n[Thinking...] {e}", flush=True)
                sys.stdout.write(e.delta.content_delta)
                delta_buffers["thinking"] += e.delta.content_delta
                if logger:
                    logger.trace("%s thinking-delta-chunk len=%d", agent_label, len(e.delta.content_delta))
            elif isinstance(e.delta, ToolCallPartDelta):
                sys.stdout.write(e.delta.args_delta)
                delta_buffers["tool_args"] += e.delta.args_delta
                if logger:
                    logger.trace("%s tool-args-delta-chunk len=%d", agent_label, len(e.delta.args_delta))
            else:
                print(f"\n[Unhandled PartDeltaEvent SubType] {e.delta}", flush=True)
                if logger:
                    logger.info("%s unhandled PartDeltaEvent", agent_label)
                    logger.trace("%s unhandled PartDeltaEvent %r", agent_label, e.delta)
                
        elif isinstance(e, PartEndEvent):
            if isinstance(e.part, ThinkingPart):
                print(f"\n[Done Thinking.]\n {e}", flush=True)
                if logger:
                    logger.info("%s done-thinking", agent_label)
                    logger.trace("%s done-thinking event=%r", agent_label, e)
            elif isinstance(e.part, TextPart):
                if logger:
                    logger.info("%s text-part-end", agent_label)
                    logger.trace("%s text-part-end event=%r", agent_label, e)
            elif isinstance(e.part, ToolCallPart):
                print(f"\n{agent_label} is calling tool: {e.part.tool_name}", flush=True)
                if logger:
                    logger.info("%s calling tool: %s", agent_label, e.part.tool_name)
                    logger.trace("%s raw-event=%r", agent_label, e)
            elif hasattr(e.part, "content"):
                if logger:
                    logger.info("%s content-part-end %s", agent_label, e.part.__class__.__name__)
                    logger.trace("%s content-part-end event=%r", agent_label, e)
            else:
                print(f"\n[Unhandled PartEndEvent SubType] {e.part}", flush=True)
                if logger:
                    logger.info("%s unhandled PartEndEvent", agent_label)
                    logger.trace("%s unhandled PartEndEvent %r", agent_label, e.part)
            
        elif isinstance(e, PartStartEvent):
            print(f"\n[{agent_label}-start] {e.part.id}", flush=True)
            pretty_print_ctx_messages(ctx)
            if logger:
                logger.info("%s start %s", agent_label, e.part.id)
                logger.debug("%s ctx summary:\n%s", agent_label, format_ctx_summary(ctx, width=wrap_col))
                logger.trace("%s ctx dump:\n%s", agent_label, _format_ctx_messages_for_log(ctx, width=wrap_col))
                logger.trace("%s raw-event=%r", agent_label, e)
            
        elif isinstance(e, FinalResultEvent):
            print(f"\n[{agent_label}] FinalResultEvent")
            if logger:
                logger.info("%s FinalResultEvent", agent_label)
                logger.debug("%s ctx summary:\n%s", agent_label, format_ctx_summary(ctx, width=wrap_col))
                logger.trace("%s ctx dump:\n%s", agent_label, _format_ctx_messages_for_log(ctx, width=wrap_col))
                logger.trace("%s raw-event=%r", agent_label, e)
            
        else:
            print(f"\n[Unhandled Event Type] {e}", flush=True)
            if logger:
                logger.info("%s unhandled event", agent_label)
                logger.trace("%s unhandled event %r", agent_label, e)

    _flush_delta_buffers(logger, agent_label, delta_buffers, wrap_col=wrap_col)
            
async def on_events_status(ctx, event_stream: AsyncIterable[AgentStreamEvent]):
    async for e in event_stream:
        if isinstance(e, FunctionToolCallEvent):
            print(f"\n[tool-call] {e.part.tool_name} args={e.part.args}", flush=True)
        elif isinstance(e, FunctionToolResultEvent):
            print(f"\n[tool-result] {e.tool_call_id}", flush=True)
        elif isinstance(e, FinalResultEvent):
            print("\n[final-found] (stream text next)", flush=True)


from datetime import datetime
import uuid
from typing import Literal

VALID_CAD_GENERATION_AGENT_TYPES = Literal[
    "CADQUERY",
    "SOLIDWORKS",
    "WINDCHILL_CADQUERY",
]


def generate_project_folder(
    base: str = "./Projects", 
    cad_mode: str = "CADQUERY" ) -> Path:
    # get time as base then create base + unique id
    time_ = datetime.now().strftime("%Y%m%d_%H%M%S")
    pid = f"{time_}_{uuid.uuid4().hex[:8]}"

    # make folders
    p = Path(base) / pid
    p.mkdir(parents=True, exist_ok=False)

    # other folders
    (p / "user_inputs").mkdir() # user inputs + retrieval
    (p / "parts").mkdir() # parts folder
    (p / "logs").mkdir() # system logs
    (p / "agent_logs").mkdir() # per-agent event logs
    (p / "retrieval_logs").mkdir() # retrieval-level logs

    # saving metadata
    with open((p/"metadata.json"), "w", encoding="utf-8") as fp:
        json.dump(
            {
                "created_at": time_,
                "uuid": pid,
                "cad_mode": cad_mode,
                "chroma_persist": CADQUERY_EXAMPLES_CHROMA_PERSIST,
                "embedding_model": EMBED_MODEL,
            },
            fp,
            indent=2,
        )

    # writing user input log
    with open(p / "user_inputs" / "inputs.txt", "w") as fp:
        pass # saves file without writting

    return p


# Factory for CAD Generation_Agents
def build_windchill_deps(
    persist_path: str = WINDCHILL_CHROMA_PERSIST,
    export_dir: str = WINDCHILL_EXPORT_DIR,
    embedding_model: str = WINDCHILL_EMBED_MODEL,
    top_k: int = WINDCHILL_TOP_K,
) -> WindchillDeps:
    return WindchillDeps(
        reference_store=build_windchill_reference_store(
            persist_path=persist_path,
            export_dir=export_dir,
            embedding_model=embedding_model,
            top_k=top_k,
        ),
        top_k=top_k,
    )


def build_cad_deps(mode: VALID_CAD_GENERATION_AGENT_TYPES, **kwargs) -> CadGenAgentDeps:
    if mode == "CADQUERY":
        # return CadQueryGenDeps(**kwargs)
        return CadQueryGenDeps()
    elif mode == "SOLIDWORKS":
        return SolidworksExampleDeps(example_dirs=kwargs['example_dirs'])
    elif mode == "WINDCHILL_CADQUERY":
        windchill_deps = kwargs.get("windchill_deps")
        if windchill_deps is None:
            windchill_deps = build_windchill_deps(
                persist_path=kwargs.get("windchill_persist_path", WINDCHILL_CHROMA_PERSIST),
                export_dir=kwargs.get("windchill_export_dir", WINDCHILL_EXPORT_DIR),
                embedding_model=kwargs.get("windchill_embedding_model", WINDCHILL_EMBED_MODEL),
                top_k=kwargs.get("windchill_top_k", WINDCHILL_TOP_K),
            )
        return WindchillCadGenDeps(
            cadquery_deps=CadQueryGenDeps(),
            windchill_deps=windchill_deps,
        )
    raise ValueError(f"Unsupported CAD generation agent type: {mode}")
