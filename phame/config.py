from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"


@dataclass(frozen=True, slots=True)
class DefaultConfig:
    chroma_persist: str
    cadquery_examples_chroma_persist: str
    windchill_chroma_persist: str
    windchill_export_dir: str
    librarian_embedding_model: str
    cadquery_examples_embedding_model: str
    windchill_embedding_model: str
    supervisor_chat_model: str
    librarian_chat_model: str
    plan_designer_chat_model: str
    plan_critic_chat_model: str
    windchill_designer_chat_model: str
    windchill_critic_chat_model: str
    cad_generation_chat_model: str
    cad_fixing_chat_model: str
    windchill_cad_generation_chat_model: str
    windchill_cad_fixing_chat_model: str
    cad_generation_agent_type: str
    force_windchill_mode: bool
    solidworks_macro_examples: tuple[str, ...]
    windchill_top_k: int
    log_level: str
    log_wrap_col: int
    chat_vlm_input_model: str
    chat_vlm_vision_critic_model: str
    chat_vlm_feedback_model: str
    chat_vlm_max_critic_loops: int

    @property
    def embed_model(self) -> str:
        return self.librarian_embedding_model

    @property
    def chat_model(self) -> str:
        return self.supervisor_chat_model


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a top-level mapping: {path}")
    return data


def _get_str(raw: dict[str, Any], key: str, default: str, *fallback_keys: str) -> str:
    for candidate in (key, *fallback_keys):
        if candidate in raw:
            return str(raw[candidate])
    return default


def load_default_config(path: str | Path = DEFAULT_CONFIG_PATH) -> DefaultConfig:
    cfg_path = Path(path)
    raw = _read_yaml(cfg_path)

    solidworks_examples = raw.get("SOLIDWORKS_MACRO_EXAMPLES", ["./solidworks/human_gen_examples"])
    if not isinstance(solidworks_examples, list):
        raise ValueError("SOLIDWORKS_MACRO_EXAMPLES must be a YAML list")
    log_wrap_col = int(raw.get("LOG_WRAP_COL", 120))

    return DefaultConfig(
        chroma_persist=str(raw.get("CHROMA_PERSIST", "./chroma_db/trusted_refs_sentence-transformers-all-MiniLM-L6-v2")),
        cadquery_examples_chroma_persist=str(
            raw.get("CADQUERY_EXAMPLES_CHROMA_PERSIST", "./chroma_db/cadquery_example_parts/db/")
        ),
        windchill_chroma_persist=str(
            raw.get("WINDCHILL_CHROMA_PERSIST", "./chroma_db/windchill-sentence-transformers-all-MiniLM-L6-v2")
        ),
        windchill_export_dir=str(raw.get("WINDCHILL_EXPORT_DIR", "./chroma_db/Windchill_Export")),
        librarian_embedding_model=_get_str(
            raw,
            "LIBRARIAN_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
            "EMBED_MODEL",
        ),
        cadquery_examples_embedding_model=_get_str(
            raw,
            "CADQUERY_EXAMPLES_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
            "EMBED_MODEL",
        ),
        windchill_embedding_model=_get_str(
            raw,
            "WINDCHILL_EMBEDDING_MODEL",
            "clip-ViT-B-32",
            "LIBRARIAN_EMBEDDING_MODEL",
            "EMBED_MODEL",
        ),
        supervisor_chat_model=_get_str(
            raw,
            "SUPERVISOR_CHAT_MODEL",
            "@openai-phame-pg/o3",
            "CHAT_MODEL",
        ),
        librarian_chat_model=_get_str(
            raw,
            "LIBRARIAN_CHAT_MODEL",
            "@openai-phame-pg/o3",
            "CHAT_MODEL",
        ),
        plan_designer_chat_model=_get_str(
            raw,
            "PLAN_DESIGNER_CHAT_MODEL",
            "@openai-phame-pg/o3",
            "CHAT_MODEL",
        ),
        plan_critic_chat_model=_get_str(
            raw,
            "PLAN_CRITIC_CHAT_MODEL",
            "@openai-phame-pg/o3",
            "CHAT_MODEL",
        ),
        windchill_designer_chat_model=_get_str(
            raw,
            "WINDCHILL_DESIGNER_CHAT_MODEL",
            _get_str(raw, "PLAN_DESIGNER_CHAT_MODEL", "@openai-phame-pg/o3", "CHAT_MODEL"),
            "CHAT_MODEL",
        ),
        windchill_critic_chat_model=_get_str(
            raw,
            "WINDCHILL_CRITIC_CHAT_MODEL",
            _get_str(raw, "PLAN_CRITIC_CHAT_MODEL", "@openai-phame-pg/o3", "CHAT_MODEL"),
            "CHAT_MODEL",
        ),
        cad_generation_chat_model=_get_str(
            raw,
            "CAD_GENERATION_CHAT_MODEL",
            "@openai-phame-pg/o3",
            "CHAT_MODEL",
        ),
        cad_fixing_chat_model=_get_str(
            raw,
            "CAD_FIXING_CHAT_MODEL",
            "@openai-phame-pg/o3",
            "CHAT_MODEL",
        ),
        windchill_cad_generation_chat_model=_get_str(
            raw,
            "WINDCHILL_CAD_GENERATION_CHAT_MODEL",
            _get_str(raw, "CAD_GENERATION_CHAT_MODEL", "@openai-phame-pg/o3", "CHAT_MODEL"),
            "CHAT_MODEL",
        ),
        windchill_cad_fixing_chat_model=_get_str(
            raw,
            "WINDCHILL_CAD_FIXING_CHAT_MODEL",
            _get_str(raw, "CAD_FIXING_CHAT_MODEL", "@openai-phame-pg/o3", "CHAT_MODEL"),
            "CHAT_MODEL",
        ),
        cad_generation_agent_type=str(raw.get("CAD_GENERATION_AGENT_TYPE", "CADQUERY")),
        force_windchill_mode=bool(raw.get("FORCE_WINDCHILL_MODE", False)),
        solidworks_macro_examples=tuple(str(p) for p in solidworks_examples),
        windchill_top_k=int(raw.get("WINDCHILL_TOP_K", 3)),
        log_level=str(raw.get("LOG_LEVEL", "DEBUG")),
        log_wrap_col=log_wrap_col,
        chat_vlm_input_model=_get_str(
            raw,
            "CHAT_VLM_INPUT_MODEL",
            "@openai-phame-pg/gpt-5.4",
        ),
        chat_vlm_vision_critic_model=_get_str(
            raw,
            "CHAT_VLM_VISION_CRITIC_MODEL",
            _get_str(raw, "CHAT_VLM_INPUT_MODEL", "@openai-phame-pg/gpt-5.4"),
        ),
        chat_vlm_feedback_model=_get_str(
            raw,
            "CHAT_VLM_FEEDBACK_MODEL",
            _get_str(raw, "CHAT_VLM_INPUT_MODEL", "@openai-phame-pg/gpt-5.4"),
        ),
        chat_vlm_max_critic_loops=int(raw.get("CHAT_VLM_MAX_CRITIC_LOOPS", 2)),
    )
