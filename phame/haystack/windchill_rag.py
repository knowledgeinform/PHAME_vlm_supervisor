from __future__ import annotations

"""
Windchill multimodal retrieval built around small "part cards".

Each Windchill example is represented as a compact multimodal reference packet:
- CSV/tabular fields such as model, program, and free-text description
- one or more standalone PNG/JPG reference images
- a STEP asset path
- optional STEP-derived preview renders generated offline

Step-by-step pipeline:
1. Resolve the Windchill export directory and CSV file.
2. Load the CSV rows and canonicalize each part name into a stable part-card id.
3. Walk the export directory to find matching STEP files and reference images.
4. For each row, build structured text views:
   - a "part card" text block with front-end tokens
   - a simpler tabular text block
5. If a STEP file exists, optionally render canonical SVG views and rasterize them
   to PNG so the geometry can participate in image-space retrieval.
6. Build a `WindchillReference` object for each part card and collect them into a
   `WindchillReferenceCatalog`.
7. Lazily initialize a frozen CLIP/SigLIP-style encoder the first time retrieval
   is requested.
8. Embed three retrieval branches for each part card:
   - CSV-derived text views (part-card text and tabular text)
   - standalone reference images discovered in the export directory
   - STEP-derived PNG renders when a STEP file is available
9. At query time, accept user text, user image paths, or both, and score each part
   card with weighted score fusion across all three source branches in the shared
   embedding space.
10. Fall back to lexical token overlap if CLIP dependencies are unavailable.
11. Return the highest-scoring part cards formatted for the Windchill designer and
   Windchill CAD generation agents.

This module intentionally keeps indexing light-weight and in-memory. With only a
small number of Windchill packets, it is simpler and more transparent to build the
embedding index lazily on first use than to maintain a heavier external index.
"""

import argparse
import csv
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError
import yaml

from phame.config import load_default_config


cfg = load_default_config()


def _default_multimodal_model(model_name: str) -> str:
    lowered = (model_name or "").lower()
    if "clip" in lowered or "siglip" in lowered:
        return model_name
    return "clip-ViT-B-32"


def _candidate_model_names(model_name: str) -> list[str]:
    canonical = _default_multimodal_model(model_name)
    lowered = canonical.lower()
    candidates = [canonical]

    aliases = {
        "clip-vit-b-32": "openai/clip-vit-base-patch32",
        "clip-vit-l-14": "openai/clip-vit-large-patch14",
        "siglip-base-patch16-224": "google/siglip-base-patch16-224",
    }

    alias = aliases.get(lowered)
    if alias and alias not in candidates:
        candidates.append(alias)

    return candidates


DEFAULT_WINDCHILL_PERSIST = cfg.windchill_chroma_persist
DEFAULT_WINDCHILL_EXPORT_DIR = cfg.windchill_export_dir
DEFAULT_WINDCHILL_EMBED_MODEL = _default_multimodal_model(cfg.windchill_embedding_model)
DEFAULT_WINDCHILL_TOP_K = cfg.windchill_top_k
DEFAULT_STEP_RENDER_DIRNAME = "_windchill_step_renders"


_FEATURE_PHRASES = {
    "single slice": "shape_single_slice",
    "slice": "shape_slice",
    "end plate": "shape_end_plate",
    "plate": "shape_plate",
    "blank": "shape_blank",
    "spaceclaim": "origin_spaceclaim",
    "housing": "shape_housing",
    "enclosed box": "shape_enclosed_box",
    "box": "shape_box",
    "block": "shape_block",
    "bracket": "shape_bracket",
    "baseplate": "iface_baseplate",
    "board mount": "iface_board_mount",
    "board attachment": "iface_board_mount",
    "bookbolt": "iface_bookbolt",
    "connector launch": "iface_connector_launch",
    "lid": "iface_lid",
    "enclosure": "iface_enclosure",
    "enclosure mount": "iface_enclosure_mount",
    "clearance hole": "hole_clearance",
    "clearance holes": "hole_clearance",
    "through hole": "hole_through",
    "through holes": "hole_through",
    "thru hole": "hole_through",
    "thru holes": "hole_through",
    "tapped hole": "hole_tapped",
    "tapped holes": "hole_tapped",
    "blind tapped": "hole_blind_tapped",
    "countersunk": "hole_countersunk",
    "slotted": "hole_slotted",
    "rectangular pattern": "pattern_rectangular",
    "square pattern": "pattern_square",
    "regular pattern": "pattern_regular",
    "irregular pattern": "pattern_irregular",
    "partially complete": "status_partial",
}

_FASTENER_RE = re.compile(r"(?i)(#\d+|m\d+|[0-9]+/[0-9]+-[0-9]+)")
_DIMENSION_RE = re.compile(
    r"(?ix)"
    r"(?P<value>\d+(?:\.\d+)?)"
    r"\s*"
    r"(?P<unit>inch(?:es)?|inches|inch|in\.?|mm|cm|ft|feet)"
)


def canonicalize_windchill_name(name: str | None) -> str:
    stem = Path(str(name or "").strip()).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem


def _normalize_free_text(text: str | None) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "").strip())
    return cleaned


def _normalize_token(value: str) -> str:
    return canonicalize_windchill_name(value)


def _tokenize_identifier(text: str | None) -> list[str]:
    normalized = _normalize_token(text or "")
    if not normalized:
        return []
    return [tok for tok in normalized.split("_") if tok]


def _extract_feature_tokens(text: str) -> list[str]:
    lowered = text.lower()
    found = {token for phrase, token in _FEATURE_PHRASES.items() if phrase in lowered}
    return sorted(found)


def _extract_fastener_tokens(text: str) -> list[str]:
    tokens: set[str] = set()
    for match in _FASTENER_RE.finditer(text):
        raw = match.group(1).lower()
        raw = raw.replace("#", "num_").replace("/", "_").replace("-", "_")
        tokens.add(f"fastener_{raw}")
    return sorted(tokens)


def _extract_dimension_tokens(text: str) -> list[str]:
    tokens: set[str] = set()
    for match in _DIMENSION_RE.finditer(text):
        value = match.group("value").replace(".", "p")
        unit = match.group("unit").lower().replace(".", "")
        if unit == "feet":
            unit = "ft"
        elif unit == "inches":
            unit = "inch"
        tokens.add(f"dim_{value}_{unit}")
    return sorted(tokens)


def build_part_card_tokens(model: str, program: str, description: str) -> tuple[str, ...]:
    tokens: set[str] = set()
    tokens.add(f"program_{_normalize_token(program)}")
    tokens.update(f"modeltok_{tok}" for tok in _tokenize_identifier(model))
    tokens.update(_extract_feature_tokens(description))
    tokens.update(_extract_fastener_tokens(description))
    tokens.update(_extract_dimension_tokens(description))
    return tuple(sorted(tok for tok in tokens if tok and tok != "program_"))


def build_part_card_text(model: str, program: str, description: str, tokens: Sequence[str]) -> str:
    return "\n".join(
        [
            "[PART_CARD]",
            f"[MODEL] {_normalize_free_text(model)}",
            f"[PROGRAM] {_normalize_free_text(program)}",
            f"[TOKENS] {' '.join(tokens)}",
            f"[DESCRIPTION] {_normalize_free_text(description)}",
        ]
    )


def build_tabular_text(model: str, program: str, description: str) -> str:
    return "\n".join(
        [
            "[TABULAR_ROW]",
            f"[MODEL] {_normalize_free_text(model)}",
            f"[PROGRAM] {_normalize_free_text(program)}",
            f"[DESCRIPTION] {_normalize_free_text(description)}",
        ]
    )


def build_query_text(user_request: str) -> str:
    normalized = _normalize_free_text(user_request)
    tokens = build_part_card_tokens("query_part", "user_request", normalized)
    return "\n".join(
        [
            "[USER_REQUEST]",
            f"[TOKENS] {' '.join(tokens)}",
            f"[REQUEST] {normalized}",
        ]
    )


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def _mean_pool(vecs: np.ndarray) -> np.ndarray:
    if vecs.ndim == 1:
        vecs = vecs[None, :]
    pooled = vecs.mean(axis=0, keepdims=True)
    return _normalize_rows(pooled)[0]


@dataclass(frozen=True, slots=True)
class StepRenderView:
    """Defines one canonical camera/projection configuration for STEP preview export."""

    name: str
    projection_dir: tuple[float, float, float]
    width: int = 768
    height: int = 768
    margin_left: int = 20
    margin_top: int = 20
    show_axes: bool = False
    stroke_width: float = 0.35
    stroke_color: tuple[int, int, int] = (20, 20, 20)
    hidden_color: tuple[int, int, int] = (170, 170, 170)
    show_hidden: bool = False


DEFAULT_STEP_RENDER_VIEWS: tuple[StepRenderView, ...] = (
    StepRenderView(name="iso", projection_dir=(0.5, 0.5, 0.5)),
    StepRenderView(name="front", projection_dir=(0.0, 0.0, 1.0)),
    StepRenderView(name="side", projection_dir=(1.0, 0.0, 0.0)),
    StepRenderView(name="top", projection_dir=(0.0, 1.0, 0.0)),
)


class FrozenMultimodalEncoder:
    """Minimal interface for frozen multimodal encoders used by the retrieval layer."""

    backend_name: str
    model_name: str

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformersClipEncoder(FrozenMultimodalEncoder):
    """CLIP-style encoder backed by `sentence-transformers` for text and image inputs."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.backend_name = "sentence_transformers"

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        images = [_load_pil_image(path) for path in image_paths]
        vecs = self.model.encode(
            images,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class TransformersClipEncoder(FrozenMultimodalEncoder):
    """CLIP/SigLIP encoder backed directly by Hugging Face `transformers`."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.model_name = model_name
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.backend_name = "transformers"

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.processor(
                text=list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            features = self.model.get_text_features(**inputs)
        return _normalize_rows(features.detach().cpu().numpy())

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        images = [_load_pil_image(path) for path in image_paths]
        with self.torch.no_grad():
            inputs = self.processor(images=images, return_tensors="pt")
            features = self.model.get_image_features(**inputs)
        return _normalize_rows(features.detach().cpu().numpy())


def build_frozen_multimodal_encoder(model_name: str) -> FrozenMultimodalEncoder:
    last_errors: list[str] = []
    for candidate in _candidate_model_names(model_name):
        try:
            return SentenceTransformersClipEncoder(candidate)
        except Exception as exc:
            last_errors.append(
                f"sentence-transformers backend failed for {candidate!r}: {type(exc).__name__}: {exc}"
            )

        try:
            return TransformersClipEncoder(candidate)
        except Exception as exc:
            last_errors.append(
                f"transformers backend failed for {candidate!r}: {type(exc).__name__}: {exc}"
            )

    raise RuntimeError(
        "Unable to build a frozen multimodal encoder. "
        "Install `sentence-transformers` or `transformers` + `torch`, and use a CLIP/SigLIP model. "
        f"Attempted model: {model_name!r}. Details: {' | '.join(last_errors)}"
    )


def _load_pil_image(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError(f"Failed to read image for CLIP encoding: {path}") from exc


def _step_render_output_dir(export_root: Path, canonical_id: str) -> Path:
    return export_root / DEFAULT_STEP_RENDER_DIRNAME / canonical_id


def _svg_to_png_with_playwright(
    *,
    svg_path: str | Path,
    png_path: str | Path,
    width: int,
    height: int,
) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        raise RuntimeError(
            "Playwright is not available for STEP SVG rasterization. Install `playwright` and run "
            "`playwright install chromium` in the target runtime."
        ) from exc

    svg_path = Path(svg_path).expanduser().resolve()
    png_path = Path(png_path).expanduser().resolve()

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                )
                page.goto(svg_path.as_uri(), wait_until="load")
                page.evaluate(
                    """([targetWidth, targetHeight]) => {
                        const root = document.documentElement;
                        if (root && root.tagName && root.tagName.toLowerCase() === "svg") {
                            root.setAttribute("width", String(targetWidth));
                            root.setAttribute("height", String(targetHeight));
                            root.style.width = `${targetWidth}px`;
                            root.style.height = `${targetHeight}px`;
                            root.style.display = "block";
                            root.style.margin = "0";
                            root.style.padding = "0";
                            root.style.background = "transparent";
                        }
                    }""",
                    [width, height],
                )
                page.screenshot(
                    path=str(png_path),
                    clip={"x": 0, "y": 0, "width": width, "height": height},
                    omit_background=True,
                )
            finally:
                browser.close()
    except Exception as exc:
        raise RuntimeError(
            "Playwright failed to rasterize STEP SVG previews. Ensure Chromium is installed via "
            "`playwright install chromium`."
        ) from exc


def _rasterize_step_svg_to_png(
    *,
    svg_path: str | Path,
    png_path: str | Path,
    width: int,
    height: int,
) -> None:
    _svg_to_png_with_playwright(
        svg_path=svg_path,
        png_path=png_path,
        width=width,
        height=height,
    )


def render_step_views_to_svg_png(
    step_path: str | Path,
    output_dir: str | Path,
    views: Sequence[StepRenderView] = DEFAULT_STEP_RENDER_VIEWS,
    force: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """
    Render canonical SVG views from a STEP file via CadQuery and convert them to PNGs.

    The PNGs are intended for downstream CLIP embedding. SVG export is used because it
    is deterministic and works headlessly more reliably than viewer screenshots.
    """
    try:
        import cadquery as cq
    except Exception as exc:
        raise RuntimeError(
            "CadQuery is required to render STEP previews. Install `cadquery` in the target runtime."
        ) from exc

    step_path = Path(step_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not step_path.exists():
        raise FileNotFoundError(f"STEP file not found: {step_path}")

    part = cq.importers.importStep(str(step_path))

    png_paths: list[str] = []
    svg_paths: list[str] = []
    for view in views:
        svg_path = output_dir / f"{view.name}.svg"
        png_path = output_dir / f"{view.name}.png"
        if force or not svg_path.exists():
            part.export(
                str(svg_path),
                opt={
                    "width": view.width,
                    "height": view.height,
                    "marginLeft": view.margin_left,
                    "marginTop": view.margin_top,
                    "projectionDir": view.projection_dir,
                    "showAxes": view.show_axes,
                    "strokeWidth": view.stroke_width,
                    "strokeColor": view.stroke_color,
                    "hiddenColor": view.hidden_color,
                    "showHidden": view.show_hidden,
                },
            )
        if force or not png_path.exists():
            _rasterize_step_svg_to_png(
                svg_path=svg_path,
                png_path=png_path,
                width=view.width,
                height=view.height,
            )
        svg_paths.append(str(svg_path))
        png_paths.append(str(png_path))

    return tuple(png_paths), tuple(svg_paths)


def maybe_render_step_views_to_svg_png(
    step_path: str | Path | None,
    export_root: str | Path,
    canonical_id: str,
    force: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...], str | None]:
    if not step_path:
        return (), (), None

    output_dir = _step_render_output_dir(Path(export_root), canonical_id)
    try:
        pngs, svgs = render_step_views_to_svg_png(
            step_path=step_path,
            output_dir=output_dir,
            force=force,
        )
        return pngs, svgs, None
    except Exception as exc:
        return (), (), f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """Weights used to fuse text-query and image-query similarities into one score."""

    text_query_card_text: float = 0.45
    text_query_tabular: float = 0.30
    text_query_image: float = 0.25
    image_query_card_text: float = 0.20
    image_query_tabular: float = 0.10
    image_query_image: float = 0.70


@dataclass(frozen=True, slots=True)
class WindchillReference:
    """One multimodal Windchill part card used as retrieval output and prompt context."""

    canonical_id: str
    model: str
    program: str
    description: str
    part_card_text: str
    tabular_text: str
    front_end_tokens: tuple[str, ...] = ()
    step_path: str | None = None
    image_path: str | None = None
    reference_image_paths: tuple[str, ...] = ()
    step_preview_paths: tuple[str, ...] = ()
    step_svg_paths: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float | None = None
    score_breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def modalities(self) -> tuple[str, ...]:
        modes = ["tabular"]
        if self.reference_image_paths or self.image_path or self.step_preview_paths:
            modes.append("image")
        if self.step_path:
            modes.append("step")
        return tuple(modes)

    def to_prompt_block(self) -> str:
        lines = [
            f"Model: {self.model or 'unknown'}",
            f"Program: {self.program or 'unknown'}",
            f"Modalities Available: {', '.join(self.modalities)}",
            "Tabular Reference:",
            f"- Description: {self.description or 'unknown'}",
        ]
        if self.front_end_tokens:
            lines.append(f"Part Card Tokens: {' '.join(self.front_end_tokens)}")
        if self.step_path:
            lines.append("STEP Reference:")
            lines.append(f"- Path: {self.step_path}")
        if self.reference_image_paths:
            lines.append("Standalone PNG/JPG References:")
            lines.append(f"- Paths: {', '.join(self.reference_image_paths)}")
        elif self.image_path:
            lines.append("Image Reference:")
            lines.append(f"- Path: {self.image_path}")
        if self.step_preview_paths:
            lines.append(f"STEP Render PNG Paths: {', '.join(self.step_preview_paths)}")
        if self.step_svg_paths:
            lines.append(f"STEP Render SVG Paths: {', '.join(self.step_svg_paths)}")
        if self.score is not None:
            lines.append(f"Similarity Score: {self.score:.4f}")
        return "\n".join(lines)


@dataclass(slots=True)
class WindchillReferenceCatalog:
    """Lookup-friendly collection of Windchill part cards loaded from export assets."""

    refs_by_id: dict[str, WindchillReference]
    refs_by_description: dict[str, WindchillReference]
    ordered_refs: tuple[WindchillReference, ...]

    def lookup(
        self,
        *,
        model: str | None = None,
        description: str | None = None,
    ) -> WindchillReference | None:
        if model:
            ref = self.refs_by_id.get(canonicalize_windchill_name(model))
            if ref is not None:
                return ref
        if description:
            return self.refs_by_description.get(_normalize_free_text(description))
        return None


def _read_metadata(persist_path: str | Path) -> dict[str, Any]:
    metadata_path = Path(persist_path) / "metadata.yaml"
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def resolve_windchill_export_dir(
    export_dir: str | Path | None = None,
    persist_path: str | Path = DEFAULT_WINDCHILL_PERSIST,
) -> Path:
    candidates: list[Path] = []
    if export_dir:
        candidates.append(Path(export_dir))

    metadata = _read_metadata(persist_path)
    csv_file = metadata.get("csv_file")
    if csv_file:
        candidates.append(Path(csv_file).expanduser().resolve().parent)

    persist_parent = Path(persist_path).expanduser().resolve().parent
    candidates.append(persist_parent / "Windchill_Export")
    candidates.append(Path("./chroma_db/Windchill_Export"))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return Path(export_dir or DEFAULT_WINDCHILL_EXPORT_DIR).expanduser()


def resolve_windchill_csv_file(
    export_dir: str | Path | None = None,
    persist_path: str | Path = DEFAULT_WINDCHILL_PERSIST,
) -> Path:
    metadata = _read_metadata(persist_path)
    csv_file = metadata.get("csv_file")
    if csv_file and Path(csv_file).exists():
        return Path(csv_file).expanduser().resolve()

    export_root = resolve_windchill_export_dir(export_dir, persist_path)
    for name in ("Export_Descriptions.csv", "Export Descriptions.csv"):
        candidate = export_root / name
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Unable to locate Windchill CSV in {export_root} or {Path(persist_path) / 'metadata.yaml'}"
    )


def _build_asset_lookup(export_dir: Path) -> dict[str, dict[str, Any]]:
    asset_lookup: dict[str, dict[str, Any]] = {}

    for path in export_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".stp", ".step", ".png", ".jpg", ".jpeg"}:
            continue

        canonical_id = canonicalize_windchill_name(path.name)
        bucket = asset_lookup.setdefault(
            canonical_id,
            {"step_path": None, "image_paths": []},
        )

        suffix = path.suffix.lower()
        if suffix in {".stp", ".step"}:
            bucket["step_path"] = str(path.resolve())
        else:
            bucket["image_paths"].append(str(path.resolve()))

    for bucket in asset_lookup.values():
        bucket["image_paths"] = sorted(set(bucket["image_paths"]))
    return asset_lookup


def load_windchill_reference_catalog(
    export_dir: str | Path | None = None,
    persist_path: str | Path = DEFAULT_WINDCHILL_PERSIST,
) -> WindchillReferenceCatalog:
    csv_path = resolve_windchill_csv_file(export_dir=export_dir, persist_path=persist_path)
    export_root = resolve_windchill_export_dir(export_dir=export_dir, persist_path=persist_path)
    asset_lookup = _build_asset_lookup(export_root)

    refs_by_id: dict[str, WindchillReference] = {}
    refs_by_description: dict[str, WindchillReference] = {}
    ordered_refs: list[WindchillReference] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            model = _normalize_free_text(row.get("Model"))
            program = _normalize_free_text(row.get("Program"))
            description = _normalize_free_text(row.get("Description"))
            canonical_id = canonicalize_windchill_name(model)
            assets = asset_lookup.get(canonical_id, {})
            tokens = build_part_card_tokens(model, program, description)
            image_paths = tuple(str(p) for p in assets.get("image_paths", []))
            step_path = assets.get("step_path")
            step_preview_paths, step_svg_paths, render_error = maybe_render_step_views_to_svg_png(
                step_path=step_path,
                export_root=export_root,
                canonical_id=canonical_id,
                force=False,
            )

            ref = WindchillReference(
                canonical_id=canonical_id,
                model=model,
                program=program,
                description=description,
                part_card_text=build_part_card_text(model, program, description, tokens),
                tabular_text=build_tabular_text(model, program, description),
                front_end_tokens=tokens,
                step_path=step_path,
                image_path=image_paths[0] if image_paths else None,
                reference_image_paths=image_paths,
                step_preview_paths=step_preview_paths,
                step_svg_paths=step_svg_paths,
                metadata={
                    "csv_file": str(csv_path),
                    "export_dir": str(export_root),
                    "reference_image_paths": image_paths,
                    "step_render_error": render_error,
                },
            )

            refs_by_id[canonical_id] = ref
            if description:
                refs_by_description[description] = ref
            ordered_refs.append(ref)

    return WindchillReferenceCatalog(
        refs_by_id=refs_by_id,
        refs_by_description=refs_by_description,
        ordered_refs=tuple(ordered_refs),
    )


def materialize_windchill_step_renders(
    export_dir: str | Path | None = None,
    persist_path: str | Path = DEFAULT_WINDCHILL_PERSIST,
    force: bool = False,
) -> dict[str, Any]:
    catalog = load_windchill_reference_catalog(
        export_dir=export_dir,
        persist_path=persist_path,
    )

    rendered = 0
    skipped = 0
    failed: dict[str, str] = {}
    for ref in catalog.ordered_refs:
        if not ref.step_path:
            skipped += 1
            continue

        pngs, svgs, error = maybe_render_step_views_to_svg_png(
            step_path=ref.step_path,
            export_root=resolve_windchill_export_dir(export_dir, persist_path),
            canonical_id=ref.canonical_id,
            force=force,
        )
        if error:
            failed[ref.canonical_id] = error
        elif pngs or svgs:
            rendered += 1
        else:
            skipped += 1

    return {
        "rendered": rendered,
        "skipped": skipped,
        "failed": failed,
        "output_dir": str(resolve_windchill_export_dir(export_dir, persist_path) / DEFAULT_STEP_RENDER_DIRNAME),
    }


def _lexical_overlap_score(query_tokens: set[str], ref_tokens: Sequence[str], description: str) -> tuple[float, dict[str, float]]:
    ref_token_set = set(ref_tokens)
    overlap = len(query_tokens & ref_token_set)
    normalizer = math.sqrt(max(len(query_tokens), 1) * max(len(ref_token_set), 1))
    token_score = overlap / normalizer if normalizer else 0.0
    keyword_bonus = sum(1.0 for tok in query_tokens if tok in description.lower()) / max(len(query_tokens), 1)
    total = 0.8 * token_score + 0.2 * keyword_bonus
    return total, {
        "lexical_token_overlap": float(token_score),
        "lexical_keyword_bonus": float(keyword_bonus),
    }


@dataclass(slots=True)
class WindchillReferenceStore:
    """
    Lazy in-memory multimodal retrieval store for Windchill part cards.

    The store keeps three aligned embedding tables for the same ordered references:
    - part-card text embeddings
    - tabular text embeddings
    - pooled image embeddings built from reference PNGs and STEP-derived renders

    Query flow:
    1. Load or reuse the `WindchillReferenceCatalog`.
    2. Build the embedding index on first use.
    3. Encode user text and/or user image paths.
    4. Score the query against each embedding table.
    5. Fuse the partial scores with `FusionWeights`.
    6. Return top-k `WindchillReference` objects with score breakdown metadata.
    """

    persist_path: str = DEFAULT_WINDCHILL_PERSIST
    export_dir: str | Path | None = DEFAULT_WINDCHILL_EXPORT_DIR
    embedding_model: str = DEFAULT_WINDCHILL_EMBED_MODEL
    top_k: int = DEFAULT_WINDCHILL_TOP_K
    fusion_weights: FusionWeights = field(default_factory=FusionWeights)
    allow_text_fallback: bool = True

    _catalog: WindchillReferenceCatalog | None = field(default=None, init=False, repr=False)
    _backend_name: str = field(default="uninitialized", init=False, repr=False)
    _fallback_lexical_only: bool = field(default=False, init=False, repr=False)
    _encoder: FrozenMultimodalEncoder | None = field(default=None, init=False, repr=False)
    _part_card_embeddings: np.ndarray | None = field(default=None, init=False, repr=False)
    _tabular_embeddings: np.ndarray | None = field(default=None, init=False, repr=False)
    _image_embeddings: np.ndarray | None = field(default=None, init=False, repr=False)

    def _ensure_catalog(self) -> WindchillReferenceCatalog:
        if self._catalog is None:
            self._catalog = load_windchill_reference_catalog(
                export_dir=self.export_dir,
                persist_path=self.persist_path,
            )
        return self._catalog

    def _ensure_index(self) -> None:
        if self._part_card_embeddings is not None:
            return

        catalog = self._ensure_catalog()
        refs = list(catalog.ordered_refs)
        if not refs:
            self._fallback_lexical_only = True
            self._backend_name = "empty"
            return

        try:
            self._encoder = build_frozen_multimodal_encoder(self.embedding_model)
            self._backend_name = self._encoder.backend_name
        except RuntimeError:
            if not self.allow_text_fallback:
                raise
            self._fallback_lexical_only = True
            self._backend_name = "lexical_fallback"
            return

        self._part_card_embeddings = self._encoder.encode_texts([ref.part_card_text for ref in refs])
        self._tabular_embeddings = self._encoder.encode_texts([ref.tabular_text for ref in refs])

        dim = self._part_card_embeddings.shape[1]
        image_embeddings = np.zeros((len(refs), dim), dtype=np.float32)
        for i, ref in enumerate(refs):
            candidate_paths = [*ref.reference_image_paths, *ref.step_preview_paths]
            if ref.image_path and ref.image_path not in candidate_paths:
                candidate_paths.append(ref.image_path)
            candidate_paths = list(dict.fromkeys(p for p in candidate_paths if Path(p).exists()))
            if not candidate_paths:
                continue
            img_vecs = self._encoder.encode_images(candidate_paths)
            image_embeddings[i] = _mean_pool(img_vecs)
        self._image_embeddings = image_embeddings

    def query(
        self,
        query: str | None = None,
        top_k: int | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> list[WindchillReference]:
        """
        Rank Windchill references by fusing text-query and image-query similarities.

        The retrieval store keeps three aligned embedding tables, one row per
        reference part card:
        - `self._part_card_embeddings`: free-text "part card" descriptions
        - `self._tabular_embeddings`: structured CSV/tabular descriptions
        - `self._image_embeddings`: pooled image embeddings for the reference
          images and STEP-derived preview renders associated with the part

        When a text query is present, it is encoded into one query vector
        `q_text`. The expressions

            self._part_card_embeddings @ q_text
            self._tabular_embeddings @ q_text
            self._image_embeddings @ q_text

        use `@` for matrix multiplication. In this shape, NumPy treats each row
        of the embedding table as one reference vector and computes a dot
        product with the query vector, giving one similarity-like score per
        reference for each modality table.

        When query images are present, they are encoded and mean-pooled into one
        image query vector `q_img`, and the same row-wise dot-product pattern is
        used to score the image query against the three embedding tables.

        The final score for each reference is a weighted sum of these partial
        scores using `FusionWeights`. Concretely:
        - text query contribution:
          `w_ct * card_text + w_tt * tabular + w_it * image`
        - image query contribution:
          `w_ci * card_text + w_ti * tabular + w_ii * image`

        The two contributions are added into `total_scores`, and the top-k
        references are returned with a per-reference `score_breakdown` so the
        caller can inspect how much each modality contributed.
        """
        catalog = self._ensure_catalog()
        refs = list(catalog.ordered_refs)
        if not refs:
            return []

        k = top_k or self.top_k
        self._ensure_index()

        if self._fallback_lexical_only:
            query_tokens = set(build_part_card_tokens("query_part", "user_request", query or ""))
            scored: list[WindchillReference] = []
            for ref in refs:
                total, breakdown = _lexical_overlap_score(query_tokens, ref.front_end_tokens, ref.description)
                breakdown["backend_is_lexical_fallback"] = 1.0
                scored.append(
                    replace(
                        ref,
                        score=float(total),
                        score_breakdown=breakdown,
                    )
                )
            scored.sort(key=lambda ref: ref.score or 0.0, reverse=True)
            return scored[:k]

        if self._encoder is None or self._part_card_embeddings is None or self._tabular_embeddings is None or self._image_embeddings is None:
            raise RuntimeError("Windchill multimodal index was not initialized correctly.")

        n = len(refs)
        total_scores = np.zeros(n, dtype=np.float32)
        score_breakdowns: list[dict[str, float]] = [dict() for _ in range(n)]

        if query:
            q_text = self._encoder.encode_texts([build_query_text(query)])[0]
            text_card_scores = self._part_card_embeddings @ q_text
            tabular_scores = self._tabular_embeddings @ q_text
            image_scores = self._image_embeddings @ q_text

            total_scores += (
                self.fusion_weights.text_query_card_text * text_card_scores
                + self.fusion_weights.text_query_tabular * tabular_scores
                + self.fusion_weights.text_query_image * image_scores
            )
            for i in range(n):
                score_breakdowns[i]["text_query_card_text"] = float(text_card_scores[i])
                score_breakdowns[i]["text_query_tabular"] = float(tabular_scores[i])
                score_breakdowns[i]["text_query_image"] = float(image_scores[i])

        if image_paths:
            q_img = _mean_pool(self._encoder.encode_images(image_paths))
            image_to_card_scores = self._part_card_embeddings @ q_img
            image_to_tabular_scores = self._tabular_embeddings @ q_img
            image_to_image_scores = self._image_embeddings @ q_img

            total_scores += (
                self.fusion_weights.image_query_card_text * image_to_card_scores
                + self.fusion_weights.image_query_tabular * image_to_tabular_scores
                + self.fusion_weights.image_query_image * image_to_image_scores
            )
            for i in range(n):
                score_breakdowns[i]["image_query_card_text"] = float(image_to_card_scores[i])
                score_breakdowns[i]["image_query_tabular"] = float(image_to_tabular_scores[i])
                score_breakdowns[i]["image_query_image"] = float(image_to_image_scores[i])

        ranked_idx = np.argsort(total_scores)[::-1][:k]
        out: list[WindchillReference] = []
        for idx in ranked_idx:
            breakdown = score_breakdowns[idx]
            breakdown["total_score"] = float(total_scores[idx])
            breakdown["backend_is_lexical_fallback"] = 0.0
            out.append(
                replace(
                    refs[idx],
                    score=float(total_scores[idx]),
                    score_breakdown=breakdown,
                )
            )
        return out

    def format(
        self,
        query: str | None,
        top_k: int | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> str:
        refs = self.query(query=query, top_k=top_k, image_paths=image_paths)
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
                    block.append(f"Retrieval Backend: {self._backend_name}")
            blocks.append("\n".join(block))
        return "\n\n".join(blocks)


def build_windchill_reference_store(
    persist_path: str = DEFAULT_WINDCHILL_PERSIST,
    export_dir: str | Path | None = DEFAULT_WINDCHILL_EXPORT_DIR,
    embedding_model: str = DEFAULT_WINDCHILL_EMBED_MODEL,
    top_k: int = DEFAULT_WINDCHILL_TOP_K,
) -> WindchillReferenceStore:
    return WindchillReferenceStore(
        persist_path=persist_path,
        export_dir=export_dir,
        embedding_model=_default_multimodal_model(embedding_model),
        top_k=top_k,
    )


def main() -> None:
    """Offline utility for precomputing STEP-derived SVG and PNG preview assets."""

    parser = argparse.ArgumentParser(description="Build offline STEP SVG/PNG renders for Windchill part cards.")
    parser.add_argument(
        "--export_dir",
        type=str,
        default=DEFAULT_WINDCHILL_EXPORT_DIR,
        help="Directory containing Windchill CSV, STEP, and image assets.",
    )
    parser.add_argument(
        "--persist_path",
        type=str,
        default=DEFAULT_WINDCHILL_PERSIST,
        help="Windchill metadata/persist path used to resolve the export dir and CSV metadata.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render SVG and PNG files even if they already exist.",
    )
    args = parser.parse_args()

    summary = materialize_windchill_step_renders(
        export_dir=args.export_dir,
        persist_path=args.persist_path,
        force=args.force,
    )
    print("Windchill STEP render summary:")
    print(f"  rendered: {summary['rendered']}")
    print(f"  skipped: {summary['skipped']}")
    print(f"  output_dir: {summary['output_dir']}")
    if summary["failed"]:
        print("  failures:")
        for key, value in summary["failed"].items():
            print(f"    - {key}: {value}")


if __name__ == "__main__":
    main()
