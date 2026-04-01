from __future__ import annotations

import argparse
import sys

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from phame.config import DEFAULT_CONFIG_PATH, load_default_config
from phame.haystack.windchill_rag import (
    DEFAULT_STEP_RENDER_DIRNAME,
    maybe_render_step_views_to_svg_png,
    render_step_views_to_svg_png,
)
from phame.rendering import render_step_artifacts


DEFAULT_ARTIFACT_ROOT = REPO_ROOT / "tests" / "unit" / "artifacts" / "step_render_diagnostics"


def _find_default_step(export_dir: Path) -> Path:
    for suffix in ("*.step", "*.stp"):
        matches = sorted(export_dir.rglob(suffix))
        if matches:
            return matches[0].resolve()
    raise FileNotFoundError(f"No STEP files found under {export_dir}")


def _canonical_id_for(step_path: Path) -> str:
    return step_path.stem.lower().replace(" ", "_")


def _print_paths(label: str, paths: tuple[str, ...]) -> None:
    print(f"{label}:")
    if not paths:
        print("  (none)")
        return
    for path in paths:
        print(f"  - {path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Exercise the STEP -> SVG -> PNG rendering mechanisms used by Windchill retrieval and chat_vlm."
    )
    parser.add_argument("--step", type=str, help="Specific STEP/STP file to test.")
    parser.add_argument(
        "--export-dir",
        type=str,
        default=None,
        help="Override the export directory from the default config.",
    )
    parser.add_argument(
        "--artifact-root",
        type=str,
        default=str(DEFAULT_ARTIFACT_ROOT),
        help="Directory where diagnostic outputs should be written.",
    )
    parser.add_argument(
        "--request-iteration",
        type=int,
        default=1,
        help="Request iteration number used for the final-result render layout.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration of SVG/PNG outputs.",
    )
    args = parser.parse_args()

    cfg = load_default_config()
    export_dir = Path(args.export_dir or cfg.windchill_export_dir).expanduser().resolve()
    step_path = Path(args.step).expanduser().resolve() if args.step else _find_default_step(export_dir)
    artifact_root = Path(args.artifact_root).expanduser().resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    direct_dir = artifact_root / "direct"
    final_dir = artifact_root / "final"
    canonical_id = _canonical_id_for(step_path)

    print("STEP render diagnostics")
    print(f"  config_path: {DEFAULT_CONFIG_PATH}")
    print(f"  export_dir: {export_dir}")
    print(f"  step_path: {step_path}")
    print(f"  canonical_id: {canonical_id}")
    print()

    print("[1] Direct shared renderer")
    try:
        pngs, svgs = render_step_views_to_svg_png(
            step_path=step_path,
            output_dir=direct_dir / step_path.stem,
            force=args.force,
        )
        _print_paths("PNG outputs", pngs)
        _print_paths("SVG outputs", svgs)
    except Exception as exc:
        print(f"Direct render failed: {type(exc).__name__}: {exc}")
    print()

    print("[2] Windchill retrieval wrapper")
    pngs, svgs, error = maybe_render_step_views_to_svg_png(
        step_path=step_path,
        export_root=export_dir,
        canonical_id=canonical_id,
        force=args.force,
    )
    _print_paths("PNG outputs", pngs)
    _print_paths("SVG outputs", svgs)
    print(f"Expected Windchill output dir: {export_dir / DEFAULT_STEP_RENDER_DIRNAME / canonical_id}")
    print(f"Error: {error or '(none)'}")
    print()

    print("[3] Final-result renderer used by chat_vlm")
    try:
        artifacts = render_step_artifacts(
            step_path=step_path,
            output_root=final_dir,
            request_iteration=args.request_iteration,
            force=args.force,
        )
        print(f"Render dir: {artifacts.render_dir}")
        _print_paths("PNG outputs", tuple(artifacts.png_by_view.values()))
        _print_paths("SVG outputs", tuple(artifacts.svg_by_view.values()))
    except Exception as exc:
        print(f"Final-result render failed: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
