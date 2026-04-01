from __future__ import annotations

import shutil

from dataclasses import dataclass
from pathlib import Path

from phame.haystack.windchill_rag import render_step_views_to_svg_png


@dataclass(slots=True)
class StepRenderArtifacts:
    step_path: Path
    render_dir: Path
    png_by_view: dict[str, str]
    svg_by_view: dict[str, str]

    def ordered_pngs(self) -> list[tuple[str, str]]:
        ordered_views = ("top", "front", "side", "snapshot")
        return [(view, self.png_by_view[view]) for view in ordered_views if view in self.png_by_view]


def render_step_artifacts(
    step_path: str | Path,
    *,
    output_root: str | Path,
    request_iteration: int | None = None,
    force: bool = True,
) -> StepRenderArtifacts:
    step_path = Path(step_path).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()

    if request_iteration is None:
        render_dir = output_root / step_path.stem
    else:
        render_dir = output_root / f"request_{request_iteration:03d}" / step_path.stem
    render_dir.mkdir(parents=True, exist_ok=True)

    png_paths, svg_paths = render_step_views_to_svg_png(
        step_path=step_path,
        output_dir=render_dir,
        force=force,
    )

    png_by_view = {Path(path).stem.lower(): path for path in png_paths}
    svg_by_view = {Path(path).stem.lower(): path for path in svg_paths}

    if "iso" in png_by_view:
        snapshot_png = render_dir / "snapshot.png"
        snapshot_svg = render_dir / "snapshot.svg"
        shutil.copyfile(png_by_view["iso"], snapshot_png)
        if "iso" in svg_by_view:
            shutil.copyfile(svg_by_view["iso"], snapshot_svg)
            svg_by_view["snapshot"] = str(snapshot_svg)
        png_by_view["snapshot"] = str(snapshot_png)

    return StepRenderArtifacts(
        step_path=step_path,
        render_dir=render_dir,
        png_by_view=png_by_view,
        svg_by_view=svg_by_view,
    )
