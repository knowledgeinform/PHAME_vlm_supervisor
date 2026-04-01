from __future__ import annotations

import importlib.util
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from phame.haystack import windchill_rag
from phame.haystack.windchill_rag import maybe_render_step_views_to_svg_png
from phame.rendering import render_step_artifacts


class TestStepRendering(unittest.TestCase):
    def test_fixture_step_generates_top_front_side_and_snapshot_views(self) -> None:
        if importlib.util.find_spec("cadquery") is None:
            self.skipTest("cadquery is required for fixture-backed STEP rendering tests")
        if importlib.util.find_spec("playwright") is None:
            self.skipTest("playwright is required for fixture-backed STEP rendering tests")

        step_path = Path(__file__).with_name("step_opgrav-housing-slice-3_prt.stp")
        expected_views = ("top", "front", "side", "snapshot")

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = render_step_artifacts(
                step_path=step_path,
                output_root=Path(tmp),
                request_iteration=1,
                force=True,
            )

            self.assertEqual(
                [view for view, _ in artifacts.ordered_pngs()],
                list(expected_views),
            )
            self.assertTrue(artifacts.render_dir.exists())

            for view in expected_views:
                png_path = Path(artifacts.png_by_view[view])
                svg_path = Path(artifacts.svg_by_view[view])
                self.assertTrue(png_path.exists(), f"missing PNG for {view}: {png_path}")
                self.assertTrue(svg_path.exists(), f"missing SVG for {view}: {svg_path}")
                self.assertGreater(png_path.stat().st_size, 0, f"empty PNG for {view}: {png_path}")
                self.assertGreater(svg_path.stat().st_size, 0, f"empty SVG for {view}: {svg_path}")

    def test_windchill_wrapper_returns_error_string_on_render_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            step_path = tmp_path / "sample.step"
            step_path.write_text("placeholder", encoding="utf-8")

            with patch(
                "phame.haystack.windchill_rag.render_step_views_to_svg_png",
                side_effect=RuntimeError(
                    "Playwright is not available for STEP SVG rasterization. Install `playwright` and run "
                    "`playwright install chromium` in the target runtime."
                ),
            ):
                pngs, svgs, error = maybe_render_step_views_to_svg_png(
                    step_path=step_path,
                    export_root=tmp_path,
                    canonical_id="sample_part",
                    force=False,
                )

            self.assertEqual(pngs, ())
            self.assertEqual(svgs, ())
            self.assertIsNotNone(error)
            self.assertIn("Playwright is not available", error or "")

    def test_step_rasterizer_uses_playwright_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            svg_path = tmp_path / "sample.svg"
            png_path = tmp_path / "sample.png"
            svg_path.write_text("<svg />", encoding="utf-8")

            with patch("phame.haystack.windchill_rag._svg_to_png_with_playwright") as playwright_backend:
                windchill_rag._rasterize_step_svg_to_png(
                    svg_path=svg_path,
                    png_path=png_path,
                    width=320,
                    height=240,
                )

            playwright_backend.assert_called_once_with(
                svg_path=svg_path,
                png_path=png_path,
                width=320,
                height=240,
            )

    def test_step_rasterizer_surfaces_playwright_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            svg_path = tmp_path / "sample.svg"
            png_path = tmp_path / "sample.png"
            svg_path.write_text("<svg />", encoding="utf-8")

            with patch(
                "phame.haystack.windchill_rag._svg_to_png_with_playwright",
                side_effect=RuntimeError("missing Chromium"),
            ) as playwright_backend:
                with self.assertRaisesRegex(RuntimeError, "missing Chromium"):
                    windchill_rag._rasterize_step_svg_to_png(
                        svg_path=svg_path,
                        png_path=png_path,
                        width=320,
                        height=240,
                    )

            playwright_backend.assert_called_once_with(
                svg_path=svg_path,
                png_path=png_path,
                width=320,
                height=240,
            )

    def test_final_render_helper_creates_snapshot_from_iso_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            step_path = tmp_path / "slice.step"
            step_path.write_text("placeholder", encoding="utf-8")

            direct_render_dir = tmp_path / "expected"
            direct_render_dir.mkdir(parents=True, exist_ok=True)

            iso_png = direct_render_dir / "iso.png"
            iso_svg = direct_render_dir / "iso.svg"
            top_png = direct_render_dir / "top.png"
            front_png = direct_render_dir / "front.png"
            side_png = direct_render_dir / "side.png"

            for path, content in (
                (iso_png, "png-iso"),
                (iso_svg, "<svg>iso</svg>"),
                (top_png, "png-top"),
                (front_png, "png-front"),
                (side_png, "png-side"),
            ):
                path.write_text(content, encoding="utf-8")

            with patch(
                "phame.rendering.render_step_views_to_svg_png",
                return_value=(
                    tuple(str(p) for p in (iso_png, front_png, side_png, top_png)),
                    (str(iso_svg),),
                ),
            ):
                artifacts = render_step_artifacts(
                    step_path=step_path,
                    output_root=tmp_path / "renders",
                    request_iteration=7,
                    force=True,
                )

            snapshot_png = Path(artifacts.png_by_view["snapshot"])
            snapshot_svg = Path(artifacts.svg_by_view["snapshot"])

            self.assertTrue(snapshot_png.exists())
            self.assertTrue(snapshot_svg.exists())
            self.assertEqual(snapshot_png.read_text(encoding="utf-8"), "png-iso")
            self.assertEqual(snapshot_svg.read_text(encoding="utf-8"), "<svg>iso</svg>")
            self.assertEqual(
                artifacts.render_dir,
                (tmp_path / "renders" / "request_007" / step_path.stem).resolve(),
            )


if __name__ == "__main__":
    unittest.main()
