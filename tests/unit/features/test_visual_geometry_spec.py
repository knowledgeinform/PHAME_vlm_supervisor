from __future__ import annotations

import unittest

from phame.llm.basemodels import GeometryViewNotes, VisualGeometrySpec


class TestVisualGeometrySpec(unittest.TestCase):
    def test_to_prompt_block_renders_structured_sections(self) -> None:
        spec = VisualGeometrySpec(
            primary_topology="Thin open frame slice with gusseted side supports and a center vertical rib.",
            overall_dimensions=["Approximate envelope is 12 in x 12 in x 1.1 in."],
            critical_features=[
                "Large central window with thin perimeter rails rather than solid infill panels.",
                "Center vertical support that connects the top and bottom rails.",
            ],
            openings_and_cutouts=[
                "Top rail has repeated stepped cutouts and hook-like notches.",
            ],
            fastening_features=[
                "Irregular clearance holes for #10 bookbolts.",
                "Irregular clearance holes for #4 board mount screws.",
            ],
            preserve_features=[
                "Thin-wall frame proportions and open interior topology.",
            ],
            avoid_features=[
                "Do not replace the upper rails with broad flat plates.",
            ],
            view_notes=GeometryViewNotes(
                front=["Large inner opening dominates the front silhouette."],
                top=["Top rail steps and cutouts repeat across the width."],
                isometric=["Side gussets taper down to the base rail."],
            ),
        )

        block = spec.to_prompt_block()

        self.assertIn(
            "Primary Topology:\nThin open frame slice with gusseted side supports and a center vertical rib.",
            block,
        )
        self.assertIn(
            "Overall Dimensions and Scale:\n- Approximate envelope is 12 in x 12 in x 1.1 in.",
            block,
        )
        self.assertIn(
            "Avoid Features:\n- Do not replace the upper rails with broad flat plates.",
            block,
        )
        self.assertIn(
            "View-Specific Notes:\nFront View:\n- Large inner opening dominates the front silhouette.",
            block,
        )
        self.assertIn(
            "Top View:\n- Top rail steps and cutouts repeat across the width.",
            block,
        )
        self.assertIn(
            "Isometric View:\n- Side gussets taper down to the base rail.",
            block,
        )

    def test_to_prompt_block_falls_back_when_geometry_is_empty(self) -> None:
        spec = VisualGeometrySpec()

        self.assertEqual(spec.to_prompt_block(), "Primary Topology:\nNot captured.")


if __name__ == "__main__":
    unittest.main()
