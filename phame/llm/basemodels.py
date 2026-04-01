from typing import Literal

from pydantic import BaseModel, Field


def _bulleted_lines(items: list[str]) -> str:
    cleaned = [item.strip() for item in items if item and item.strip()]
    if not cleaned:
        return "- none noted"
    return "\n".join(f"- {item}" for item in cleaned)


class DesignCode(BaseModel):
    title: str = Field(..., description="Short part name")
    rationale: str = Field(..., description="1-3 bullet lines, no internal reasoning")
    cad_code: str = Field(..., description="Complete, runnable parametric code with defined parameters")

class DesignPlan(BaseModel):
    title: str = Field(..., description="Short part name")
    rationale: str = Field(..., description="1-3 bullet lines, no internal reasoning")
    plan: str = Field(..., description="A step-by-step plan for making the part in parametric CAD.")

class DesignPlanCritic(DesignPlan):
    issues: str = Field(..., description="List of issues found in original plan.")
    rationale: str = Field(..., description="Rationale for each issue listed under `issues`.")
    fix: str = Field(..., description="List of fixes for each issue.")

class DesignCodeCritic(DesignCode):
    issues: str = Field(..., description="List of issues found in original code.")
    rationale: str = Field(..., description="Rationale for each issue listed under `issues`.")
    fix: str = Field(..., description="List of fixes for each issue.")

class AnalysisCode(BaseModel):
    title: str = Field(..., description="Short part name")
    rationale: str = Field(..., description="1-3 bullet lines, no internal reasoning")
    cad_path: str = Field(..., description="Path to CAD part")
    analysis_code: str = Field(..., description="Complete, runnable PyAnsys Code for running structural/load bearing, fluids, thermal, and/or electro-magnetic analysis.")

class AnalysisPlan(BaseModel):
    title: str = Field(..., description="Short part name")
    rationale: str = Field(..., description="1-3 bullet lines, no internal reasoning")
    cad_path: str = Field(..., description="Path to CAD part")
    analysis_design: str = Field(..., description="Complete description of all boundary conditions, experiment settings, and constraints for testing the structural/load bearing, fluids, thermal, and/or electro-magnetic integrity of provided part.")
    boundary_conditions: str = Field(..., description="Bulleted list of boundary conditions.")
    constraints: str = Field(..., description="Bulleted list of constraints.")
    experiment_settings: str = Field(..., description="Bulleted list of experiment settings.")

class AnaylsisPlanCritic(AnalysisPlan):
    issues: str = Field(..., description="List of issues found in original design.")
    rationale: str = Field(..., description="Rationale for each issue listed under `issues`.")
    fix: str = Field(..., description="List of fixes for each issue.")

class AnalysisCodeCritic(AnalysisCode):
    issues: str = Field(..., description="List of issues found in original code.")
    rationale: str = Field(..., description="Rationale for each issue listed under `issues`.")
    fix: str = Field(..., description="List of fixes for each issue.")


class GeometryViewNotes(BaseModel):
    front: list[str] = Field(
        default_factory=list,
        description="Geometry notes that are uniquely clear in the front view.",
    )
    side: list[str] = Field(
        default_factory=list,
        description="Geometry notes that are uniquely clear in the side view.",
    )
    top: list[str] = Field(
        default_factory=list,
        description="Geometry notes that are uniquely clear in the top view.",
    )
    isometric: list[str] = Field(
        default_factory=list,
        description="Geometry notes that are uniquely clear in the isometric or 3D view.",
    )
    other: list[str] = Field(
        default_factory=list,
        description="Any additional view-specific notes that do not fit the standard views.",
    )

    def to_prompt_block(self) -> str:
        sections: list[str] = []
        for title, items in (
            ("Front View", self.front),
            ("Side View", self.side),
            ("Top View", self.top),
            ("Isometric View", self.isometric),
            ("Other Views", self.other),
        ):
            cleaned = [item.strip() for item in items if item and item.strip()]
            if cleaned:
                sections.append(f"{title}:\n{_bulleted_lines(cleaned)}")
        return "\n\n".join(sections)


class VisualGeometrySpec(BaseModel):
    primary_topology: str = Field(
        "",
        description="One-sentence summary of the dominant geometric topology and part family.",
    )
    overall_dimensions: list[str] = Field(
        default_factory=list,
        description="Dimensions, scale cues, thickness cues, and proportional notes that should anchor the design.",
    )
    critical_features: list[str] = Field(
        default_factory=list,
        description="Must-have geometric features that define the part's identity.",
    )
    openings_and_cutouts: list[str] = Field(
        default_factory=list,
        description="Windows, pockets, slots, hooks, reliefs, or other negative-space features that must be preserved.",
    )
    fastening_features: list[str] = Field(
        default_factory=list,
        description="Holes, bosses, standoffs, mounting interfaces, and fastener-layout notes visible or described.",
    )
    repeating_patterns: list[str] = Field(
        default_factory=list,
        description="Repeated hooks, ribs, cutouts, hole patterns, or rhythm cues seen across the part.",
    )
    symmetry_and_alignment: list[str] = Field(
        default_factory=list,
        description="Alignment, centering, mirroring, and datum-like relationships visible in the part.",
    )
    preserve_features: list[str] = Field(
        default_factory=list,
        description="Specific visual traits that downstream CAD agents must preserve.",
    )
    avoid_features: list[str] = Field(
        default_factory=list,
        description="Geometric mistakes to avoid introducing when recreating the design.",
    )
    view_notes: GeometryViewNotes = Field(
        default_factory=GeometryViewNotes,
        description="Per-view geometry notes extracted from the provided front/side/top/isometric images.",
    )

    def to_prompt_block(self) -> str:
        primary_topology = self.primary_topology.strip() or "Not captured."
        sections = [f"Primary Topology:\n{primary_topology}"]

        for title, items in (
            ("Overall Dimensions and Scale", self.overall_dimensions),
            ("Critical Features", self.critical_features),
            ("Openings and Cutouts", self.openings_and_cutouts),
            ("Fastening Features", self.fastening_features),
            ("Repeating Patterns", self.repeating_patterns),
            ("Symmetry and Alignment", self.symmetry_and_alignment),
            ("Preserve Features", self.preserve_features),
            ("Avoid Features", self.avoid_features),
        ):
            cleaned = [item.strip() for item in items if item and item.strip()]
            if cleaned:
                sections.append(f"{title}:\n{_bulleted_lines(cleaned)}")

        view_notes_block = self.view_notes.to_prompt_block()
        if view_notes_block:
            sections.append("View-Specific Notes:\n" + view_notes_block)

        return "\n\n".join(sections)


class VisualDesignInput(BaseModel):
    normalized_request: str = Field(
        ...,
        description="A concise text-only restatement of the user's design request.",
    )
    geometry_spec: VisualGeometrySpec = Field(
        default_factory=VisualGeometrySpec,
        description="Structured geometry spec extracted from the provided images and text.",
    )
    visual_observations: str = Field(
        ...,
        description="Concrete visual cues extracted from the provided image inputs.",
    )
    design_requirements: str = Field(
        ...,
        description="Bulleted constraints, dimensions, interfaces, and style cues to preserve.",
    )
    librarian_query: str = Field(
        ...,
        description="A text-only engineering guidance query suitable for the librarian agent.",
    )
    windchill_query: str = Field(
        ...,
        description="A text-only retrieval query suitable for Windchill multimodal search.",
    )


class VisualCadCritique(BaseModel):
    verdict: Literal["pass", "revise"] = Field(
        ...,
        description="Whether the rendered CAD visuals are acceptable or need revision.",
    )
    strengths: str = Field(
        ...,
        description="Brief notes about what appears aligned with the request.",
    )
    issues: str = Field(
        ...,
        description="Specific geometry mismatches visible in the provided render views.",
    )
    fix_instructions: str = Field(
        ...,
        description="Concrete CAD revision instructions to address the visual issues.",
    )


class VisualFeedbackComparison(BaseModel):
    summary: str = Field(
        ...,
        description="Short summary comparing generated renders against user follow-up feedback.",
    )
    alignment: str = Field(
        ...,
        description="What aligns well between the generated part and the user's feedback.",
    )
    requested_changes: str = Field(
        ...,
        description="List of changes implied by the user's text and image feedback.",
    )
    next_prompt: str = Field(
        ...,
        description="A compact revision prompt that can be fed into a future CAD update pass.",
    )
