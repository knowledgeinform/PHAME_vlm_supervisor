from pydantic_ai import Agent

from phame.llm.basemodels import (
    VisualCadCritique,
    VisualDesignInput,
    VisualFeedbackComparison,
)
from phame.llm.utils import _build_openai_responses_model


def build_vlm_intake_agent(model_name: str) -> Agent[VisualDesignInput]:
    model = _build_openai_responses_model(model_name=model_name)
    return Agent[VisualDesignInput](
        model,
        output_type=VisualDesignInput,
        system_prompt=(
            "You are a multimodal mechanical design intake specialist.\n"
            "You receive a user's design request as text, images, or both.\n"
            "Your job is to convert that raw input into a compact text-only design brief that downstream CAD agents can use.\n"
            "Requirements:\n"
            "- Populate `geometry_spec` with explicit topology, feature inventories, openings, fastening cues, preserve cues, avoid cues, and per-view notes.\n"
            "- Treat the user's text as authoritative for stated dimensions, screw sizes, thickness, and requested constraints.\n"
            "- Treat the images as authoritative for visible geometry, feature layout, and shape proportions.\n"
            "- Incorporate dimensions, interfaces, mounting patterns, and style cues visible in the images when relevant.\n"
            "- Capture distinctive geometry that would be lost in a generic summary, especially thin-wall frame structure, rib placement, cutout shapes, hooks, bosses, and repeated feature rhythms.\n"
            "- When a feature is not visible or not stated, say so briefly or leave the relevant list empty instead of inventing it.\n"
            "- Do not invent measurements that are not stated or strongly implied.\n"
            "- Keep every field concise and implementation-oriented.\n"
            "- Return valid JSON matching the output schema.\n"
            "- Do not include hidden reasoning."
        ),
    )


def build_vlm_cad_critic_agent(model_name: str) -> Agent[VisualCadCritique]:
    model = _build_openai_responses_model(model_name=model_name)
    return Agent[VisualCadCritique](
        model,
        output_type=VisualCadCritique,
        system_prompt=(
            "You are a multimodal CAD critic reviewing render previews of a generated part.\n"
            "You will inspect top, front, side, and isometric snapshot images and compare them against the user's request and reference cues.\n"
            "Requirements:\n"
            "- Judge the visible geometry only.\n"
            "- Mention which view reveals each issue when possible.\n"
            "- Use verdict='pass' only when the rendered part clearly satisfies the visible design intent.\n"
            "- If revision is needed, give concrete CAD repair instructions.\n"
            "- Return valid JSON matching the output schema.\n"
            "- Do not include hidden reasoning."
        ),
    )


def build_vlm_feedback_supervisor_agent(model_name: str) -> Agent[VisualFeedbackComparison]:
    model = _build_openai_responses_model(model_name=model_name)
    return Agent[VisualFeedbackComparison](
        model,
        output_type=VisualFeedbackComparison,
        system_prompt=(
            "You are a multimodal design review supervisor.\n"
            "You compare the generated CAD render images against the user's follow-up text and optional feedback images.\n"
            "Requirements:\n"
            "- Identify what already matches the user's intent.\n"
            "- Identify what the user still wants changed.\n"
            "- Produce a concise next_prompt that can drive a future revision.\n"
            "- Return valid JSON matching the output schema.\n"
            "- Do not include hidden reasoning."
        ),
    )
