from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from pydantic_ai import Agent

from phame.agents.design_agents import (
    build_windchill_cadquery_agent,
    build_windchill_cadquery_fixing_agent,
    build_windchill_design_critic_agent,
    build_windchill_design_plan_agent,
)
from phame.agents.chat_vlm_prompting import (
    _build_multimodal_prompt,
    _extract_image_paths,
    _run_agent_sync,
)
from phame.agents.reporting import format_design_plan_changes
from phame.agents.librarian import LibrarianDeps, librarian_agent
from phame.agents.windchill_clip_retrieval import (
    WindchillClipRetrievalDeps,
    windchill_clip_retrieval_agent,
)
from phame.agents.utils import (
    WindchillCadGenDeps,
    WindchillDeps,
    build_cad_deps,
    build_on_events,
    build_windchill_deps,
    generate_project_folder,
    log_agent_note,
)
from phame.agents.vision_agents import (
    build_vlm_cad_critic_agent,
    build_vlm_feedback_supervisor_agent,
    build_vlm_intake_agent,
)
from phame.config import DefaultConfig, load_default_config
from phame.haystack.trusted_references_rag import (
    build_rag_pipeline,
    make_chroma_document_store,
)
from phame.llm.basemodels import (
    DesignCode,
    DesignPlan,
    DesignPlanCritic,
    VisualCadCritique,
    VisualDesignInput,
    VisualFeedbackComparison,
    VisualGeometrySpec,
)
from phame.rendering import StepRenderArtifacts, render_step_artifacts


@dataclass(slots=True)
class ChatVLMAgents:
    intake_agent: Agent[VisualDesignInput]
    plan_agent: Agent[DesignPlan]
    plan_critic_agent: Agent[DesignPlanCritic]
    cad_agent: Agent[DesignCode]
    cad_fix_agent: Agent[DesignCode]
    visual_critic_agent: Agent[VisualCadCritique]
    feedback_agent: Agent[VisualFeedbackComparison]


@dataclass(slots=True)
class ChatVLMState:
    librarian_deps: LibrarianDeps
    windchill_deps: WindchillDeps
    windchill_cad_deps: WindchillCadGenDeps
    project_folder: Path
    log_level: str
    log_wrap_col: int
    max_critic_loops: int
    current_request_image_paths: tuple[str, ...] = field(default_factory=tuple)
    current_part_file: Path | None = None
    part_iteration: int = 0
    request_iteration: int = 0


RenderArtifacts = StepRenderArtifacts


def _event_handler(state: ChatVLMState, agent_label: str):
    return build_on_events(
        agent_label,
        state.project_folder / "agent_logs",
        log_level=state.log_level,
        wrap_col=state.log_wrap_col,
    )


def _write_text_artifact(project_folder: Path, relative_path: str, content: str) -> Path:
    path = project_folder / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _append_user_log(state: ChatVLMState, label: str, raw_text: str, image_paths: Sequence[str]) -> None:
    log_path = state.project_folder / "user_inputs" / "inputs.txt"
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(f"{label}:\n\n")
        fp.write(raw_text.strip() + "\n")
        if image_paths:
            fp.write("\nIMAGE PATHS:\n")
            fp.write("\n".join(image_paths) + "\n")
        fp.write("\n")


def _format_design_plan(plan: DesignPlan) -> str:
    return (
        f"Title: {plan.title}\n"
        f"Rationale:\n{plan.rationale}\n\n"
        f"Plan:\n{plan.plan}"
    )


def _format_plan_review(plan_review: DesignPlanCritic) -> str:
    return (
        f"Title: {plan_review.title}\n"
        f"Issues:\n{plan_review.issues}\n\n"
        f"Rationale:\n{plan_review.rationale}\n\n"
        f"Fix:\n{plan_review.fix}\n\n"
        f"Revised Plan:\n{plan_review.plan}"
    )


def _format_visual_review(review: VisualCadCritique) -> str:
    return (
        f"Verdict: {review.verdict}\n"
        f"Strengths:\n{review.strengths}\n\n"
        f"Issues:\n{review.issues}\n\n"
        f"Fix Instructions:\n{review.fix_instructions}"
    )


def _format_feedback_review(review: VisualFeedbackComparison) -> str:
    return (
        f"Summary:\n{review.summary}\n\n"
        f"Alignment:\n{review.alignment}\n\n"
        f"Requested Changes:\n{review.requested_changes}\n\n"
        f"Next Prompt:\n{review.next_prompt}"
    )


def _format_geometry_spec(spec: VisualGeometrySpec) -> str:
    return spec.to_prompt_block()


def _sanitize_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return cleaned or "windchill_part"


def _write_design_code_to_disk(
    state: ChatVLMState,
    design_code: DesignCode,
    *,
    increment_iteration: bool,
) -> Path:
    if increment_iteration:
        state.part_iteration += 1

    part_name = _sanitize_stem(design_code.title.replace("/", "_"))
    part_dir = state.project_folder / "parts" / f"request_{state.request_iteration:03d}"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_file = part_dir / f"{part_name}_{state.part_iteration}.py"
    step_path = part_file.with_suffix(".step")
    code = design_code.cad_code.replace("./part_replace_me.step", step_path.as_posix())

    file_text = (
        f"## {design_code.title}\n"
        "## Based on\n"
        f"## {design_code.rationale.replace(chr(10), chr(10) + '## ')}\n"
        f"{code}"
    )
    part_file.write_text(file_text, encoding="utf-8")
    state.current_part_file = part_file
    return part_file


def _run_cad_python_file(state: ChatVLMState, timeout_s: int = 120) -> str:
    part_file = state.current_part_file
    if not part_file:
        return "RUNTIME_ERROR: No current CAD file is available."
    if not part_file.exists():
        return f"RUNTIME_ERROR: CAD file does not exist: {part_file}"

    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")

    try:
        proc = subprocess.run(
            [sys.executable, str(part_file)],
            cwd="./",
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        return (
            "RUNTIME_ERROR: Execution timed out.\n"
            f"file: {part_file}\n"
            f"timeout_s: {timeout_s}\n"
            "stdout (partial):\n"
            f"{(exc.stdout or '')[:4000]}\n"
            "stderr (partial):\n"
            f"{(exc.stderr or '')[:4000]}"
        )
    except Exception as exc:
        return f"RUNTIME_ERROR: Failed to execute subprocess: {type(exc).__name__}: {exc}"

    logs_dir = state.project_folder / "logs"
    logs_dir.mkdir(exist_ok=True)
    log_prefix = f"request_{state.request_iteration:03d}__{part_file.stem}"
    (logs_dir / f"{log_prefix}.stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (logs_dir / f"{log_prefix}.stderr.txt").write_text(proc.stderr or "", encoding="utf-8")

    if proc.returncode != 0:
        return (
            "RUNTIME_ERROR: CAD file crashed.\n"
            f"file: {part_file}\n"
            f"returncode: {proc.returncode}\n"
            "stderr:\n"
            f"{(proc.stderr or '')[:8000]}\n"
            "stdout:\n"
            f"{(proc.stdout or '')[:2000]}"
        )

    step_path = part_file.with_suffix(".step")
    if not step_path.exists():
        return (
            "RUNTIME_ERROR: CAD file executed without crashing, but no STEP file was created.\n"
            f"file: {part_file}\n"
            f"expected_step: {step_path}\n"
            f"stdout:\n{(proc.stdout or '')[:4000]}\n"
            "INSTRUCTIONS: Ensure the code exports the final part to the expected STEP path."
        )

    return (
        "OK: CAD file executed successfully.\n"
        f"file: {part_file}\n"
        f"step_file: {step_path}\n"
        f"stdout:\n{(proc.stdout or '')[:4000]}"
    )


def _render_step_artifacts(state: ChatVLMState, step_path: Path) -> RenderArtifacts:
    return render_step_artifacts(
        step_path=step_path,
        output_root=state.project_folder / "renders",
        request_iteration=state.request_iteration,
        force=True,
    )


def _read_current_code(state: ChatVLMState) -> str:
    if not state.current_part_file:
        return ""
    return state.current_part_file.read_text(encoding="utf-8")


def _build_shared_design_context(
    intake: VisualDesignInput,
    librarian_guidance: str,
    windchill_reference_packet: str,
) -> str:
    return "\n\n".join(
        [
            "Normalized Design Request:\n" + intake.normalized_request,
            "Structured Geometry Spec:\n" + _format_geometry_spec(intake.geometry_spec),
            "Visual Observations From User Inputs:\n" + intake.visual_observations,
            "Design Requirements:\n" + intake.design_requirements,
            "Librarian Guidance:\n" + librarian_guidance,
            "Windchill Multimodal Reference Packet:\n" + windchill_reference_packet,
        ]
    )


def _build_fix_prompt(
    shared_context: str,
    approved_plan: DesignPlan,
    current_code: str,
    runtime_report: str,
    visual_review: VisualCadCritique | None = None,
) -> str:
    sections = [
        shared_context,
        "Approved Design Plan:\n" + _format_design_plan(approved_plan),
        "Current CADQuery Python File:\n```python\n" + current_code + "\n```",
        "Runtime / Export Report:\n" + runtime_report,
    ]
    if visual_review is not None:
        sections.append("Visual Critic Review:\n" + _format_visual_review(visual_review))
    sections.append(
        "Revise the CADQuery code so it both executes successfully and better matches the visible design intent."
    )
    return "\n\n".join(sections)


def _build_state(cfg: DefaultConfig) -> ChatVLMState:
    document_store = make_chroma_document_store(persist_path=cfg.chroma_persist)
    textbook_rag = build_rag_pipeline(
        document_store,
        cfg.librarian_embedding_model,
        llm_model=cfg.librarian_chat_model,
    )

    windchill_deps = build_windchill_deps(
        persist_path=cfg.windchill_chroma_persist,
        export_dir=cfg.windchill_export_dir,
        embedding_model=cfg.windchill_embedding_model,
        top_k=cfg.windchill_top_k,
    )
    windchill_cad_deps = build_cad_deps(
        mode="WINDCHILL_CADQUERY",
        windchill_deps=windchill_deps,
    )
    if not isinstance(windchill_cad_deps, WindchillCadGenDeps):
        raise TypeError("Expected WindchillCadGenDeps for WINDCHILL_CADQUERY mode.")

    return ChatVLMState(
        librarian_deps=LibrarianDeps(textbook_rag=textbook_rag),
        windchill_deps=windchill_deps,
        windchill_cad_deps=windchill_cad_deps,
        project_folder=generate_project_folder(cad_mode="WINDCHILL_CADQUERY"),
        log_level=cfg.log_level,
        log_wrap_col=cfg.log_wrap_col,
        max_critic_loops=max(1, cfg.chat_vlm_max_critic_loops),
    )


def _build_agents(cfg: DefaultConfig) -> ChatVLMAgents:
    return ChatVLMAgents(
        intake_agent=build_vlm_intake_agent(cfg.chat_vlm_input_model),
        plan_agent=build_windchill_design_plan_agent(cfg.windchill_designer_chat_model),
        plan_critic_agent=build_windchill_design_critic_agent(cfg.windchill_critic_chat_model),
        cad_agent=build_windchill_cadquery_agent(cfg.windchill_cad_generation_chat_model),
        cad_fix_agent=build_windchill_cadquery_fixing_agent(cfg.windchill_cad_fixing_chat_model),
        visual_critic_agent=build_vlm_cad_critic_agent(cfg.chat_vlm_vision_critic_model),
        feedback_agent=build_vlm_feedback_supervisor_agent(cfg.chat_vlm_feedback_model),
    )


def _run_visual_review(
    state: ChatVLMState,
    agents: ChatVLMAgents,
    intake: VisualDesignInput,
    approved_plan: DesignPlan,
    render_artifacts: RenderArtifacts,
) -> VisualCadCritique:
    intro_sections = [
        "Review the generated CAD renders against the user's request and the approved plan.",
        "Normalized Request:\n" + intake.normalized_request,
        "Structured Geometry Spec:\n" + _format_geometry_spec(intake.geometry_spec),
        "Visual Observations From Input Images:\n" + intake.visual_observations,
        "Approved Plan:\n" + _format_design_plan(approved_plan),
    ]
    prompt = _build_multimodal_prompt(
        intro_sections,
        image_paths=state.current_request_image_paths,
        named_images=[(f"Generated {view} render", path) for view, path in render_artifacts.ordered_pngs()],
    )
    return _run_agent_sync(
        agents.visual_critic_agent,
        prompt,
        event_handler=_event_handler(state, "chat-vlm-visual-critic"),
    )


def _run_feedback_review(
    state: ChatVLMState,
    agents: ChatVLMAgents,
    intake: VisualDesignInput,
    render_artifacts: RenderArtifacts,
    feedback_text: str,
    feedback_image_paths: Sequence[str],
) -> VisualFeedbackComparison:
    intro_sections = [
        "Compare the generated CAD renders against the user's follow-up feedback.",
        "Original Normalized Request:\n" + intake.normalized_request,
        "Original Structured Geometry Spec:\n" + _format_geometry_spec(intake.geometry_spec),
        "User Feedback Text:\n" + feedback_text,
    ]
    prompt = _build_multimodal_prompt(
        intro_sections,
        image_paths=feedback_image_paths,
        named_images=[(f"Generated {view} render", path) for view, path in render_artifacts.ordered_pngs()],
    )
    return _run_agent_sync(
        agents.feedback_agent,
        prompt,
        event_handler=_event_handler(state, "chat-vlm-feedback"),
    )


def _run_design_pipeline(
    state: ChatVLMState,
    agents: ChatVLMAgents,
    raw_user: str,
    timeout_s: int,
) -> str:
    user_text, image_paths, missing_image_paths = _extract_image_paths(raw_user, Path.cwd())
    if missing_image_paths:
        print("chat_vlm> warning: the following image paths were not found:", flush=True)
        for missing in missing_image_paths:
            print(f"  - {missing}", flush=True)

    if not user_text and not image_paths:
        return "chat_vlm> no usable text or image input was provided."

    state.current_request_image_paths = image_paths
    state.windchill_cad_deps.active_query_image_paths = image_paths
    state.request_iteration += 1
    state.part_iteration = 0
    state.current_part_file = None
    _append_user_log(state, "USER INPUT FROM CHAT_VLM", raw_user, image_paths)
    report_root = f"reports/request_{state.request_iteration:03d}"

    intake_prompt = _build_multimodal_prompt(
        [
            "Convert this user request into a structured geometry spec plus a concise design brief for downstream CAD agents.",
            "Raw User Text:\n" + (user_text or "(no text provided)"),
        ],
        image_paths=image_paths,
    )
    intake = _run_agent_sync(
        agents.intake_agent,
        intake_prompt,
        event_handler=_event_handler(state, "chat-vlm-intake"),
    )
    _write_text_artifact(
        state.project_folder,
        f"{report_root}/intake.txt",
        (
            f"Normalized Request:\n{intake.normalized_request}\n\n"
            f"Structured Geometry Spec:\n{_format_geometry_spec(intake.geometry_spec)}\n\n"
            f"Visual Observations:\n{intake.visual_observations}\n\n"
            f"Design Requirements:\n{intake.design_requirements}\n\n"
            f"Librarian Query:\n{intake.librarian_query}\n\n"
            f"Windchill Query:\n{intake.windchill_query}\n"
        ),
    )

    windchill_query = intake.windchill_query or intake.normalized_request
    windchill_reference_packet = _run_agent_sync(
        windchill_clip_retrieval_agent,
        windchill_query,
        deps=WindchillClipRetrievalDeps(
            windchill_deps=state.windchill_deps,
            active_query_image_paths=image_paths,
            top_k=state.windchill_deps.top_k,
            retrieval_log_dir=state.project_folder / "retrieval_logs",
        ),
        event_handler=_event_handler(state, "windchill-clip-retrieval"),
    )
    _write_text_artifact(
        state.project_folder,
        f"{report_root}/windchill_references.txt",
        windchill_reference_packet,
    )

    librarian_prompt = "\n\n".join(
        [
            "Use the following multimodal intake summary to provide engineering guidance for the requested part.",
            "Normalized Request:\n" + intake.normalized_request,
            "Structured Geometry Spec:\n" + _format_geometry_spec(intake.geometry_spec),
            "Visual Observations:\n" + intake.visual_observations,
            "Design Requirements:\n" + intake.design_requirements,
            "Specific Guidance Query:\n" + intake.librarian_query,
        ]
    )
    librarian_guidance = _run_agent_sync(
        librarian_agent,
        librarian_prompt,
        deps=state.librarian_deps,
        event_handler=_event_handler(state, "librarian"),
    )
    _write_text_artifact(
        state.project_folder,
        f"{report_root}/librarian.txt",
        str(librarian_guidance),
    )

    shared_context = _build_shared_design_context(
        intake=intake,
        librarian_guidance=str(librarian_guidance),
        windchill_reference_packet=windchill_reference_packet,
    )

    plan_prompt = "\n\n".join(
        [
            shared_context,
            "Create a Windchill-aligned parametric design plan for this part.",
        ]
    )
    design_plan = _run_agent_sync(
        agents.plan_agent,
        plan_prompt,
        event_handler=_event_handler(state, "chat-vlm-plan"),
    )
    _write_text_artifact(
        state.project_folder,
        f"{report_root}/design_plan.txt",
        _format_design_plan(design_plan),
    )

    critic_prompt = "\n\n".join(
        [
            shared_context,
            "Original Design Plan:\n" + _format_design_plan(design_plan),
            "Review this plan, call out all issues, and provide a revised Windchill-aligned plan.",
        ]
    )
    plan_review = _run_agent_sync(
        agents.plan_critic_agent,
        critic_prompt,
        event_handler=_event_handler(state, "chat-vlm-plan-critic"),
    )
    _write_text_artifact(
        state.project_folder,
        f"{report_root}/design_plan_review.txt",
        _format_plan_review(plan_review),
    )

    approved_plan = DesignPlan(
        title=plan_review.title,
        rationale=plan_review.rationale,
        plan=plan_review.plan,
    )
    plan_change_summary = format_design_plan_changes(design_plan, approved_plan)
    _write_text_artifact(
        state.project_folder,
        f"{report_root}/design_plan_changes.txt",
        plan_change_summary,
    )
    for agent_label in ("chat-vlm-plan", "chat-vlm-plan-critic"):
        log_agent_note(
            agent_label,
            state.project_folder / "agent_logs",
            "plan changes after critique",
            plan_change_summary,
            log_level=state.log_level,
        )

    cad_prompt = "\n\n".join(
        [
            shared_context,
            "Approved Design Plan:\n" + _format_design_plan(approved_plan),
            "Generate the Windchill-aligned CADQuery Python implementation for this part.",
        ]
    )
    cad_generation = _run_agent_sync(
        agents.cad_agent,
        cad_prompt,
        deps=state.windchill_cad_deps,
        event_handler=_event_handler(state, "chat-vlm-cad-generation"),
    )
    _write_design_code_to_disk(state, cad_generation, increment_iteration=False)

    runtime_report = ""
    visual_review: VisualCadCritique | None = None
    render_artifacts: RenderArtifacts | None = None

    for loop_index in range(1, state.max_critic_loops + 1):
        runtime_report = _run_cad_python_file(state, timeout_s=timeout_s)
        if not runtime_report.startswith("OK:"):
            if loop_index == state.max_critic_loops:
                break

            fixed_code = _run_agent_sync(
                agents.cad_fix_agent,
                _build_fix_prompt(
                    shared_context,
                    approved_plan,
                    _read_current_code(state),
                    runtime_report,
                ),
                deps=state.windchill_cad_deps,
                event_handler=_event_handler(state, "chat-vlm-cad-fixer"),
            )
            _write_design_code_to_disk(state, fixed_code, increment_iteration=True)
            continue

        step_path = state.current_part_file.with_suffix(".step")
        try:
            render_artifacts = _render_step_artifacts(state, step_path)
        except Exception as exc:
            runtime_report = f"RENDER_ERROR: {type(exc).__name__}: {exc}"
            if loop_index == state.max_critic_loops:
                break

            fixed_code = _run_agent_sync(
                agents.cad_fix_agent,
                _build_fix_prompt(
                    shared_context,
                    approved_plan,
                    _read_current_code(state),
                    runtime_report,
                ),
                deps=state.windchill_cad_deps,
                event_handler=_event_handler(state, "chat-vlm-cad-fixer"),
            )
            _write_design_code_to_disk(state, fixed_code, increment_iteration=True)
            continue

        visual_review = _run_visual_review(
            state=state,
            agents=agents,
            intake=intake,
            approved_plan=approved_plan,
            render_artifacts=render_artifacts,
        )
        _write_text_artifact(
            state.project_folder,
            f"{report_root}/visual_review_loop_{loop_index}.txt",
            _format_visual_review(visual_review),
        )

        if visual_review.verdict == "pass":
            break

        if loop_index == state.max_critic_loops:
            break

        fixed_code = _run_agent_sync(
            agents.cad_fix_agent,
            _build_fix_prompt(
                shared_context,
                approved_plan,
                _read_current_code(state),
                runtime_report,
                visual_review=visual_review,
            ),
            deps=state.windchill_cad_deps,
            event_handler=_event_handler(state, "chat-vlm-cad-fixer"),
        )
        _write_design_code_to_disk(state, fixed_code, increment_iteration=True)

    response_sections = [
        "chat_vlm> completed Windchill VLM pipeline.",
        "Approved Plan:\n" + _format_design_plan(approved_plan),
        f"CAD Python File: {state.current_part_file}",
        "Validation Report:\n" + runtime_report,
    ]

    if render_artifacts is not None:
        render_lines = [f"{view}: {path}" for view, path in render_artifacts.ordered_pngs()]
        response_sections.append("Render PNGs:\n" + "\n".join(render_lines))

    if visual_review is not None:
        response_sections.append("Visual Critic:\n" + _format_visual_review(visual_review))
        if visual_review.verdict != "pass":
            response_sections.append(
                f"Visual Critic Status:\nReached the configured loop cap ({state.max_critic_loops}) without a pass verdict."
            )
    elif not runtime_report.startswith("OK:"):
        response_sections.append(
            f"Execution Status:\nReached the configured loop cap ({state.max_critic_loops}) without a successful validated render set."
        )

    feedback_review: VisualFeedbackComparison | None = None
    if render_artifacts is not None:
        print("\nchat_vlm> provide optional text/image feedback for the generated renders.", flush=True)
        print("chat_vlm> use the same [image: path/to/file.png] syntax, or type 'skip'.", flush=True)
        raw_feedback = input("feedback> ").strip()
        if raw_feedback and raw_feedback.lower() not in {"skip", "none"}:
            feedback_text, feedback_image_paths, missing_feedback_paths = _extract_image_paths(raw_feedback, Path.cwd())
            if missing_feedback_paths:
                print("chat_vlm> warning: the following feedback image paths were not found:", flush=True)
                for missing in missing_feedback_paths:
                    print(f"  - {missing}", flush=True)

            _append_user_log(
                state,
                "USER FEEDBACK FROM CHAT_VLM",
                raw_feedback,
                feedback_image_paths,
            )
            feedback_review = _run_feedback_review(
                state=state,
                agents=agents,
                intake=intake,
                render_artifacts=render_artifacts,
                feedback_text=feedback_text or "Compare the generated renders against the attached feedback images.",
                feedback_image_paths=feedback_image_paths,
            )
            _write_text_artifact(
                state.project_folder,
                f"{report_root}/feedback_review.txt",
                _format_feedback_review(feedback_review),
            )
            response_sections.append("User Feedback Comparison:\n" + _format_feedback_review(feedback_review))

    return "\n\n".join(response_sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight Windchill VLM proof-of-concept chat loop.")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to a YAML config file. Defaults to configs/default_config.yaml.",
    )
    parser.add_argument(
        "--timeout-s",
        type=int,
        default=120,
        help="CAD subprocess timeout in seconds.",
    )
    args = parser.parse_args()

    cfg = load_default_config(args.config) if args.config else load_default_config()
    state = _build_state(cfg)
    agents = _build_agents(cfg)

    print(f"chat_vlm> project folder: {state.project_folder}", flush=True)
    print("chat_vlm> enter text, images, or both. Use [image: path/to/file.png] for images.", flush=True)

    while True:
        raw_user = input("\nyou> ").strip()
        if raw_user.lower() in {"exit", "quit"}:
            break
        if not raw_user:
            continue

        result_text = _run_design_pipeline(
            state=state,
            agents=agents,
            raw_user=raw_user,
            timeout_s=args.timeout_s,
        )
        print(result_text, flush=True)


if __name__ == "__main__":
    main()
