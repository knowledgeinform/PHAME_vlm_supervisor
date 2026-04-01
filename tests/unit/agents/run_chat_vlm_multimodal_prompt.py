from __future__ import annotations

import argparse
import sys

from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from pydantic_ai import Agent
from pydantic_ai.messages import ImageUrl, ModelMessage

from phame.agents.chat_vlm_prompting import _build_multimodal_prompt
from phame.config import DEFAULT_CONFIG_PATH, load_default_config
from phame.llm.utils import _build_openai_responses_model


DEFAULT_ARTIFACT_DIR = REPO_ROOT / "tests" / "unit" / "artifacts" / "chat_vlm_multimodal"

SYSTEM_PROMPT = (
    "You are a multimodal inspection assistant used to validate the prompt construction "
    "path in phame.agents.chat_vlm.\n"
    "You answer the user's questions about attached images and text.\n"
    "Requirements:\n"
    "- Describe only what is visible or explicitly stated in the conversation.\n"
    "- If you are unsure about a visual detail, say so plainly.\n"
    "- Do not invent dimensions, materials, or hidden geometry.\n"
    "- Keep answers concrete and concise."
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Chat with the default chat_vlm multimodal model about attached images "
            "using the same prompt-construction helper as phame.agents.chat_vlm."
        )
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Initial user prompt. If omitted, interactive mode starts.",
    )
    parser.add_argument(
        "--image",
        dest="images",
        action="append",
        default=[],
        help="Reference image path to include. Repeat for multiple images.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the default CHAT_VLM_INPUT_MODEL from configs/default_config.yaml.",
    )
    parser.add_argument(
        "--detail",
        type=str,
        default="high",
        help="Image detail hint stored in vendor metadata. Defaults to 'high'.",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the resolved config before the first model call.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print a readable summary of the constructed prompt parts before each turn.",
    )
    parser.add_argument(
        "--reattach-every-turn",
        action="store_true",
        help="Re-send the same images on every turn instead of relying on message history alone.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable transcript logging for this run.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=str(DEFAULT_ARTIFACT_DIR),
        help="Directory for chat transcripts when logging is enabled.",
    )
    return parser


def _resolve_image_paths(raw_paths: list[str]) -> tuple[str, ...]:
    resolved: list[str] = []
    missing: list[str] = []

    for raw in raw_paths:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if path.exists():
            resolved.append(str(path))
        else:
            missing.append(str(path))

    if missing:
        joined = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"One or more image paths were not found:\n{joined}")

    return tuple(dict.fromkeys(resolved))


def _build_chat_agent(model_name: str) -> Agent[str]:
    try:
        model = _build_openai_responses_model(model_name=model_name)
    except KeyError as exc:
        missing_key = exc.args[0]
        raise SystemExit(
            f"Missing required environment variable `{missing_key}` for model `{model_name}`."
        ) from exc

    return Agent[str](
        model,
        system_prompt=SYSTEM_PROMPT,
    )


def _build_turn_prompt(
    user_text: str,
    *,
    image_paths: tuple[str, ...],
    image_detail: str,
    include_images: bool,
) -> list[str | ImageUrl]:
    intro_sections = [
        (
            "We are testing the multimodal prompt construction used by phame.agents.chat_vlm."
            if include_images
            else "Continue the conversation about the previously attached multimodal input."
        ),
        "Answer the user's question using the visible image content and the chat history.",
        "User message:\n" + user_text,
    ]
    return _build_multimodal_prompt(
        intro_sections,
        image_paths=image_paths if include_images else (),
        image_detail=image_detail,
    )


def _render_prompt_summary(prompt: list[str | ImageUrl]) -> str:
    lines: list[str] = []
    for index, part in enumerate(prompt, start=1):
        if isinstance(part, str):
            lines.append(f"{index}. text")
            lines.append(part)
            continue

        detail = None
        if isinstance(part.vendor_metadata, dict):
            detail = part.vendor_metadata.get("detail")
        lines.append(
            f"{index}. image media_type={part.media_type or 'unknown'} detail={detail or 'unset'}"
        )
        lines.append(f"   url_prefix={part.url[:32]}...")
    return "\n".join(lines)


def _create_transcript_path(log_dir: Path | None) -> Path | None:
    if log_dir is None:
        return None

    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return log_dir / f"chat_vlm_multimodal_{timestamp}.txt"


def _append_transcript(path: Path | None, heading: str, content: str) -> None:
    if path is None:
        return

    with path.open("a", encoding="utf-8") as fp:
        fp.write(f"{heading}\n")
        fp.write(f"{content.rstrip()}\n\n")


def _session_header_lines(
    *,
    model_name: str,
    image_detail: str,
    reattach_every_turn: bool,
    image_paths: tuple[str, ...],
) -> list[str]:
    lines = [
        f"config_path: {DEFAULT_CONFIG_PATH}",
        f"model: {model_name}",
        f"image_detail: {image_detail}",
        f"reattach_every_turn: {reattach_every_turn}",
        "images:",
    ]
    if image_paths:
        lines.extend(f"  - {path}" for path in image_paths)
    else:
        lines.append("  - none")
    return lines


def _print_config(
    *,
    cfg,
    model_name: str,
    image_paths: tuple[str, ...],
    image_detail: str,
    reattach_every_turn: bool,
    transcript_path: Path | None,
) -> None:
    print("Chat VLM multimodal prompt runner configuration:")
    print(f"  config_path: {DEFAULT_CONFIG_PATH}")
    print(f"  model: {model_name}")
    print(f"  chat_vlm_input_model: {cfg.chat_vlm_input_model}")
    print(f"  image_paths: {len(image_paths)}")
    print(f"  image_detail: {image_detail}")
    print(f"  reattach_every_turn: {reattach_every_turn}")
    print(f"  transcript: {transcript_path if transcript_path is not None else 'disabled'}")


def _run_turn(
    agent: Agent[str],
    *,
    history: list[ModelMessage],
    user_text: str,
    image_paths: tuple[str, ...],
    image_detail: str,
    include_images: bool,
    show_prompt: bool,
) -> tuple[str, list[ModelMessage]]:
    prompt = _build_turn_prompt(
        user_text,
        image_paths=image_paths,
        image_detail=image_detail,
        include_images=include_images,
    )

    if show_prompt:
        print()
        print("Constructed prompt:")
        print(_render_prompt_summary(prompt))
        print()

    result = agent.run_sync(prompt, message_history=history)
    output = getattr(result, "output", None) or getattr(result, "data", "")
    return str(output), result.all_messages()


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    cfg = load_default_config()
    model_name = args.model or cfg.chat_vlm_input_model
    image_paths = _resolve_image_paths(args.images)
    log_dir = None if args.no_log else Path(args.log_dir).expanduser().resolve()
    transcript_path = _create_transcript_path(log_dir)

    agent = _build_chat_agent(model_name)
    history: list[ModelMessage] = []

    if args.show_config:
        _print_config(
            cfg=cfg,
            model_name=model_name,
            image_paths=image_paths,
            image_detail=args.detail,
            reattach_every_turn=args.reattach_every_turn,
            transcript_path=transcript_path,
        )
        print()

    _append_transcript(
        transcript_path,
        "SESSION",
        "\n".join(
            _session_header_lines(
                model_name=model_name,
                image_detail=args.detail,
                reattach_every_turn=args.reattach_every_turn,
                image_paths=image_paths,
            )
        ),
    )

    if args.prompt:
        output, history = _run_turn(
            agent,
            history=history,
            user_text=args.prompt,
            image_paths=image_paths,
            image_detail=args.detail,
            include_images=bool(image_paths),
            show_prompt=args.show_prompt,
        )
        _append_transcript(transcript_path, "USER", args.prompt)
        _append_transcript(transcript_path, "MODEL", output)
        print(output)
        return 0

    print("Interactive multimodal chat runner. Type `exit` or `quit` to stop.")
    if image_paths:
        print(f"Attached images: {len(image_paths)}")
    else:
        print("No images attached. You can still test the text path.")

    first_turn = True
    while True:
        user_text = input("\nchat-vlm-test> ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            return 0

        include_images = bool(image_paths) and (first_turn or args.reattach_every_turn)
        output, history = _run_turn(
            agent,
            history=history,
            user_text=user_text,
            image_paths=image_paths,
            image_detail=args.detail,
            include_images=include_images,
            show_prompt=args.show_prompt,
        )
        _append_transcript(transcript_path, "USER", user_text)
        _append_transcript(transcript_path, "MODEL", output)

        print()
        print(output)
        first_turn = False


if __name__ == "__main__":
    raise SystemExit(main())
