from __future__ import annotations

import re

from pathlib import Path
from typing import Sequence

from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent, ImageUrl, ModelMessage, UserContent


IMAGE_TAG_PATTERN = re.compile(r"\[(?:image|images|img)\s*:\s*([^\]]+)\]", re.IGNORECASE)


def _extract_image_paths(raw_user: str, base_dir: Path) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    image_paths: list[str] = []
    missing_paths: list[str] = []

    for match in IMAGE_TAG_PATTERN.findall(raw_user):
        for candidate in re.split(r"[;,]", match):
            value = candidate.strip().strip('"').strip("'")
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = (base_dir / path).resolve()
            if path.exists():
                image_paths.append(str(path))
            else:
                missing_paths.append(str(path))

    clean_user = IMAGE_TAG_PATTERN.sub("", raw_user)
    clean_user = re.sub(r"\s+", " ", clean_user).strip()
    if not clean_user and image_paths:
        clean_user = "Use the attached image inputs to guide the design."

    return clean_user, tuple(dict.fromkeys(image_paths)), tuple(dict.fromkeys(missing_paths))


def _run_agent_sync(
    agent: Agent,
    prompt: str | Sequence[UserContent],
    *,
    deps=None,
    event_handler=None,
    message_history: Sequence[ModelMessage] | None = None,
):
    result = agent.run_sync(
        prompt,
        deps=deps,
        message_history=message_history,
        event_stream_handler=event_handler,
    )
    return getattr(result, "output", None) or getattr(result, "data", "")


def _build_multimodal_prompt(
    intro_sections: Sequence[str],
    *,
    image_paths: Sequence[str] = (),
    named_images: Sequence[tuple[str, str]] = (),
    image_detail: str = "high",
) -> list[UserContent]:
    prompt_parts: list[UserContent] = []
    intro = "\n\n".join(section.strip() for section in intro_sections if section and section.strip())
    if intro:
        prompt_parts.append(intro)

    if image_paths:
        prompt_parts.append(
            f"User reference images follow in the same order they were provided. "
            f"Inspect all {len(image_paths)} image(s) carefully."
        )
        for path in image_paths:
            prompt_parts.append(_image_url_content(path, detail=image_detail))

    for label, path in named_images:
        prompt_parts.append(f"Next attached image corresponds to the `{label}` view.")
        prompt_parts.append(_image_url_content(path, detail=image_detail))

    return prompt_parts


def _image_url_content(path: str | Path, *, detail: str = "high") -> ImageUrl:
    image = BinaryContent.from_path(path)
    return ImageUrl(
        url=image.data_uri,
        media_type=image.media_type,
        vendor_metadata={"detail": detail},
    )
