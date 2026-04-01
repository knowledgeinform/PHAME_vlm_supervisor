from __future__ import annotations

import base64
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace

from pydantic_ai.messages import ImageUrl

from phame.agents.chat_vlm_prompting import (
    _build_multimodal_prompt,
    _extract_image_paths,
    _run_agent_sync,
)


_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMB/axlq9sAAAAASUVORK5CYII="
)


def _write_png(path: Path) -> None:
    path.write_bytes(_PNG_1X1)


class _RecordingAgent:
    def __init__(self, *, output=None, data=None) -> None:
        self.output = output
        self.data = data
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run_sync(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return SimpleNamespace(output=self.output, data=self.data)


class TestChatVLMPrompting(unittest.TestCase):
    def test_build_multimodal_prompt_includes_reference_and_named_images_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            user_image = tmp_path / "user.png"
            front_image = tmp_path / "front.png"
            _write_png(user_image)
            _write_png(front_image)

            prompt = _build_multimodal_prompt(
                [
                    " Review the attached request. ",
                    "",
                    "Focus on what is directly visible.",
                ],
                image_paths=[str(user_image)],
                named_images=[("front", str(front_image))],
            )

            self.assertEqual(
                prompt[0],
                "Review the attached request.\n\nFocus on what is directly visible.",
            )
            self.assertEqual(
                prompt[1],
                "User reference images follow in the same order they were provided. "
                "Inspect all 1 image(s) carefully.",
            )
            self.assertIsInstance(prompt[2], ImageUrl)
            self.assertEqual(prompt[2].media_type, "image/png")
            self.assertEqual(prompt[2].vendor_metadata, {"detail": "high"})
            self.assertEqual(prompt[3], "Next attached image corresponds to the `front` view.")
            self.assertIsInstance(prompt[4], ImageUrl)
            self.assertEqual(prompt[4].media_type, "image/png")

    def test_build_multimodal_prompt_respects_image_detail_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = tmp_path / "detail.png"
            _write_png(image_path)

            prompt = _build_multimodal_prompt(
                ["Inspect this image carefully."],
                image_paths=[str(image_path)],
                image_detail="low",
            )

            self.assertIsInstance(prompt[2], ImageUrl)
            self.assertEqual(prompt[2].vendor_metadata, {"detail": "low"})
            self.assertTrue(prompt[2].url.startswith("data:image/png;base64,"))

    def test_extract_image_paths_resolves_relative_paths_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a_path = tmp_path / "a.png"
            _write_png(a_path)

            clean_user, image_paths, missing_paths = _extract_image_paths(
                'Need a mounting bracket [images: a.png, "a.png", missing.png]',
                tmp_path,
            )

            self.assertEqual(clean_user, "Need a mounting bracket")
            self.assertEqual(image_paths, (str(a_path.resolve()),))
            self.assertEqual(missing_paths, (str((tmp_path / "missing.png").resolve()),))

    def test_extract_image_paths_supplies_default_text_when_only_images_are_given(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = tmp_path / "only.png"
            _write_png(image_path)

            clean_user, image_paths, missing_paths = _extract_image_paths(
                "[image: only.png]",
                tmp_path,
            )

            self.assertEqual(clean_user, "Use the attached image inputs to guide the design.")
            self.assertEqual(image_paths, (str(image_path.resolve()),))
            self.assertEqual(missing_paths, ())

    def test_run_agent_sync_passes_message_history_through(self) -> None:
        agent = _RecordingAgent(data="ok")
        history = [SimpleNamespace(role="user", content="earlier turn")]

        output = _run_agent_sync(
            agent,
            ["latest turn"],
            message_history=history,
            deps="deps-value",
            event_handler="event-handler",
        )

        self.assertEqual(output, "ok")
        self.assertEqual(len(agent.calls), 1)
        args, kwargs = agent.calls[0]
        self.assertEqual(args, (["latest turn"],))
        self.assertEqual(kwargs["message_history"], history)
        self.assertEqual(kwargs["deps"], "deps-value")
        self.assertEqual(kwargs["event_stream_handler"], "event-handler")


if __name__ == "__main__":
    unittest.main()
