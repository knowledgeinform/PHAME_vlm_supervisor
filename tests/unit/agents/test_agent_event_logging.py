from __future__ import annotations

import asyncio
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace

from pydantic_ai import FunctionToolResultEvent
from pydantic_ai.messages import ToolReturnPart

from phame.agents.utils import _AGENT_LOGGERS, on_events


async def _event_stream(*events):
    for event in events:
        yield event


def _close_cached_loggers() -> None:
    for logger in _AGENT_LOGGERS.values():
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
    _AGENT_LOGGERS.clear()


class TestAgentEventLogging(unittest.TestCase):
    def tearDown(self) -> None:
        _close_cached_loggers()

    def test_tool_result_logs_full_windchill_payload(self) -> None:
        payload = "\n\n".join(
            [
                "Reference 1\nModel: BRACKET-A",
                "Reference 2\nModel: BRACKET-B",
                "Reference 3\nModel: BRACKET-C",
            ]
        )
        event = FunctionToolResultEvent(
            result=ToolReturnPart(
                tool_name="windchill_clip_retrieval",
                tool_call_id="call-123",
                content=payload,
            )
        )
        ctx = SimpleNamespace(messages=[])

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            asyncio.run(
                on_events(
                    ctx,
                    _event_stream(event),
                    agent_label="windchill-clip-retrieval",
                    agent_logs_dir=log_dir,
                )
            )

            log_text = (log_dir / "windchill-clip-retrieval.log").read_text(encoding="utf-8")

        self.assertIn("tool-result call-123 (windchill_clip_retrieval)", log_text)
        self.assertIn("tool-result payload", log_text)
        self.assertIn("Reference 1", log_text)
        self.assertIn("Reference 2", log_text)
        self.assertIn("Reference 3", log_text)


if __name__ == "__main__":
    unittest.main()
