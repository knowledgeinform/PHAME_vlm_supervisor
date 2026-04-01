from __future__ import annotations

import tempfile
import unittest

from pathlib import Path

from phame.agents.reporting import format_design_plan_changes
from phame.agents.utils import _AGENT_LOGGERS, _format_structured_payload_for_log, log_agent_note
from phame.llm.basemodels import DesignPlan, DesignPlanCritic


def _close_cached_loggers() -> None:
    for logger in _AGENT_LOGGERS.values():
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
    _AGENT_LOGGERS.clear()


class TestReportingAndLogFormatting(unittest.TestCase):
    def tearDown(self) -> None:
        _close_cached_loggers()

    def test_structured_plan_payload_formats_as_readable_sections(self) -> None:
        payload = (
            '{"title":"Slice Bracket","rationale":"- Preserve the frame\\n- Keep fastener pads",'
            '"plan":"1. Sketch the outer frame\\n2. Add openings\\n3. Extrude the slice"}'
        )

        formatted = _format_structured_payload_for_log(payload, width=120)

        self.assertIn("Title:\nSlice Bracket", formatted)
        self.assertIn("Rationale:\n- Preserve the frame", formatted)
        self.assertIn("Plan:\n1. Sketch the outer frame", formatted)

    def test_design_plan_change_summary_highlights_before_after_diff(self) -> None:
        original = DesignPlan(
            title="Slice Bracket",
            rationale="- Preserve open frame\n- Keep slice depth",
            plan="1. Sketch the frame\n2. Cut the center window\n3. Add holes",
        )
        revised = DesignPlanCritic(
            title="Slice Bracket Revised",
            issues="- Hole family separation was unclear",
            rationale="- The original plan mixed mounting and board holes",
            fix="- Split #10 and #4 hole placement into separate steps",
            plan=(
                "1. Sketch the frame\n"
                "2. Cut the center window\n"
                "3. Add #10 mounting holes on outer pads\n"
                "4. Add #4 board holes on the inner rail"
            ),
        )

        summary = format_design_plan_changes(original, revised)

        self.assertIn("Design Plan Changes After Critique", summary)
        self.assertIn("Before: Slice Bracket", summary)
        self.assertIn("After: Slice Bracket Revised", summary)
        self.assertIn("--- original plan", summary)
        self.assertIn("+++ revised plan", summary)
        self.assertIn("-3. Add holes", summary)
        self.assertIn("+3. Add #10 mounting holes on outer pads", summary)

    def test_log_agent_note_writes_separate_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            log_agent_note(
                "chat-vlm-plan-critic",
                log_dir,
                "plan changes after critique",
                "Plan Diff:\n- old step\n+ new step",
            )

            log_text = (log_dir / "chat-vlm-plan-critic.log").read_text(encoding="utf-8")

        self.assertIn("chat-vlm-plan-critic plan changes after critique:", log_text)
        self.assertIn("Plan Diff:", log_text)
        self.assertIn("+ new step", log_text)


if __name__ == "__main__":
    unittest.main()
