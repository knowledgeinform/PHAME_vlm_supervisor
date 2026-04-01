from __future__ import annotations

import difflib
import re

from phame.llm.basemodels import DesignPlan, DesignPlanCritic


_LIST_ITEM_RE = re.compile(r"^(?:\d+[.)]|[-*])\s+")


def _split_structured_items(text: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if current:
                items.append(" ".join(current))
                current = []
            continue

        if _LIST_ITEM_RE.match(line):
            if current:
                items.append(" ".join(current))
            current = [line]
            continue

        if current:
            current.append(line)
        else:
            current = [line]

    if current:
        items.append(" ".join(current))

    return items


def _format_diff_block(before_label: str, before_text: str, after_label: str, after_text: str) -> str:
    before_items = _split_structured_items(before_text)
    after_items = _split_structured_items(after_text)

    if before_items == after_items:
        return "No changes."

    diff_lines = list(
        difflib.unified_diff(
            before_items,
            after_items,
            fromfile=before_label,
            tofile=after_label,
            lineterm="",
        )
    )
    return "\n".join(diff_lines) if diff_lines else "No changes."


def format_design_plan_changes(
    original_plan: DesignPlan,
    revised_plan: DesignPlan | DesignPlanCritic,
) -> str:
    title_before = original_plan.title.strip() or "(empty)"
    title_after = revised_plan.title.strip() or "(empty)"

    title_section = (
        f"Before: {title_before}\nAfter: {title_after}"
        if title_before != title_after
        else f"Unchanged: {title_after}"
    )

    sections = [
        "Design Plan Changes After Critique",
        "Title:\n" + title_section,
        "Rationale Diff:\n"
        + _format_diff_block(
            "original rationale",
            original_plan.rationale,
            "revised rationale",
            revised_plan.rationale,
        ),
        "Plan Diff:\n"
        + _format_diff_block(
            "original plan",
            original_plan.plan,
            "revised plan",
            revised_plan.plan,
        ),
    ]
    return "\n\n".join(sections)
