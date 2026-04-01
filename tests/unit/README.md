# Unit Test Workspace

This directory is the home for isolated tests and runners that exercise pieces of the
system without going through the full chat or supervisor stack.

Suggested layout:

- `tests/unit/agents`
  - agent-focused runners and unit tests
- `tests/unit/features`
  - lower-level feature or subsystem tests
- `tests/unit/artifacts`
  - optional local outputs from test runners

The first isolated runner lives under `tests/unit/agents` and targets the
Windchill retrieval agent.

Recent additions:

- `tests/unit/features/test_chat_vlm_prompting.py`
  - covers multimodal prompt assembly and image-tag parsing for `chat_vlm`
- `tests/unit/agents/run_chat_vlm_multimodal_prompt.py`
  - interactive multimodal chat runner using the default configured VLM model
