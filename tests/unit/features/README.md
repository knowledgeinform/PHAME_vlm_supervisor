# Feature Tests

This folder is reserved for isolated tests of non-agent features such as:

- Windchill retrieval helpers
- CAD rendering utilities
- prompt formatting helpers
- config-driven pipeline components

Current additions:

- `test_step_rendering.py`
  - unit tests for the shared STEP render helper and the Windchill retrieval wrapper
- `test_chat_vlm_prompting.py`
  - unit tests for the multimodal prompt helper reused by `chat_vlm`
  - covers image tag parsing, prompt part ordering, and image detail metadata
- `run_step_render_diagnostics.py`
  - live diagnostic runner for the STEP -> SVG -> PNG path used by:
  - Windchill retrieval preview rendering
  - the final render artifacts saved by `chat_vlm`

Example commands:

```bash
./.venv/bin/python -m unittest discover -s tests/unit/features -p 'test_*.py'
```

```bash
./.venv/bin/python tests/unit/features/run_step_render_diagnostics.py --force
```
