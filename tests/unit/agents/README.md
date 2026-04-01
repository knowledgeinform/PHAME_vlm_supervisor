# Agent Tests

This folder is for focused agent checks that are easier to run than the full
`chat.py` or `chat_vlm.py` flows.

Current runner:

- `run_windchill_clip_retrieval.py`
  - Runs the Windchill retrieval agent in isolation using values from
    `configs/default_config.yaml`
  - Supports text queries, optional image paths, configurable `top_k`, and
    retrieval log output
- `run_chat_vlm_multimodal_prompt.py`
  - Chats with the multimodal model configured by `CHAT_VLM_INPUT_MODEL`
  - Reuses the same multimodal prompt-construction helper as `chat_vlm.py`
  - Supports repeated `--image` inputs, optional prompt summaries, and session
    transcript logging
