# chat.py
from pydantic_ai.messages import ModelMessage
from phame.agents.supervisor import supervisor_agent, SupervisorDeps
from phame.config import load_default_config

from phame.agents.librarian import LibrarianDeps
from phame.agents.utils import (
    build_on_events,
    generate_project_folder,
    build_cad_deps,
    build_windchill_deps,
)
from phame.haystack.trusted_references_rag import make_chroma_document_store, build_rag_pipeline

from pathlib import Path
import re

import sys
if sys.platform.startswith("win"):
    """
    Symptom (Windows)                Likely cause                                                                Why it shows up only on Windows
    -------------------------------- -------------------------------------------------------------------------   --------------------------------------------------------------
    5-10 min pause after each        The blocking run_sync call is executed on the default Windows Proactor      Windows → asyncio uses the Proactor policy by default, which does not 
    tool call (i.e. after            event loop. When a blocking HTTP request (Portkey/OpenAI) is made from      automatically run blocking code in a thread. The request sits on the
    librarian_agent.run_sync,        inside an async handler (on_events), the loop cannot process the next       main thread and the stream handler blocks, so everything downstream 
    plan_designer_agent.run_sync,    I/O event until the request finishes. On Linux the default selector loop    (printing, next tool call) appears frozen.
    solidworks_macro_agent.run_sync) can hand-off the blocking call to a thread pool more gracefully,
    so you don't see the stall.

    No stall on Linux                Linux's default selector loop (asyncio.SelectorEventLoop) automatically      Different default loop implementation.
                                     runs blocking calls in a thread pool when they are awaited inside an async
                                     coroutine.

    Same code, same network          The delay is not network latency but the event-loop thread-blocking.        -
    """
    import asyncio
    # Switch to the selector loop which can off‑load blocking calls to a thread pool
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    

# Load chat runtime settings from config instead of importing constants from supervisor.
cfg = load_default_config()
CHROMA_PERSIST = cfg.chroma_persist
LIBRARIAN_EMBED_MODEL = cfg.librarian_embedding_model
LIBRARIAN_CHAT_MODEL = cfg.librarian_chat_model
CAD_GENERATION_AGENT_TYPE = cfg.cad_generation_agent_type
SOLIDWORKS_MACRO_EXAMPLES = [Path(p) for p in cfg.solidworks_macro_examples]
WINDCHILL_CHROMA_PERSIST = cfg.windchill_chroma_persist
WINDCHILL_EXPORT_DIR = cfg.windchill_export_dir
WINDCHILL_EMBED_MODEL = cfg.windchill_embedding_model
WINDCHILL_TOP_K = cfg.windchill_top_k
LOG_LEVEL = cfg.log_level
LOG_WRAP_COL = cfg.log_wrap_col
CHAT_MODEL = cfg.chat_model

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
        clean_user = "Use the attached reference image(s) to guide this design."

    return clean_user, tuple(dict.fromkeys(image_paths)), tuple(dict.fromkeys(missing_paths))



# textbook_rag = build_rag_pipeline()
document_store = make_chroma_document_store(persist_path=CHROMA_PERSIST)

textbook_rag = build_rag_pipeline(
    document_store,
    LIBRARIAN_EMBED_MODEL,
    llm_model=LIBRARIAN_CHAT_MODEL,
)


windchill_deps = build_windchill_deps(
    persist_path=WINDCHILL_CHROMA_PERSIST,
    export_dir=WINDCHILL_EXPORT_DIR,
    embedding_model=WINDCHILL_EMBED_MODEL,
    top_k=WINDCHILL_TOP_K,
)

deps = SupervisorDeps(
    librarian_deps=LibrarianDeps(textbook_rag=textbook_rag),
    cad_generation_agent_deps=build_cad_deps(mode=CAD_GENERATION_AGENT_TYPE, example_dirs=SOLIDWORKS_MACRO_EXAMPLES),
    windchill_deps=windchill_deps,
    windchill_cad_generation_agent_deps=build_cad_deps(
        mode="WINDCHILL_CADQUERY",
        windchill_deps=windchill_deps,
    ),
    project_folder=generate_project_folder(cad_mode=CAD_GENERATION_AGENT_TYPE),
    log_level=LOG_LEVEL,
    log_wrap_col=LOG_WRAP_COL,
    )
supervisor_history: list[ModelMessage] = []


from pydantic import BaseModel

class SupervisorAnswer(BaseModel):
    answer: str
    used_librarian: bool

"""
###############################################################################
Main Chat Loop
###############################################################################
"""
while True:
    raw_user = input("\nyou> ").strip()
    user, image_paths, missing_image_paths = _extract_image_paths(raw_user, Path.cwd())
    # save user input
    with open(deps.project_folder / "user_inputs"/ "inputs.txt", "a") as fp:
        fp.write("USER INPUT FROM CHAT.PY:\n\n")
        fp.write(raw_user)
        if image_paths:
            fp.write("\n\nPARSED IMAGE PATHS:\n")
            fp.write("\n".join(image_paths))
        fp.write("\n\n")

    if user.lower() in {"exit", "quit"}:
        break

    if missing_image_paths:
        print("chat> warning: the following image paths were not found:", flush=True)
        for missing in missing_image_paths:
            print(f"  - {missing}", flush=True)

    deps.current_spec = ""
    deps.current_request_image_paths = image_paths

    result = supervisor_agent.run_sync(
        user, 
        deps=deps, 
        message_history=supervisor_history,
        event_stream_handler=build_on_events(
            "supervisor",
            deps.project_folder / "agent_logs",
            log_level=LOG_LEVEL,
            wrap_col=LOG_WRAP_COL,
        )
        )
    
    print("supervisor>", getattr(result, "output", None) or getattr(result, "data", ""))

    # Persist supervisor conversation
    supervisor_history = result.all_messages()  # :contentReference[oaicite:3]{index=3}
    
    ###########################################################
    """
    Below is an alternate run paradigm with agent.run_stream_sync()
    
    It's kind nice because you can chat with the supervisor while other agents are running
    
    """
    
    # streamed = supervisor_agent.run_stream_sync(
    #     user,
    #     deps=deps,
    #     message_history=supervisor_history,
    #     event_stream_handler=on_events_status,
    #     output_type=SupervisorAnswer        
    #     )
    # print("supervisor> ", end="", flush=True)

    # # prev = ""
    # # for full in streamed.stream_text(delta=False):
    # #     # print only what’s new since last chunk
    # #     print(full[len(prev):], end="", flush=True)
    # #     prev = full

    # # # Ensure the run is “complete” and you can safely read output/history
    # # output = streamed.get_output()
    
    # # (You can still stream events/text deltas if you want, but final output is structured)
    # final = streamed.get_output()
    # print(final.answer)
    
    # supervisor_history = streamed.all_messages()
    
