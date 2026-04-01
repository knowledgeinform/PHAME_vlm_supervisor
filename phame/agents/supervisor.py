# supervisor.py
from dataclasses import dataclass, field

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from phame.agents.librarian import librarian_agent, LibrarianDeps
from phame.agents.windchill_clip_retrieval import (
    WindchillClipRetrievalDeps,
    windchill_clip_retrieval_agent,
)
from phame.agents.design_agents import (
    build_design_plan_agent,
    build_design_critic_agent,
    build_windchill_design_plan_agent,
    build_windchill_design_critic_agent,
    build_solidworks_macro_agent,
    build_cadquery_macro_agent,
    build_cadquery_fixing_agent,
    build_windchill_cadquery_agent,
    build_windchill_cadquery_fixing_agent,
)
from phame.llm.utils import _build_openai_model
from phame.agents.utils import (
    CadGenAgentDeps,
    SolidworksExampleDeps,
    CadQueryGenDeps,
    WindchillDeps,
    WindchillCadGenDeps,
    build_on_events,
)
from phame.config import load_default_config

from typing import Literal, Optional
from pathlib import Path

import os

import subprocess
import sys

"""
The @dataclass decorator rewrites/augments the class by auto-generating a 
common boilerplate.  
We want an instance of SupervisorDeps to be independent from every other 
instance to prevent shared memory between instances. 

field(default_factory=list)
When constructing a new SupervisorDeps, call list() to create a fresh empty
list for this instance.

Those are two separate lists inside one SupervisorDeps instance, so librarian 
and solidworks_ designer maintain separate threads.

Caveat: If you reuse the same SupervisorDeps object across multiple chats/users, 
then those histories persist and are shared across those runs. We want per-user 
isolation, so we need to create/store a SupervisorDeps per user/session.

Right now we only run this for an isolated user locally, but here's a 
consideration for future development: 
Create a new deps for each request, but persist histories separately (stateless server)

def build_deps_for_request(session_id: str) -> SupervisorDeps:
    librarian_history = load_history(session_id, "librarian")  # returns list[ModelMessage]
    design_history = load_history(session_id, "design")

    return SupervisorDeps(
        librarian_deps=make_librarian_deps(),   # build/connect resources
        librarian_history=librarian_history,
        design_deps=make_design_deps(),
        design_history=design_history,
    )

TODO: We should make a fastAPI call with a webserver to demo so we're not tied to the 
command line


TODO: Solidworks Designer does not have any dependencies yet.  Things it could have
Examples of what to put in `deps` for `agent.run_sync(..., deps=...)` (i.e., server-side
dependencies and state that should NOT be exposed as LLM-visible tool parameters):

- Service clients / handles
  - Database connections / repositories (Postgres, Mongo, Redis)
  - Vector DB clients / document stores (Chroma, Pinecone, Weaviate, Elasticsearch)
  - HTTP clients (e.g., httpx.Client), SDK clients (GitHub, Slack, Jira, Notion, S3)
  - Queue / pubsub producers

- RAG + retrieval components
  - Retriever/search objects
  - Embedder instances
  - Reranker instances
  - Retrieval settings (top_k, filters, namespaces)
  - Knowledge-base namespace / tenant routing

- Configuration
  - Model names, temperature defaults
  - Feature flags (enable_tools, enable_rag, etc.)
  - Environment settings (base URLs)
  - Timeouts / retry policies
  - Routing policy knobs (when to call which specialist)

- Security / identity (server-side only)
  - User id / tenant id (non-sensitive identifiers)
  - Auth tokens for downstream services (handle carefully; avoid accidental logging)
  - Permissions/roles (what actions/tools are allowed)

- Per-session / per-conversation state
  - Message histories (e.g., list[ModelMessage])
  - Conversation memory / scratch state (selected file, current project, open PR id)
  - Small caches (recent retrieval results, dedup sets)

- Utilities
  - Logger
  - Clock/time provider (useful for testing)
  - Metrics/tracing hooks
  - random.Random instance for reproducible tests

- Domain-specific objects
  - Current document / active workspace model
  - Parsers/validators (schemas, Pydantic models)
  - Business rules engine / calculators

What NOT to put in deps:
- Anything the LLM should choose/modify directly (make those explicit tool parameters).
- Huge raw data blobs (prefer IDs/handles and fetch on demand).
- Sensitive secrets you might accidentally print/log (keep exposure minimal and secure).

"""

# Load runtime defaults from config.
cfg = load_default_config()

# textbook_rag = build_rag_pipeline()
# CHROMA_PERSIST = "./chroma_db/trusted_ref_subset"
CHROMA_PERSIST = cfg.chroma_persist
WINDCHILL_CHROMA_PERSIST = cfg.windchill_chroma_persist
WINDCHILL_EXPORT_DIR = cfg.windchill_export_dir
WINDCHILL_EMBED_MODEL = cfg.windchill_embedding_model
SUPERVISOR_CHAT_MODEL = cfg.supervisor_chat_model
PLAN_DESIGNER_CHAT_MODEL = cfg.plan_designer_chat_model
PLAN_CRITIC_CHAT_MODEL = cfg.plan_critic_chat_model
WINDCHILL_DESIGNER_CHAT_MODEL = cfg.windchill_designer_chat_model
WINDCHILL_CRITIC_CHAT_MODEL = cfg.windchill_critic_chat_model
CAD_GENERATION_CHAT_MODEL = cfg.cad_generation_chat_model
CAD_FIXING_CHAT_MODEL = cfg.cad_fixing_chat_model
WINDCHILL_CAD_GENERATION_CHAT_MODEL = cfg.windchill_cad_generation_chat_model
WINDCHILL_CAD_FIXING_CHAT_MODEL = cfg.windchill_cad_fixing_chat_model
SOLIDWORKS_MACRO_EXAMPLES = [Path(p) for p in cfg.solidworks_macro_examples]
CAD_GENERATION_AGENT_TYPE = cfg.cad_generation_agent_type
FORCE_WINDCHILL_MODE = cfg.force_windchill_mode
WINDCHILL_TOP_K = cfg.windchill_top_k

# Logging level for event log files.
# Valid values: "INFO", "DEBUG", "TRACE" (most verbose)
LOG_LEVEL = cfg.log_level
# Max characters per line for wrapped file logs.
# Use <= 0 to disable wrapping.
LOG_WRAP_COL = cfg.log_wrap_col

match CAD_GENERATION_AGENT_TYPE:
    case "CADQUERY":
        print("CAD Query Agent selected for CAD Generation")
        cad_generation_agent = build_cadquery_macro_agent(
            model_name=CAD_GENERATION_CHAT_MODEL
        )
    case "SOLIDWORKS":
        print("Solidworks Agent selected for CAD Generation")
        cad_generation_agent = build_solidworks_macro_agent(
            model_name=CAD_GENERATION_CHAT_MODEL
        )
    case _:
        raise ValueError(f"No matching case for value: {CAD_GENERATION_AGENT_TYPE}")

windchill_cad_generation_agent = build_windchill_cadquery_agent(
    model_name=WINDCHILL_CAD_GENERATION_CHAT_MODEL
)

DEFAULT_GENERIC_CAD_MODE = CAD_GENERATION_AGENT_TYPE
_WINDCHILL_HINTS = (
    "windchill",
    "style of",
    "in the style",
    "similar to existing",
    "reference part",
    "reference parts",
    "existing part",
    "existing parts",
    "bookbolt",
    "slice",
    "enclosure",
)
_FOLLOWUP_HINTS = (
    "also",
    "and",
    "make it",
    "change it",
    "update it",
    "revise it",
    "keep",
    "add",
    "remove",
    "instead",
    "what if",
)
       
@dataclass
class SupervisorDeps:
    librarian_deps: LibrarianDeps
    cad_generation_agent_deps: CadGenAgentDeps
    windchill_deps: WindchillDeps | None = None
    windchill_cad_generation_agent_deps: WindchillCadGenDeps | None = None
    plan_designer_deps: None = None
    plan_critic_deps: None = None
    design_mode: Literal["GENERIC", "WINDCHILL"] = "GENERIC"
    cad_mode: Literal["CADQUERY", "SOLIDWORKS", "WINDCHILL_CADQUERY"] = DEFAULT_GENERIC_CAD_MODE
    current_spec: str = ""
    windchill_reference_packet: str = ""
    current_request_image_paths: tuple[str, ...] = field(default_factory=tuple)
    librarian_history: list[ModelMessage] = field(default_factory=list)    
    plan_designer_history: list[ModelMessage] = field(default_factory=list)
    windchill_designer_history: list[ModelMessage] = field(default_factory=list)
    plan_critic_history: list[ModelMessage] = field(default_factory=list)    
    windchill_critic_history: list[ModelMessage] = field(default_factory=list)
    cad_generation_agent_history: list[ModelMessage] = field(default_factory=list)
    windchill_cad_generation_agent_history: list[ModelMessage] = field(default_factory=list)
    project_folder: Path = "./"
    log_level: str = LOG_LEVEL
    log_wrap_col: int = LOG_WRAP_COL
    part_iteration: int = 0
    cur_part_file: Path = None


def _agent_event_handler(ctx: RunContext[SupervisorDeps], agent_label: str):
    return build_on_events(
        agent_label,
        ctx.deps.project_folder / "agent_logs",
        log_level=ctx.deps.log_level,
        wrap_col=ctx.deps.log_wrap_col,
    )


def _looks_like_windchill_request(question: str) -> bool:
    q = question.lower()
    return any(hint in q for hint in _WINDCHILL_HINTS)


def _looks_like_followup(question: str) -> bool:
    q = question.lower().strip()
    if len(q.split()) <= 12:
        return True
    return any(q.startswith(hint) for hint in _FOLLOWUP_HINTS)


def _should_use_windchill_route(ctx: RunContext[SupervisorDeps], question: str) -> bool:
    if FORCE_WINDCHILL_MODE:
        return True
    if _looks_like_windchill_request(question):
        return True
    if ctx.deps.current_request_image_paths:
        return True
    if (
        ctx.deps.design_mode == "WINDCHILL"
        and ctx.deps.windchill_reference_packet
        and _looks_like_followup(question)
    ):
        return True
    return False


def _reset_to_generic_route(ctx: RunContext[SupervisorDeps], question: str) -> None:
    ctx.deps.design_mode = "GENERIC"
    ctx.deps.cad_mode = DEFAULT_GENERIC_CAD_MODE
    ctx.deps.current_spec = question
    ctx.deps.windchill_reference_packet = ""
    if ctx.deps.windchill_cad_generation_agent_deps is not None:
        ctx.deps.windchill_cad_generation_agent_deps.active_query_image_paths = ()


def _set_windchill_route(
    ctx: RunContext[SupervisorDeps],
    question: str,
    refresh_references: bool = True,
) -> None:
    ctx.deps.design_mode = "WINDCHILL"
    ctx.deps.cad_mode = "WINDCHILL_CADQUERY"
    ctx.deps.current_spec = question
    if ctx.deps.windchill_cad_generation_agent_deps is not None:
        ctx.deps.windchill_cad_generation_agent_deps.active_query_image_paths = tuple(
            ctx.deps.current_request_image_paths
        )
    if refresh_references and ctx.deps.windchill_deps is not None:
        ctx.deps.windchill_reference_packet = _retrieve_windchill_reference_packet(
            ctx,
            question,
            top_k=WINDCHILL_TOP_K,
        )


def _ensure_design_route(ctx: RunContext[SupervisorDeps], question: str) -> None:
    if ctx.deps.current_spec == question:
        return

    if _should_use_windchill_route(ctx, question):
        _set_windchill_route(ctx, question, refresh_references=True)
    else:
        _reset_to_generic_route(ctx, question)


def _append_windchill_context(ctx: RunContext[SupervisorDeps], prompt: str) -> str:
    if ctx.deps.design_mode != "WINDCHILL":
        return prompt
    sections = [prompt]
    if ctx.deps.current_request_image_paths:
        sections.append(
            "User-supplied reference image paths:\n"
            + "\n".join(f"- {path}" for path in ctx.deps.current_request_image_paths)
        )
    if ctx.deps.windchill_reference_packet:
        sections.append(
            "Windchill multimodal reference packet "
            "(tabular description + STEP asset + image asset):\n"
            f"{ctx.deps.windchill_reference_packet}"
        )
    return "\n\n".join(sections)


def _retrieve_windchill_reference_packet(
    ctx: RunContext[SupervisorDeps],
    question: str,
    top_k: int = WINDCHILL_TOP_K,
) -> str:
    if ctx.deps.windchill_deps is None:
        return "Windchill references are unavailable because windchill_deps is not configured."

    retrieval_deps = WindchillClipRetrievalDeps(
        windchill_deps=ctx.deps.windchill_deps,
        active_query_image_paths=tuple(ctx.deps.current_request_image_paths),
        top_k=top_k,
        retrieval_log_dir=ctx.deps.project_folder / "retrieval_logs",
    )
    result = windchill_clip_retrieval_agent.run_sync(
        question,
        deps=retrieval_deps,
        event_stream_handler=_agent_event_handler(ctx, "windchill-clip-retrieval"),
    )
    return getattr(result, "output", None) or getattr(result, "data", "")

supervisor_agent_chat_model = _build_openai_model(
    model_name=SUPERVISOR_CHAT_MODEL
    )

"""
Sample prompt: 
Can you design me a bracket for bookshelf which I could mount on a wall. I'm looking for a material that will work in a house setting for a shelf that will hold  least 200 lbs and be about 6 ft long.  Not sure how many brackets I should use 

Make me a picnic table for a toddler.  It will be 2ft tall.  and it will have a rectangular surface that is 18 in by 40 in.  its legs will be on the narrow ends of each side of the table.  The legs will cross on each of the narrow sides.  For each legs use a 2 by 6 beam that is cut at an angle.  The table surface can be made of strong plywood.  Go!
"""
supervisor_agent = Agent(
    supervisor_agent_chat_model,
    deps_type=SupervisorDeps,
    system_prompt=(
        "You are the Supervisor.\n"
        "For sanity, you can use `create_cad_design_pyfile` to query a printout of its reference macros.\n"
        "Delegate all other knowledge-base / factual questions to the Librarian using `ask_librarian`.\n"
        "\n"
        "Otherwise, for any design request from the user, you will follow a routing-aware process in sequence.\n"
        "The steps, listed in proper sequence, are as follows:\n"
        "1) You MUST call `route_design_request` first to decide whether the request should use the generic or Windchill branch.\n"
        "2) You MUST consult the librarian about relevant design considerations and best practices.\n"
        "3) If the route is Windchill, retrieve or refresh the Windchill multimodal reference packet using `retrieve_windchill_references`.\n"
        "4) Delegate design plan request using `build_design_plan`. That tool will select the generic or Windchill designer.\n"
        "5) Evaluate the design plan using `critique_design`. That tool will select the matching critic.\n"
        "6) Create a single CAD python file for the design using `generate_validate_and_repair_cad_generation`. That tool will select the matching CAD generator.\n"
        "7) Ask user for design critiques using the `generate_with_user_input` function.\n"
        "8) Print the design plan and the python file for the user as the final output.\n"
        "\n\n"
        
        "For writing, clarification, etc., you may answer directly\n"
                
    ),
)



@supervisor_agent.tool
def ask_librarian(ctx: RunContext[SupervisorDeps], question: str) -> str:
    """
    Delegate a question to the librarian agent and return its answer.

    Tool arguments overview:

    1) ctx: RunContext[SupervisorDeps]
    - Injected by PydanticAI at runtime (not provided by the LLM or the user).
    - Passed automatically when the tool is executed.
    - Provides access to the run context, especially:
        - ctx.deps: the SupervisorDeps instance (shared resources + per-user state)
        and potentially other run metadata depending on the framework/version.
    - Conceptually similar to `self` in that it gives access to environment/state,
        but it is not a class method parameter—it's an injected context object.

    2) question: str
    - The tool input supplied by the model (this appears in the tool/function schema).
    - The supervisor LLM chooses to call the tool and provides {"question": "..."}.
    - PydanticAI then invokes the Python function like:
        ask_librarian(ctx=<RunContext ...>, question="What is X?")
    """
    print("", flush=True)
    print("***************************************************", flush=True)
    print("Asking the librarian agent for facts on this prompt", flush=True)
    print("***************************************************", flush=True)
    print("", flush=True)
    
    result = librarian_agent.run_sync(
        question,
        deps=ctx.deps.librarian_deps,
        message_history=ctx.deps.librarian_history,
        event_stream_handler=_agent_event_handler(ctx, "librarian"),
    )

    # Keep a separate conversation state for the librarian (optional but useful)
    ctx.deps.librarian_history[:] = result.all_messages()  # :contentReference[oaicite:1]{index=1}

    print("", flush=True)
    print("***************************************************", flush=True)
    print("Done w/ librarian agent for facts on this prompt", flush=True)
    print("***************************************************", flush=True)
    print("", flush=True)

    # PydanticAI uses `result.output` in the docs; fallback for older code:
    return getattr(result, "output", None) or getattr(result, "data", "")


@supervisor_agent.tool
def route_design_request(ctx: RunContext[SupervisorDeps], question: str) -> str:
    """Route the incoming design request to either the generic or Windchill branch."""
    if _should_use_windchill_route(ctx, question):
        _set_windchill_route(ctx, question, refresh_references=True)
        image_note = ""
        if ctx.deps.current_request_image_paths:
            image_note = f" Query images attached: {len(ctx.deps.current_request_image_paths)}."
        return (
            "Routed to WINDCHILL design flow. "
            "Use the Windchill designer, Windchill critic, and Windchill CAD generator. "
            "The Windchill multimodal reference packet has been refreshed."
            + image_note
        )

    _reset_to_generic_route(ctx, question)
    return (
        f"Routed to GENERIC design flow using the default CAD mode {ctx.deps.cad_mode}."
    )


@supervisor_agent.tool
def retrieve_windchill_references(
    ctx: RunContext[SupervisorDeps],
    question: str,
    top_k: int = WINDCHILL_TOP_K,
) -> str:
    """Retrieve the Windchill multimodal reference packet for the current request."""
    _set_windchill_route(ctx, question, refresh_references=False)
    ctx.deps.windchill_reference_packet = _retrieve_windchill_reference_packet(
        ctx,
        question,
        top_k=top_k,
    )
    return ctx.deps.windchill_reference_packet



"""
Build the pan designer agent:

"""
plan_designer_agent = build_design_plan_agent(
    model_name=PLAN_DESIGNER_CHAT_MODEL
)

windchill_plan_designer_agent = build_windchill_design_plan_agent(
    model_name=WINDCHILL_DESIGNER_CHAT_MODEL
)

@supervisor_agent.tool
def build_design_plan(ctx: RunContext[SupervisorDeps], question: str) -> str:
    """Create a design plan using the plan_designer agent and return result"""
    _ensure_design_route(ctx, question)
    print("", flush=True)
    print("********************************************", flush=True)
    print("Delegating design to the routed Plan Designer Agent", flush=True)
    print("********************************************", flush=True)
    print("", flush=True)

    prompt = _append_windchill_context(ctx, question)
    if ctx.deps.design_mode == "WINDCHILL":
        result = windchill_plan_designer_agent.run_sync(
            prompt,
            deps=ctx.deps.plan_designer_deps,
            message_history=ctx.deps.windchill_designer_history,
            event_stream_handler=_agent_event_handler(ctx, "windchill-plan-designer"),
        )
        ctx.deps.windchill_designer_history[:] = result.all_messages()
    else:
        result = plan_designer_agent.run_sync(
            prompt,
            deps=ctx.deps.plan_designer_deps, # None right now
            message_history=ctx.deps.plan_designer_history,
            event_stream_handler=_agent_event_handler(ctx, "plan-designer"),
        )
        ctx.deps.plan_designer_history[:] = result.all_messages()  # :contentReference[oaicite:1]{index=1}


    print("", flush=True)
    print("*******************************************", flush=True)
    print("Done with Plan Designer Agent invocation", flush=True)
    print("*******************************************", flush=True)
    print("", flush=True)

    # PydanticAI uses `result.output` in the docs; fallback for older code:
    return getattr(result, "output", None) or getattr(result, "data", "")


"""
Critique design plan:

"""
design_critic_agent = build_design_critic_agent(
    model_name=PLAN_CRITIC_CHAT_MODEL
)

windchill_design_critic_agent = build_windchill_design_critic_agent(
    model_name=WINDCHILL_CRITIC_CHAT_MODEL
)

@supervisor_agent.tool
def critique_design(ctx: RunContext[SupervisorDeps], question: str) -> str:
    """Review design plan using the plan_designer agent and return result"""
    _ensure_design_route(ctx, question)
    print("", flush=True)
    print("***********************************************", flush=True)
    print("Delegating plan review to the routed Plan Critic Agent", flush=True)
    print("***********************************************", flush=True)
    print("", flush=True)

    prompt = _append_windchill_context(ctx, question)
    if ctx.deps.design_mode == "WINDCHILL":
        result = windchill_design_critic_agent.run_sync(
            prompt,
            deps=ctx.deps.plan_critic_deps,
            message_history=ctx.deps.windchill_critic_history,
            event_stream_handler=_agent_event_handler(ctx, "windchill-plan-critic"),
        )
        ctx.deps.windchill_critic_history[:] = result.all_messages()
    else:
        result = design_critic_agent.run_sync(
            prompt,
            deps=ctx.deps.plan_critic_deps, # None right now
            message_history=ctx.deps.plan_critic_history,
            event_stream_handler=_agent_event_handler(ctx, "plan-critic"),
        )
        ctx.deps.plan_critic_history[:] = result.all_messages()  # :contentReference[oaicite:1]{index=1}


    print("", flush=True)
    print("*******************************************", flush=True)
    print("Done with Plan Critic Agent invocation", flush=True)
    print("*******************************************", flush=True)
    print("", flush=True)

    # PydanticAI uses `result.output` in the docs; fallback for older code:
    return getattr(result, "output", None) or getattr(result, "data", "")



"""
Build the solidworks macro agent:

Call the agent class factor Gary implemented.  
TODO make a big configuation file for the supervisor and all its delegates 

Config file could contain
- agent model
- system prompt
- chromaDB paths
- etc

"""

def write_code_to_disk(ctx: RunContext[SupervisorDeps], result: AgentRunResult, iter: bool=False):
    """
    this function is for writting out code written by the AI
    """
    if iter:
        ctx.deps.part_iteration += 1
    part_name = result.output.title.replace(" ","_").replace("/","")
    rationale = result.output.rationale
    code = result.output.cad_code
    part_file = Path(ctx.deps.project_folder / "parts" / f"{part_name}_{ctx.deps.part_iteration}.py")
    # code = code.replace('./part_replace_me.step', str(part_file)[:-4]+".step")
    step_path = part_file.with_suffix(".step")
    code = code.replace("./part_replace_me.step", step_path.as_posix())

    with open(part_file, "w", encoding="utf-8") as fp:
        title = "## " + result.output.title
        fp.write(title + '\n')

        fp.write("## Based on \n")

        rationale = "## " + rationale.replace('\n', '\n## ')
        fp.write(rationale + '\n')

        fp.write(code)

    ctx.deps.cur_part_file = part_file

    return


@supervisor_agent.tool
def create_cad_design_pyfile(ctx: RunContext[SupervisorDeps], question: str) -> str:
    """Create a design using the solidworks_design_plan agent and return result"""
    _ensure_design_route(ctx, question)
    print("", flush=True)
    print("*******************************************", flush=True)
    print("Routed CAD Generation Agent implementing design", flush=True)
    print("*******************************************", flush=True)
    print("", flush=True)

    prompt = _append_windchill_context(ctx, question)
    if ctx.deps.cad_mode == "WINDCHILL_CADQUERY":
        if ctx.deps.windchill_cad_generation_agent_deps is None:
            raise ValueError("windchill_cad_generation_agent_deps is required for WINDCHILL_CADQUERY mode.")

        result = windchill_cad_generation_agent.run_sync(
            prompt,
            deps=ctx.deps.windchill_cad_generation_agent_deps,
            message_history=ctx.deps.windchill_cad_generation_agent_history,
            event_stream_handler=_agent_event_handler(ctx, "windchill-cad-generation"),
        )
        ctx.deps.windchill_cad_generation_agent_history[:] = result.all_messages()
    else:
        result = cad_generation_agent.run_sync(
            prompt,
            deps=ctx.deps.cad_generation_agent_deps, # None right now
            message_history=ctx.deps.cad_generation_agent_history,
            event_stream_handler=_agent_event_handler(ctx, "cad-generation"),
        )
        ctx.deps.cad_generation_agent_history[:] = result.all_messages()  # :contentReference[oaicite:1]{index=1}

    ctx.deps.part_iteration = 0
    write_code_to_disk(ctx, result, False)

    print("", flush=True)
    print("*******************************************", flush=True)
    print("Routed CAD Generation Agent implementing design", flush=True)
    print("*******************************************", flush=True)
    print("", flush=True)

    # PydanticAI uses `result.output` in the docs; fallback for older code:
    return getattr(result, "output", None) or getattr(result, "data", "")



@supervisor_agent.tool
def run_cad_file(ctx: RunContext[SupervisorDeps], timeout_s: int = 120) -> str:
    """
    Execute the most recently generated CAD python file in an isolated subprocess.
    Returns success output or a formatted error report to feed back into the LLM.
    """
    part_file = ctx.deps.cur_part_file
    if not part_file:
        return "ERROR: No current part file is set. Generate a part first with create_cad_design_pyfile."

    if not Path(part_file).exists():
        return f"ERROR: File does not exist: {part_file}"

    # Run as a module file with same python interpreter
    cmd = [sys.executable, str(part_file)]

    try:
        proc = subprocess.run(
            cmd,
            cwd="./",  # keep relative paths stable
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired as e:
        # Return something the LLM can act on (hangs often mean missing "show()" or big render)
        return (
            "RUNTIME_ERROR: Execution timed out.\n"
            f"file: {part_file}\n"
            f"timeout_s: {timeout_s}\n"
            "stdout (partial):\n"
            f"{(e.stdout or '')[:4000]}\n"
            "stderr (partial):\n"
            f"{(e.stderr or '')[:4000]}"
        )
    except Exception as e:
        return f"RUNTIME_ERROR: Failed to execute subprocess: {type(e).__name__}: {e}"

    # Persist logs
    logs_dir = ctx.deps.project_folder / "logs"
    logs_dir.mkdir(exist_ok=True)
    (logs_dir / f"{Path(part_file).stem}.stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (logs_dir / f"{Path(part_file).stem}.stderr.txt").write_text(proc.stderr or "", encoding="utf-8")

    if proc.returncode == 0:
        step_path = Path(part_file).with_suffix(".step")
        if not step_path.exists():
            return (
                "RUNTIME_ERROR: CAD file executed without crashing, but no STEP file was created.\n"
                f"file: {part_file}\n"
                f"expected_step: {step_path}\n"
                f"stdout:\n{(proc.stdout or '')[:4000]}\n"
                "INSTRUCTIONS: Ensure the CAD code exports the final part to the expected STEP path."
            )
        return (
            "OK: CAD file executed successfully.\n"
            f"file: {part_file}\n"
            f"step_file: {step_path}\n"
            f"stdout:\n{(proc.stdout or '')[:4000]}\n"
        )

    # Non-zero exit: return actionable error details
    return (
        "RUNTIME_ERROR: CAD file crashed.\n"
        f"file: {part_file}\n"
        f"returncode: {proc.returncode}\n"
        "stderr:\n"
        f"{(proc.stderr or '')[:8000]}\n"
        "stdout:\n"
        f"{(proc.stdout or '')[:2000]}\n"
        "INSTRUCTIONS: Fix the code to resolve the runtime error. "
        "Do not change the design intent unless necessary. "
        "Return corrected Python CAD code."
    )


def generate_validate_and_repair(ctx: RunContext[SupervisorDeps], prompt0: str, cad_func, max_attempts: int = 3) -> str:
    """
    Deterministic loop: generate -> run -> if error, feed error back -> regenerate.
    """
    # print(max_attempts)
    last_report = ""
    for attempt in range(1, max_attempts + 1):
        prompt = prompt0
        if last_report:
            prompt += "\n\nThe previous generated code failed with this runtime error:\n" + last_report + gen.cad_code

        gen = cad_func(ctx, prompt)  # calls agent + writes file
        report = run_cad_file(ctx)

        print(report)

        if report.startswith("OK:"):
            return f"SUCCESS after {attempt} attempt(s).\n{report}"

        last_report = report

    return f"FAILED after {max_attempts} attempts.\nLast error:\n{last_report}"


code_fixing_agent = build_cadquery_fixing_agent(
    model_name=CAD_FIXING_CHAT_MODEL
)

windchill_code_fixing_agent = build_windchill_cadquery_fixing_agent(
    model_name=WINDCHILL_CAD_FIXING_CHAT_MODEL
)

@supervisor_agent.tool
def generate_validate_and_repair_cad_generation(ctx: RunContext[SupervisorDeps], prompt0: str, max_attempts: int = 3) -> str:
    return generate_validate_and_repair(ctx, prompt0, create_cad_design_pyfile, max_attempts)

@supervisor_agent.tool
def generate_with_user_input(ctx: RunContext[SupervisorDeps], spec: str):
    """
     this function allows a user to provide critique of the provided design.
     This is sent back to an agent who is tasked with fixing said design.
    """
    while True:
        issues = input("\nWhat issues do you see with the design? (type 'none' to quit)\n> ").strip()
        # save user input
        with open(ctx.deps.project_folder / "user_inputs"/ "inputs.txt", "a") as fp:
            fp.write("USER INPUT FROM GENERATE_WITH_USER_INPUT:\n\n")
            fp.write(issues)
            fp.write("\n\n")


        if issues.lower() == "none":
            print("Done!\n")
            break

        current_file = ctx.deps.cur_part_file
        with open(current_file, "r", encoding="utf-8") as fp:
            code = fp.read()

        prompt = (f"The original design request: {spec}\n"
                  f"These are the list of issues to resolve:\n{issues}\n"
                  f"Here is the original code:\n```\n{code}\n```\n"
                  "Correct these issues and provide a new code.")

        ctx.deps.part_iteration += 1
        generate_validate_and_repair(ctx, prompt, fix_cad_design_pyfile, 3)



def fix_cad_design_pyfile(ctx: RunContext[SupervisorDeps], prompt: str) -> str:
    """Create a design using the solidworks_design_plan agent and return result"""
    prompt = _append_windchill_context(ctx, prompt)
    if ctx.deps.cad_mode == "WINDCHILL_CADQUERY":
        if ctx.deps.windchill_cad_generation_agent_deps is None:
            raise ValueError("windchill_cad_generation_agent_deps is required for WINDCHILL_CADQUERY mode.")
        result = windchill_code_fixing_agent.run_sync(
            prompt,
            deps=ctx.deps.windchill_cad_generation_agent_deps,
            message_history=ctx.deps.windchill_cad_generation_agent_history,
            event_stream_handler=_agent_event_handler(ctx, "windchill-cad-fixer"),
        )
        ctx.deps.windchill_cad_generation_agent_history[:] = result.all_messages()
    else:
        result = code_fixing_agent.run_sync(
            prompt,
            deps=ctx.deps.cad_generation_agent_deps,
            message_history=ctx.deps.cad_generation_agent_history,
            event_stream_handler=_agent_event_handler(ctx, "cad-fixer"),
        )
        ctx.deps.cad_generation_agent_history[:] = result.all_messages()
    # breakpoint()
    write_code_to_disk(ctx, result, False)

    # PydanticAI uses `result.output` in the docs; fallback for older code:
    return getattr(result, "output", None) or getattr(result, "data", "")
