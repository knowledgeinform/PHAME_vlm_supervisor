# Windchill Design Flow

This document describes the current Windchill-specific design path in PHAME. It covers both the original `chat.py` plus `supervisor_agent` route and the lighter `chat_vlm.py` proof-of-concept path that reuses the same Windchill retrieval stack.

The diagram below assumes:

- `FORCE_WINDCHILL_MODE: true`
- Windchill retrieval is enabled
- The Windchill CadQuery branch is active for CAD generation

## End-to-End Flow

```mermaid
flowchart TD
    User[User submits a design request in chat.py or chat_vlm.py] --> ChatParser[Entrypoint parses optional image tags like image:path/to/file.png]
    ChatParser --> SupervisorRun[chat.py calls supervisor_agent.run_sync]
    ChatParser --> ChatVlmRun[chat_vlm.py runs a direct Windchill VLM pipeline]

    SupervisorRun --> RouteDecision[Supervisor Agent routes the request]
    RouteDecision -->|FORCE_WINDCHILL_MODE=true| WindchillMode[Supervisor Agent sets design_mode=WINDCHILL and cad_mode=WINDCHILL_CADQUERY]
    ChatVlmRun --> WindchillModeVlm[chat_vlm.py directly uses the Windchill CADQuery path]

    WindchillMode --> WindchillRetrieval[Supervisor Agent retrieves Windchill references]
    WindchillModeVlm --> WindchillRetrievalVlm[chat_vlm.py retrieves Windchill references]

    subgraph WindchillRetrievalSystem[Windchill Multimodal Retrieval System]
        WindchillRetrieval --> WindchillQueryInputs[Use user text query and optional user image paths]
        WindchillRetrievalVlm --> WindchillQueryInputs

        WindchillQueryInputs --> WindchillPartCards[Load Windchill part cards]
        WindchillPartCards --> WindchillTabularData[Read CSV tabular fields: Model, Program, Description]
        WindchillPartCards --> WindchillReferenceImages[Load standalone Windchill PNG/JPG reference images]
        WindchillPartCards --> WindchillStepAssets[Load Windchill STEP assets]

        WindchillStepAssets --> StepRenderPipeline[Render STEP to canonical SVG views]
        StepRenderPipeline --> SvgToPngPipeline[Convert SVG views to PNG with Playwright]

        WindchillTabularData --> MultimodalEmbedding[Build and compare multimodal embeddings]
        WindchillReferenceImages --> MultimodalEmbedding
        SvgToPngPipeline --> MultimodalEmbedding

        MultimodalEmbedding --> ScoreFusion[Fuse scores across CSV text, standalone PNGs, and STEP-derived PNG renders]
        ScoreFusion --> WindchillReferencePacket[Return top-k Windchill reference packet]
    end

    WindchillReferencePacket --> LibrarianAgent[Supervisor Agent calls Librarian Agent for engineering guidance]
    LibrarianAgent --> WindchillDesignerAgent[Supervisor Agent calls Windchill Designer Agent]
    WindchillDesignerAgent --> WindchillDesignCriticAgent[Supervisor Agent calls Windchill Design Critic Agent]
    WindchillDesignCriticAgent --> WindchillCadQueryAgent[Supervisor Agent calls Windchill CadQuery Agent]

    WindchillCadQueryAgent --> CadQueryExamples[Windchill CadQuery Agent retrieves cadquery_example_parts references]
    CadQueryExamples --> CadPythonFile[Windchill CadQuery Agent returns Python CAD code]

    CadPythonFile --> CodeWrittenToDisk[Supervisor Agent writes the CAD Python file to disk]
    CodeWrittenToDisk --> RuntimeValidation[Supervisor Agent runs the generated CAD file]
    RuntimeValidation --> RuntimeDecision{Did the CAD file run and export a STEP file?}

    RuntimeDecision -->|No| WindchillCadFixingAgent[Supervisor Agent calls Windchill Cad Fixing Agent]
    WindchillCadFixingAgent --> CadPythonFile

    RuntimeDecision -->|Yes| UserCritiqueLoop[Supervisor Agent asks the user for critique]
    UserCritiqueLoop --> FinalOutput[Supervisor Agent returns the design plan, Python CAD file, and STEP path]

    WindchillReferencePacket --> ChatVlmLibrarian[chat_vlm.py calls the Librarian Agent]
    ChatVlmLibrarian --> ChatVlmPlan[chat_vlm.py runs Windchill design plan and plan critique]
    ChatVlmPlan --> ChatVlmCad[chat_vlm.py generates Windchill CADQuery code]
    ChatVlmCad --> ChatVlmRender[chat_vlm.py renders top, front, side, and snapshot PNG views]
    ChatVlmRender --> ChatVlmCritic[chat_vlm.py runs a VLM visual critic loop]
    ChatVlmCritic --> ChatVlmFeedback[chat_vlm.py asks the user for text and image feedback comparison]
```

## Components

- `chat.py`
  - Accepts user input
  - Parses optional image references
  - Passes the request and parsed image paths into the shared supervisor path

- `chat_vlm.py`
  - Accepts user text, image inputs, or both
  - Passes user text and user image paths into the same Windchill retrieval layer
  - Adds VLM intake, rendered-view visual critique, and final user feedback comparison around the existing Windchill agents

- `supervisor_agent`
  - Owns the routing logic
  - Forces Windchill mode when configured
  - Orchestrates retrieval, planning, critique, generation, validation, and revision

- `Windchill Multimodal Retrieval System`
  - Loads Windchill part cards built from:
    - CSV tabular data
    - standalone reference PNG/JPG images
    - STEP files
  - Optionally renders STEP files into SVG and PNG preview views
  - Uses a frozen CLIP-compatible encoder to project text and images into a shared embedding space
  - Fuses user text and user image queries across all three reference branches before ranking results

- `Librarian Agent`
  - Supplies engineering best practices and factual guidance

- `Windchill Designer Agent`
  - Produces a design plan aligned to the retrieved Windchill references

- `Windchill Design Critic Agent`
  - Reviews and revises the Windchill-aligned design plan

- `Windchill CadQuery Agent`
  - Produces the CADQuery Python implementation
  - Uses both Windchill references and CadQuery example part references

- `Windchill Cad Fixing Agent`
  - Repairs runtime or export issues while preserving the intended design

## Notes

- The Windchill retrieval subsystem is now shared by both the original supervisor path and `chat_vlm.py`.
- The retrieval layer explicitly compares user text and optional user images against three reference branches:
  - CSV-derived text views
  - standalone PNG/JPG reference images
  - STEP-derived PNG renders
- STEP files are used in two different ways:
  - as grounding assets passed forward to the CAD generation stage
  - as geometry sources for SVG to PNG render generation during multimodal retrieval
- `chat_vlm.py` adds a lighter direct orchestration path with multimodal intake and visual review, but it still depends on the same Windchill references and CADQuery agents.
- The retrieval layer is designed so that future frontend image uploads can participate in the same embedding space as Windchill text and images.
