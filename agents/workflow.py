from typing import TypedDict, Optional
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# ==================================================
# 1. IMPORT SPECIALIST AGENTS
# ==================================================

from agents.orchestrator import classify_request

from agents.document_agent import (
    answer_document_question,
    ingest_document,
    get_document_id
)

from agents.vision_agent import (
    analyze_image,
    analyze_images
)

from agents.web_agent import research_topic

from agents.coding_agent import (
    generate_code,
    explain_code,
    debug_code,
    review_code
)

from agents.general_agent import general_response


# ==================================================
# 2. SHARED WORKFLOW STATE
# ==================================================

class AgentState(TypedDict, total=False):

    # Current user request
    user_request: str

    # Previous conversation context
    conversation_context: Optional[str]

    # Uploaded attachment information
    uploaded_file_type: Optional[str]

    # Multiple document support
    document_paths: list
    documents_to_ingest: list

    # Backward compatibility
    document_path: Optional[str]
    ingest_document: bool

    # Multiple image support
    image_paths: list

    # Backward compatibility
    image_path: Optional[str]

    # Coding information
    code: Optional[str]
    error_message: Optional[str]
    language: Optional[str]

    # Workflow information
    selected_agent: str
    response: str
    sources: list
    status: str
    quality_checks: list
    error: str

    # Document ingestion information
    ingestion_results: list


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

VALID_AGENTS = {
    "document",
    "vision",
    "web",
    "coding",
    "general"
}


def normalise_result(result):
    """
    Convert different specialist agent outputs
    into a consistent workflow response format.
    """

    if isinstance(result, dict):

        answer = (
            result.get("answer")
            or result.get("response")
            or result.get("output")
            or ""
        )

        sources = result.get("sources", [])

        if not isinstance(sources, list):
            sources = []

        status = result.get("status", "success")

        return {
            "response": str(answer),
            "sources": sources,
            "status": str(status)
        }

    return {
        "response": (
            str(result)
            if result is not None
            else ""
        ),
        "sources": [],
        "status": "success"
    }


def get_unique_paths(paths):
    """
    Remove duplicate file paths while preserving
    their original order.
    """

    if isinstance(paths, (str, Path)):
        paths = [paths]

    unique_paths = []

    for path in paths or []:

        if path:

            path = str(path)

            if path not in unique_paths:
                unique_paths.append(path)

    return unique_paths


def get_user_request(state):
    """
    Safely retrieve the current user request.
    """

    request = state.get("user_request", "")

    if not isinstance(request, str):
        return ""

    return request.strip()


def create_error_result(message, status="error"):
    """
    Create a standardised error response.
    """

    return {
        "response": str(message),
        "sources": [],
        "status": status
    }


# ==================================================
# 4. ORCHESTRATOR NODE
# ==================================================

def orchestrator_node(state: AgentState):
    """
    Analyse the user's request and select
    the most appropriate specialist agent.
    """

    user_request = get_user_request(state)

    if not user_request:

        return {
            "selected_agent": "general",
            "response": "Please enter a question or request.",
            "status": "input_required"
        }

    conversation_context = state.get(
        "conversation_context",
        ""
    )

    uploaded_file_type = state.get(
        "uploaded_file_type",
        "No uploaded files."
    )

    try:

        selected_agent = classify_request(
            user_request=user_request,
            conversation_context=conversation_context,
            uploaded_file_type=uploaded_file_type
        )

        if selected_agent not in VALID_AGENTS:
            selected_agent = "general"

    except Exception as error:

        print(
            f"Orchestrator classification failed: {error}"
        )

        selected_agent = "general"

    print(
        f"Orchestrator selected: {selected_agent}"
    )

    return {
        "selected_agent": selected_agent
    }


# ==================================================
# 5. DOCUMENT AGENT NODE
# ==================================================

def document_node(state: AgentState):
    """
    Process multiple PDF and DOCX documents.

    New documents are ingested together before
    the question is answered using document retrieval.
    """

    user_request = get_user_request(state)

    document_paths = get_unique_paths(
        state.get("document_paths", [])
    )

    # Support previous single-document workflow.

    legacy_document_path = state.get("document_path")

    if legacy_document_path:

        document_paths = get_unique_paths(
            document_paths + [legacy_document_path]
        )

    documents_to_ingest = get_unique_paths(
        state.get("documents_to_ingest", [])
    )

    # Support previous ingestion flag.

    if (
        legacy_document_path
        and state.get("ingest_document", False)
    ):

        documents_to_ingest = get_unique_paths(
            documents_to_ingest + [legacy_document_path]
        )

    # Include new documents in available document list.

    document_paths = get_unique_paths(
        document_paths + documents_to_ingest
    )

    # --------------------------------------------------
    # CHECK DOCUMENT AVAILABILITY
    # --------------------------------------------------

    if not document_paths:

        return create_error_result(
            "Please upload a PDF or DOCX document "
            "so that the Document Agent can answer "
            "your question.",
            "input_required"
        )

    # --------------------------------------------------
    # VALIDATE DOCUMENT PATHS
    # --------------------------------------------------

    missing_documents = [
        path
        for path in document_paths
        if not Path(path).is_file()
    ]

    if missing_documents:

        missing_names = [
            Path(path).name
            for path in missing_documents
        ]

        return create_error_result(
            "Some document files are unavailable. "
            "Please upload them again: "
            + ", ".join(missing_names),
            "input_required"
        )

    # --------------------------------------------------
    # INGEST NEW DOCUMENTS
    # --------------------------------------------------

    ingestion_results = []
    failed_ingestions = []

    if documents_to_ingest:

        try:

            print(
                f"Ingesting {len(documents_to_ingest)} document(s)..."
            )

            ingestion_result = ingest_document(
                documents_to_ingest
            )

            ingestion_results.append(
                ingestion_result
            )

            if isinstance(ingestion_result, dict):

                failed_ingestions = ingestion_result.get(
                    "failed_documents",
                    []
                )

                successful_count = ingestion_result.get(
                    "total_successful",
                    0
                )

            else:

                successful_count = 0

            if successful_count == 0:

                return {
                    "response": (
                        "I could not successfully ingest "
                        "the uploaded documents. Please check "
                        "that they contain readable content "
                        "and try again."
                    ),
                    "sources": [],
                    "ingestion_results": ingestion_results,
                    "status": "error"
                }

        except Exception as error:

            print(
                f"Document ingestion failed: {error}"
            )

            return {
                "response": (
                    "Document ingestion failed: "
                    + str(error)
                ),
                "sources": [],
                "ingestion_results": ingestion_results,
                "status": "error"
            }

    # --------------------------------------------------
    # PREPARE DOCUMENT IDENTIFIERS
    # --------------------------------------------------

    try:

        document_ids = [
            get_document_id(path)
            for path in document_paths
        ]

        document_ids = list(
            dict.fromkeys(document_ids)
        )

    except Exception as error:

        return {
            "response": (
                "Could not identify the uploaded documents: "
                + str(error)
            ),
            "sources": [],
            "ingestion_results": ingestion_results,
            "status": "error"
        }

    # --------------------------------------------------
    # RETRIEVE DOCUMENT INFORMATION
    # --------------------------------------------------

    try:

        print(
            f"Retrieving information from "
            f"{len(document_ids)} document(s)."
        )

        result = answer_document_question(
            question=user_request,
            top_k=12,
            document_ids=document_ids
        )

        output = normalise_result(result)

        output["ingestion_results"] = ingestion_results

        # Report partial ingestion failures.

        if failed_ingestions:

            failed_names = [
                item.get("filename", "Unknown document")
                if isinstance(item, dict)
                else str(item)
                for item in failed_ingestions
            ]

            output["status"] = "partial"

            output["response"] += (
                "\n\nNote: Some documents could not "
                "be ingested successfully: "
                + ", ".join(failed_names)
            )

        print("Document Agent completed.")

        return output

    except Exception as error:

        print(
            f"Document retrieval failed: {error}"
        )

        return {
            "response": (
                "An error occurred while retrieving "
                "information from the documents: "
                + str(error)
            ),
            "sources": [],
            "ingestion_results": ingestion_results,
            "status": "error"
        }


# ==================================================
# 6. VISION AGENT NODE
# ==================================================

def vision_node(state: AgentState):
    """
    Analyse one or multiple uploaded images.
    """

    user_request = get_user_request(state)

    image_paths = get_unique_paths(
        state.get("image_paths", [])
    )

    # Support previous single-image workflow.

    legacy_image_path = state.get("image_path")

    if legacy_image_path:

        image_paths = get_unique_paths(
            image_paths + [legacy_image_path]
        )

    # --------------------------------------------------
    # CHECK IMAGE AVAILABILITY
    # --------------------------------------------------

    if not image_paths:

        return create_error_result(
            "Please upload an image so that the "
            "Vision Agent can analyse it.",
            "input_required"
        )

    missing_images = [
        path
        for path in image_paths
        if not Path(path).is_file()
    ]

    if missing_images:

        missing_names = [
            Path(path).name
            for path in missing_images
        ]

        return create_error_result(
            "Some image files are unavailable. "
            "Please upload them again: "
            + ", ".join(missing_names),
            "input_required"
        )

    # --------------------------------------------------
    # ANALYSE IMAGES
    # --------------------------------------------------

    try:

        print(
            f"Analysing {len(image_paths)} image(s)..."
        )

        if len(image_paths) > 1:

            result = analyze_images(
                image_paths=image_paths,
                question=user_request
            )

        else:

            result = analyze_image(
                image_path=image_paths[0],
                question=user_request
            )

        output = normalise_result(result)

        image_names = [
            Path(path).name
            for path in image_paths
        ]

        output["response"] = (
            "Images analysed: "
            + ", ".join(image_names)
            + "\n\n"
            + output["response"]
        )

        print("Vision Agent completed.")

        return output

    except Exception as error:

        print(
            f"Vision analysis failed: {error}"
        )

        return create_error_result(
            "Image analysis failed: " + str(error)
        )


# ==================================================
# 7. WEB RESEARCH AGENT NODE
# ==================================================

def web_node(state: AgentState):
    """
    Search the internet and generate
    an evidence-based research response.
    """

    try:

        print("Web Research Agent started.")

        result = research_topic(
            query=get_user_request(state),
            max_results=5
        )

        output = normalise_result(result)

        print("Web Research Agent completed.")

        return output

    except Exception as error:

        print(
            f"Web research failed: {error}"
        )

        return create_error_result(
            "Web research failed: " + str(error)
        )


# ==================================================
# 8. CODING AGENT NODE
# ==================================================

def coding_node(state: AgentState):
    """
    Handle programming, code generation,
    explanation, debugging and code review.
    """

    user_request = get_user_request(state)

    code = state.get("code")

    error_message = state.get(
        "error_message",
        ""
    )

    language = state.get(
        "language",
        "Python"
    )

    request_lower = user_request.lower()

    if not user_request:

        return create_error_result(
            "Please provide a programming request.",
            "input_required"
        )

    try:

        # --------------------------------------------------
        # DEBUG CODE
        # --------------------------------------------------

        if code and error_message:

            result = debug_code(
                code,
                error_message
            )

        # --------------------------------------------------
        # DEBUG OR FIX CODE
        # --------------------------------------------------

        elif code and any(
            word in request_lower
            for word in [
                "debug",
                "fix",
                "error",
                "bug",
                "correct"
            ]
        ):

            result = debug_code(
                code,
                error_message
            )

        # --------------------------------------------------
        # REVIEW CODE
        # --------------------------------------------------

        elif code and any(
            word in request_lower
            for word in [
                "review",
                "evaluate",
                "quality",
                "improve",
                "optimise",
                "optimize"
            ]
        ):

            result = review_code(code)

        # --------------------------------------------------
        # EXPLAIN CODE
        # --------------------------------------------------

        elif code and any(
            word in request_lower
            for word in [
                "explain",
                "understand",
                "what does",
                "how does"
            ]
        ):

            result = explain_code(code)

        # --------------------------------------------------
        # GENERATE CODE
        # --------------------------------------------------

        else:

            requirement = user_request

            if code:

                requirement += (
                    "\n\nExisting code:\n"
                    + code
                )

            result = generate_code(
                requirement=requirement,
                language=language
            )

        output = normalise_result(result)

        print("Coding Agent completed.")

        return output

    except Exception as error:

        print(
            f"Coding Agent failed: {error}"
        )

        return create_error_result(
            "Coding Agent encountered an error: "
            + str(error)
        )


# ==================================================
# 9. GENERAL AGENT NODE
# ==================================================

def general_node(state: AgentState):
    """
    Handle general questions that do not
    require a specialist agent.
    """

    try:

        result = general_response(
            user_query=get_user_request(state)
        )

        output = normalise_result(result)

        print("General Agent completed.")

        return output

    except Exception as error:

        print(
            f"General Agent failed: {error}"
        )

        return create_error_result(
            "The General Agent encountered an error: "
            + str(error)
        )


# ==================================================
# 10. VERIFICATION NODE
# ==================================================

def verification_node(state: AgentState):
    """
    Perform basic structural checks on the
    specialist agent response.

    These checks do not independently verify
    factual accuracy.
    """

    response = state.get(
        "response",
        ""
    )

    response = (
        response.strip()
        if isinstance(response, str)
        else ""
    )

    checks = []

    final_status = state.get(
        "status",
        "success"
    )

    # --------------------------------------------------
    # CHECK RESPONSE
    # --------------------------------------------------

    if response:

        checks.append(
            "Non-empty response"
        )

    else:

        response = (
            "The selected agent did not generate a response."
        )

        final_status = "error"

    # --------------------------------------------------
    # CHECK AGENT ROUTING
    # --------------------------------------------------

    selected_agent = state.get(
        "selected_agent"
    )

    if selected_agent in VALID_AGENTS:

        checks.append(
            "Valid agent route recorded"
        )

    else:

        checks.append(
            "Agent route missing or invalid"
        )

        if final_status == "success":
            final_status = "partial"

    # --------------------------------------------------
    # CHECK SOURCES
    # --------------------------------------------------

    sources = state.get("sources", [])

    if isinstance(sources, list) and sources:

        checks.append(
            "Sources returned by specialist agent"
        )

    # --------------------------------------------------
    # CHECK DOCUMENT INGESTION
    # --------------------------------------------------

    if state.get("ingestion_results"):

        checks.append(
            "Document ingestion results recorded"
        )

    # --------------------------------------------------
    # CHECK RESPONSE STATUS
    # --------------------------------------------------

    if final_status not in {
        "success",
        "error",
        "partial",
        "input_required"
    }:

        final_status = "partial"

    print("Verification Node completed.")

    return {
        "response": response,
        "quality_checks": checks,
        "status": final_status
    }


# ==================================================
# 11. CONDITIONAL ROUTING
# ==================================================

def route_to_agent(state: AgentState):
    """
    Direct the workflow to the agent selected
    by the Orchestrator.
    """

    selected_agent = state.get(
        "selected_agent",
        "general"
    )

    if selected_agent not in VALID_AGENTS:
        return "general"

    return selected_agent


# ==================================================
# 12. BUILD LANGGRAPH WORKFLOW
# ==================================================

builder = StateGraph(AgentState)


# Register Orchestrator.

builder.add_node(
    "orchestrator",
    orchestrator_node
)


# Register specialist agents.

builder.add_node(
    "document",
    document_node
)

builder.add_node(
    "vision",
    vision_node
)

builder.add_node(
    "web",
    web_node
)

builder.add_node(
    "coding",
    coding_node
)

builder.add_node(
    "general",
    general_node
)


# Register Verification Node.

builder.add_node(
    "verification",
    verification_node
)


# ==================================================
# 13. DEFINE WORKFLOW EDGES
# ==================================================

# Start with the Orchestrator.

builder.add_edge(
    START,
    "orchestrator"
)


# Route to the selected specialist agent.

builder.add_conditional_edges(
    "orchestrator",
    route_to_agent,
    {
        "document": "document",
        "vision": "vision",
        "web": "web",
        "coding": "coding",
        "general": "general"
    }
)


# All specialist agents connect to verification.

for agent in [
    "document",
    "vision",
    "web",
    "coding",
    "general"
]:

    builder.add_edge(
        agent,
        "verification"
    )


# End after verification.

builder.add_edge(
    "verification",
    END
)


# ==================================================
# 14. COMPILE WORKFLOW WITH MEMORY
# ==================================================

memory = MemorySaver()

multi_agent_workflow = builder.compile(
    checkpointer=memory
)


# ==================================================
# 15. WORKFLOW INITIALISATION MESSAGE
# ==================================================

print("=" * 55)

print("MULTI-AGENT WORKFLOW COMPILED SUCCESSFULLY")

print("=" * 55)

print("Registered agents:")

print("- Orchestrator Agent")
print("- Document Agent")
print("- Vision Agent")
print("- Web Research Agent")
print("- Coding Agent")
print("- General Agent")
print("- Verification Node")

print("=" * 55)
