

import streamlit as st
import sys
import uuid
from pathlib import Path


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path("/kaggle/working/Multimodal_Agentic_AI")

if not PROJECT_DIR.exists():
    raise FileNotFoundError(
        f"Project directory not found: {PROJECT_DIR}"
    )

sys.path.insert(0, str(PROJECT_DIR))

from agents.workflow import multi_agent_workflow


UPLOAD_DIR = PROJECT_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Multimodal AI Assistant",
    page_icon="🤖",
    layout="wide"
)


# ==================================================
# 3. SESSION STATE INITIALISATION
# ==================================================

def initialise_session_state():

    defaults = {
        "messages": [],
        "session_id": str(uuid.uuid4()),
        "active_attachments": [],
        "ingested_files": set(),
        "language": "Python"
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


initialise_session_state()


# ==================================================
# 4. FILE UPLOAD MANAGEMENT
# ==================================================

def save_uploaded_file(uploaded_file):

    original_name = Path(uploaded_file.name).name
    extension = Path(original_name).suffix.lower()

    document_extensions = [".pdf", ".docx"]

    image_extensions = [
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp"
    ]

    if extension in document_extensions:
        file_type = "document"

    elif extension in image_extensions:
        file_type = "image"

    else:
        return None

    unique_name = (
        uuid.uuid4().hex + "_" + original_name
    )

    file_path = UPLOAD_DIR / unique_name

    file_path.write_bytes(uploaded_file.getvalue())

    return {
        "name": original_name,
        "path": str(file_path),
        "type": file_type,
        "id": unique_name
    }


def get_attachment_paths(attachment_type):

    return [
        item["path"]
        for item in st.session_state.active_attachments
        if item["type"] == attachment_type
    ]


# ==================================================
# 5. CONVERSATION MANAGEMENT
# ==================================================

def get_conversation_context():

    recent_messages = st.session_state.messages[-10:]

    context_parts = []

    for message in recent_messages:

        role = message["role"].upper()
        content = message["content"]

        context_parts.append(
            f"{role}: {content}"
        )

    return "\n".join(context_parts)


def clear_conversation():

    st.session_state.messages = []

    st.session_state.session_id = str(uuid.uuid4())


# ==================================================
# 6. SOURCE DISPLAY
# ==================================================

def display_sources(sources):

    if not sources or not isinstance(sources, list):
        return

    unique_sources = []
    seen_sources = set()

    for source in sources:

        if isinstance(source, dict):

            identifier = (
                source.get("url")
                or source.get("source")
                or source.get("title")
                or str(source)
            )

        else:
            identifier = str(source)

        if identifier not in seen_sources:

            seen_sources.add(identifier)
            unique_sources.append(source)

    if not unique_sources:
        return

    with st.expander("Retrieved Sources"):

        for source in unique_sources:

            if isinstance(source, dict):

                title = source.get(
                    "title",
                    source.get("source", "Source")
                )

                url = source.get("url")

                if url:
                    st.markdown(f"- [{title}]({url})")

                else:
                    st.write(f"- {title}")

            else:
                st.write(f"- {source}")


# ==================================================
# 7. WORKFLOW EXECUTION
# ==================================================

def run_workflow(
    user_request,
    conversation_context="",
    uploaded_file_type=None,
    extra_state=None
):

    initial_state = {

        "user_request": user_request,

        "conversation_context": conversation_context,

        "uploaded_file_type": uploaded_file_type,

        "language": st.session_state.language,

        "document_paths": [],

        "documents_to_ingest": [],

        "image_paths": [],

        "code": "",

        "error_message": ""

    }

    if extra_state:
        initial_state.update(extra_state)

    result = multi_agent_workflow.invoke(

        initial_state,

        config={
            "configurable": {
                "thread_id": st.session_state.session_id
            }
        }

    )

    return result


# ==================================================
# 8. DOCUMENT INGESTION TRACKING
# ==================================================

def update_ingested_files(result, documents_to_ingest):

    ingestion_results = result.get(
        "ingestion_results",
        []
    )

    if not isinstance(ingestion_results, list):
        return

    for ingestion in ingestion_results:

        if not isinstance(ingestion, dict):
            continue

        if ingestion.get("status") != "success":
            continue

        filename = ingestion.get("filename")

        if not filename:
            continue

        for document_path in documents_to_ingest:

            if Path(document_path).name == Path(filename).name:

                st.session_state.ingested_files.add(
                    document_path
                )


# ==================================================
# 9. AGENT DISPLAY
# ==================================================

def get_agent_display_name(agent_name):

    names = {
        "document": "Document",
        "vision": "Vision",
        "web": "Web Research",
        "coding": "Coding",
        "general": "General"
    }

    return names.get(
        str(agent_name).lower(),
        str(agent_name).title()
    )


# ==================================================
# 10. MAIN APPLICATION HEADER
# ==================================================

st.title("🤖 Multimodal Agentic AI Assistant")

st.caption(
    "An intelligent assistant powered by specialised AI agents "
    "for document understanding, image analysis, web research, "
    "coding assistance and general conversations."
)


# ==================================================
# 11. SIDEBAR CONTROLS
# ==================================================

st.sidebar.title("Assistant Controls")


# Clear conversation

if st.sidebar.button(
    "Clear Conversation",
    use_container_width=True
):

    clear_conversation()
    st.rerun()


# Clear attachments

if st.sidebar.button(
    "Clear Attachments",
    use_container_width=True
):

    st.session_state.active_attachments = []
    st.session_state.ingested_files = set()

    st.rerun()


# ==================================================
# 12. ACTIVE ATTACHMENTS
# ==================================================

st.sidebar.markdown("---")

st.sidebar.subheader("Active Attachments")

attachments = st.session_state.active_attachments

if attachments:

    for attachment in attachments:

        icon = (
            "📄"
            if attachment["type"] == "document"
            else "🖼️"
        )

        col1, col2 = st.sidebar.columns([5, 1])

        with col1:

            st.write(
                f"{icon} {attachment['name']}"
            )

        with col2:

            if st.button(
                "✕",
                key=f"remove_{attachment['id']}"
            ):

                st.session_state.active_attachments = [
                    item
                    for item in st.session_state.active_attachments
                    if item["id"] != attachment["id"]
                ]

                st.session_state.ingested_files.discard(
                    attachment["path"]
                )

                st.rerun()

    st.sidebar.success(
        f"{len(attachments)} file(s) attached"
    )

else:

    st.sidebar.info(
        "No active attachments. Upload files using the chat box."
    )


# ==================================================
# 13. CODING ASSISTANCE SETTINGS
# ==================================================

st.sidebar.markdown("---")

st.sidebar.subheader("Coding Assistance")

st.sidebar.selectbox(
    "Programming language",
    [
        "Python",
        "Java",
        "C++",
        "JavaScript",
        "SQL"
    ],
    key="language"
)

code_input = st.sidebar.text_area(
    "Optional: Paste code to explain, review or debug",
    height=150,
    placeholder="Paste your code here..."
)


# ==================================================
# 14. AVAILABLE AGENTS
# ==================================================

st.sidebar.markdown("---")

st.sidebar.subheader("Available Agents")

st.sidebar.write("📄 Document Agent")
st.sidebar.write("🖼️ Vision Agent")
st.sidebar.write("🌐 Web Research Agent")
st.sidebar.write("💻 Coding Agent")
st.sidebar.write("💬 General Agent")


# ==================================================
# 15. DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "user":

            attachment_names = message.get(
                "attachments",
                []
            )

            if attachment_names:

                st.caption(
                    "Attached files: "
                    + ", ".join(attachment_names)
                )

        display_sources(
            message.get("sources", [])
        )


# ==================================================
# 16. CHAT INPUT AND FILE UPLOAD
# ==================================================

chat_input = st.chat_input(
    "Ask me anything or attach multiple files...",

    accept_file="multiple",

    file_type=[
        "pdf",
        "docx",
        "png",
        "jpg",
        "jpeg",
        "webp",
        "bmp"
    ]
)


# ==================================================
# 17. PROCESS USER MESSAGE
# ==================================================

if chat_input:

    user_query = (
        chat_input.text or ""
    ).strip()

    newly_uploaded_files = (
        chat_input.files or []
    )


    # ----------------------------------------------
    # 17.1 SAVE NEW ATTACHMENTS
    # ----------------------------------------------

    for uploaded_file in newly_uploaded_files:

        saved_file = save_uploaded_file(
            uploaded_file
        )

        if saved_file is None:

            st.error(
                f"Unsupported file format: {uploaded_file.name}"
            )

            continue

        st.session_state.active_attachments.append(
            saved_file
        )


    # ----------------------------------------------
    # 17.2 HANDLE ATTACHMENT-ONLY MESSAGES
    # ----------------------------------------------

    if not user_query:

        if newly_uploaded_files:

            active_types = {
                item["type"]
                for item in st.session_state.active_attachments
            }

            if active_types == {"document"}:

                user_query = (
                    "Please analyse the attached documents "
                    "and explain their main contents."
                )

            elif active_types == {"image"}:

                user_query = (
                    "Please analyse the attached images "
                    "and explain what they show."
                )

            else:

                user_query = (
                    "Please analyse the attached files "
                    "and explain their contents."
                )

        else:

            st.stop()


    # ----------------------------------------------
    # 17.3 COLLECT ACTIVE ATTACHMENTS
    # ----------------------------------------------

    active_attachments = (
        st.session_state.active_attachments
    )

    document_paths = get_attachment_paths(
        "document"
    )

    image_paths = get_attachment_paths(
        "image"
    )


    # ----------------------------------------------
    # 17.4 IDENTIFY FILE TYPES
    # ----------------------------------------------

    file_types = []

    if document_paths:
        file_types.append("Documents")

    if image_paths:
        file_types.append("Images")

    uploaded_file_type = (
        " and ".join(file_types)
        if file_types
        else "No uploaded files"
    )


    # ----------------------------------------------
    # 17.5 PREPARE CONVERSATION CONTEXT
    # ----------------------------------------------

    conversation_context = get_conversation_context()


    # ----------------------------------------------
    # 17.6 PREPARE ATTACHMENT INFORMATION
    # ----------------------------------------------

    attachment_names = [
        item["name"]
        for item in active_attachments
    ]

    documents_to_ingest = [

        path
        for path in document_paths

        if path not in st.session_state.ingested_files

    ]


    # ----------------------------------------------
    # 17.7 SAVE USER MESSAGE
    # ----------------------------------------------

    st.session_state.messages.append({

        "role": "user",

        "content": user_query,

        "attachments": attachment_names

    })

    with st.chat_message("user"):

        st.markdown(user_query)

        if attachment_names:

            st.caption(
                "Attached files: "
                + ", ".join(attachment_names)
            )


    # ==================================================
    # 18. EXECUTE MULTI-AGENT WORKFLOW
    # ==================================================

    with st.chat_message("assistant"):

        with st.spinner(
            "The orchestrator is analysing your request..."
        ):

            try:

                # Prepare workflow state

                extra_state = {

                    "document_paths": document_paths,

                    "documents_to_ingest": documents_to_ingest,

                    "image_paths": image_paths,

                    "code": code_input,

                    "error_message": ""

                }


                # Execute workflow once

                result = run_workflow(

                    user_request=user_query,

                    conversation_context=conversation_context,

                    uploaded_file_type=uploaded_file_type,

                    extra_state=extra_state

                )


                # --------------------------------------
                # EXTRACT WORKFLOW RESPONSE
                # --------------------------------------

                final_answer = result.get(
                    "response",
                    "The workflow did not return a response."
                )

                if not isinstance(final_answer, str):
                    final_answer = str(final_answer)

                selected_agent = result.get(
                    "selected_agent",
                    "unknown"
                )

                sources = result.get(
                    "sources",
                    []
                )

                if not isinstance(sources, list):
                    sources = []


                # --------------------------------------
                # UPDATE INGESTION TRACKING
                # --------------------------------------

                update_ingested_files(
                    result,
                    documents_to_ingest
                )


                # --------------------------------------
                # DISPLAY RESPONSE
                # --------------------------------------

                st.markdown(final_answer)


                # Display selected agent

                handled_by = get_agent_display_name(
                    selected_agent
                )

                st.caption(
                    f"Handled by: {handled_by} Agent"
                )


                # Display workflow status

                workflow_status = result.get(
                    "status",
                    "completed"
                )

                if workflow_status == "success":

                    st.success(
                        "Request completed successfully."
                    )

                elif workflow_status == "error":

                    st.warning(
                        "The workflow encountered an issue."
                    )


                # Display sources

                display_sources(sources)


                # Save assistant response

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": final_answer,

                    "sources": sources

                })


            except Exception as error:

                error_message = (
                    "An error occurred while running the "
                    f"multi-agent workflow: {str(error)}"
                )

                st.error(error_message)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": error_message,

                    "sources": []

                })
