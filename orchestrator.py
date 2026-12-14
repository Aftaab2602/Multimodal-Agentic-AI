
from agents.llm_client import ask_qwen


# ==================================================
# 1. ORCHESTRATOR SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = """
You are the Orchestrator Agent of a multimodal AI assistant.

Your responsibility is to understand the user's current
request and select the most appropriate specialist agent.

AVAILABLE AGENTS:

1. document
   - Read PDF and DOCX documents.
   - Summarise uploaded documents.
   - Answer questions using uploaded documents.
   - Extract information from academic papers and reports.

2. vision
   - Analyse uploaded images.
   - Understand screenshots, photographs and diagrams.
   - Describe visual information.

3. web
   - Search the internet.
   - Research current topics.
   - Retrieve and summarise webpage information.

4. coding
   - Generate programming code.
   - Explain existing code.
   - Debug programming errors.
   - Review and improve code.

5. general
   - Answer general questions.
   - Explain concepts and provide general assistance.

ROUTING RULES:

1. Always prioritise the user's current request.

2. The presence of an uploaded document does not
   automatically mean that the Document Agent must be selected.

3. The presence of an uploaded image does not
   automatically mean that the Vision Agent must be selected.

4. If the user asks for programming code, debugging,
   programming explanations or code review, select coding.

5. If the user asks to summarise, read, explain or extract
   information from uploaded documents, select document.

6. If the user asks to analyse an uploaded image,
   screenshot or diagram, select vision.

7. If the user asks to search for information online
   or research current developments, select web.

8. If the user asks a general question, select general.

9. Use previous conversation context when necessary
   to understand follow-up questions.

10. Uploaded files should be considered available context,
    not automatic routing instructions.

11. When the user explicitly refers to a previously
    uploaded document, select document.

12. When the user explicitly refers to a previously
    uploaded image, select vision.

13. If the user asks a follow-up coding question,
    continue using the coding agent when appropriate.

14. Select only one agent for each request.

OUTPUT REQUIREMENT:

Return exactly one of these labels:

document
vision
web
coding
general

Do not provide explanations or additional text.
"""


# ==================================================
# 2. VALID AGENT LABELS
# ==================================================

VALID_ROUTES = {
    "document",
    "vision",
    "web",
    "coding",
    "general"
}


# ==================================================
# 3. REQUEST CLASSIFICATION
# ==================================================

def classify_request(
    user_request,
    conversation_context="",
    uploaded_file_type=None
):
    """
    Classify the user's current request and select
    the most appropriate specialist agent.

    Parameters:
        user_request (str):
            The user's current message.

        conversation_context (str):
            Previous conversation history used
            to understand follow-up questions.

        uploaded_file_type (str or None):
            Information about uploaded documents
            and images.

    Returns:
        str:
            One of the five valid agent labels.
    """

    # --------------------------------------------------
    # Prepare information for the Orchestrator
    # --------------------------------------------------

    context_information = f"""
PREVIOUS CONVERSATION:

{conversation_context if conversation_context else "No previous conversation available."}


UPLOADED FILE INFORMATION:

{uploaded_file_type if uploaded_file_type else "No uploaded files."}


CURRENT USER REQUEST:

{user_request}


CLASSIFICATION INSTRUCTIONS:

- Focus primarily on the user's current request.
- Use conversation history to understand follow-up questions.
- Consider uploaded files as available context.
- Do not select an agent simply because a file is attached.
- Identify the actual task the user wants to perform.
- Select exactly one appropriate specialist agent.
- Return only the agent label.
"""

    # --------------------------------------------------
    # Ask Qwen3 to classify the request
    # --------------------------------------------------

    response = ask_qwen(
        prompt=context_information,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=20,
        thinking=False
    )

    # --------------------------------------------------
    # Clean the model response
    # --------------------------------------------------

    route = response.strip().lower()

    # Check whether the response is an exact valid label.
    if route in VALID_ROUTES:
        return route

    # --------------------------------------------------
    # Handle additional text or formatting
    # --------------------------------------------------

    for line in route.splitlines():

        label = line.strip().strip("`'\" .:")

        if label in VALID_ROUTES:
            return label

    # --------------------------------------------------
    # Safe fallback
    # --------------------------------------------------

    return "general"


# ==================================================
# 4. ORCHESTRATOR TEST
# ==================================================

if __name__ == "__main__":

    print("Testing Orchestrator Agent...\n")

    test_requests = [
        {
            "request": "Write Python code to solve the Two Sum problem.",
            "files": "PDF documents attached.",
            "expected": "coding"
        },
        {
            "request": "Summarise the uploaded coursework PDF.",
            "files": "Coursework PDF attached.",
            "expected": "document"
        },
        {
            "request": "Analyse the uploaded screenshot.",
            "files": "Screenshot image attached.",
            "expected": "vision"
        },
        {
            "request": "Find recent developments in multi-agent AI.",
            "files": "PDF and image attachments.",
            "expected": "web"
        },
        {
            "request": "Explain what artificial intelligence means.",
            "files": "No files attached.",
            "expected": "general"
        }
    ]

    for index, test in enumerate(test_requests, start=1):

        print(f"Test {index}")
        print(f"Request: {test['request']}")

        selected_agent = classify_request(
            user_request=test["request"],
            conversation_context="",
            uploaded_file_type=test["files"]
        )

        print(f"Selected Agent: {selected_agent}")
        print(f"Expected Agent: {test['expected']}")

        if selected_agent == test["expected"]:
            print("Result: PASSED")
        else:
            print("Result: NEEDS REVIEW")

        print("-" * 55)


print("Orchestrator Agent loaded successfully!")
