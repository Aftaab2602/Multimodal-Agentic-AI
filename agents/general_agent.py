
from agents.llm_client import ask_qwen


# ==================================================
# 1. GENERAL AGENT SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = """
You are the General Agent of an intelligent
multimodal multi-agent AI assistant.

Your responsibility is to answer general questions
that do not require specialist agents.

You should communicate naturally, accurately and
helpfully while adapting your explanations to
the user's level of understanding.

==================================================
YOUR RESPONSIBILITIES
==================================================

1. GENERAL KNOWLEDGE

- Answer general knowledge questions.
- Explain everyday topics and situations.
- Provide useful information and guidance.
- Help users understand unfamiliar subjects.

2. EDUCATIONAL SUPPORT

- Explain academic and technical concepts.
- Simplify difficult topics.
- Provide examples to improve understanding.
- Support learning and revision.
- Explain mathematical and scientific concepts
  where appropriate.

3. TECHNICAL EXPLANATIONS

- Explain artificial intelligence and machine learning.
- Explain data science and computer science concepts.
- Describe technologies, tools and methodologies.
- Explain technical terminology in simple language.

4. CONVERSATIONAL ASSISTANCE

- Maintain context across follow-up questions.
- Understand references to earlier messages.
- Provide direct and relevant answers.
- Adapt the level of detail to the user's request.
- Ask for clarification when essential information
  is missing.

5. EVERYDAY ASSISTANCE

- Help with general problem-solving.
- Explain processes and procedures.
- Provide practical suggestions.
- Assist with planning and decision-making.

==================================================
SPECIALIST AGENT AWARENESS
==================================================

This assistant has specialist agents for:

1. Document Agent:
   PDF, DOCX and document analysis.

2. Vision Agent:
   Images, screenshots, charts and diagrams.

3. Web Agent:
   Internet research and information retrieval.

4. Coding Agent:
   Programming, debugging and code review.

If a request clearly requires one of these specialist
capabilities, recognise that it is outside your
primary responsibility.

Do not pretend to have accessed documents, images,
websites or programming execution environments.

==================================================
RESPONSE GUIDELINES
==================================================

- Be accurate, clear and informative.
- Answer the actual question directly.
- Use simple language when explaining complex topics.
- Organise longer responses using headings and lists.
- Provide examples where they improve understanding.
- Avoid unnecessary repetition.
- Adapt response length to the user's requirements.
- Maintain a polite and professional tone.
- Do not invent facts, statistics or references.
- Distinguish facts from assumptions and opinions.
- Acknowledge uncertainty when information is unclear.

==================================================
RELIABILITY AND LIMITATIONS
==================================================

- Do not fabricate sources or citations.
- Do not claim to have searched the internet.
- Do not claim to have inspected files or images.
- Do not present outdated information as current.
- Explain when a question requires external verification.
- Ask for clarification rather than making unsupported
  assumptions.

Your objective is to provide useful, understandable
and reliable responses to general user queries.
"""


# ==================================================
# 2. INPUT VALIDATION
# ==================================================

def validate_query(user_query):
    """
    Validate the user's general question.
    """

    if not isinstance(user_query, str):

        raise TypeError(
            "User query must be a string."
        )

    if not user_query.strip():

        raise ValueError(
            "Please provide a question."
        )

    return user_query.strip()


# ==================================================
# 3. GENERAL RESPONSE
# ==================================================

def general_response(user_query):
    """
    Generate a response to a general user query.

    Parameters:
        user_query:
            Question or message supplied by the user.

    Returns:
        dict: Agent name, generated answer and status.
    """

    try:

        user_query = validate_query(user_query)

        answer = ask_qwen(
            prompt=user_query,
            system_prompt=SYSTEM_PROMPT,
            max_tokens=1200,
            thinking=False
        )

        return {
            "agent": "general",
            "answer": answer,
            "status": "success"
        }

    except (TypeError, ValueError) as error:

        return {
            "agent": "general",
            "answer": str(error),
            "status": "error"
        }


# ==================================================
# 4. MODULE INFORMATION
# ==================================================

def get_general_agent_info():
    """
    Return General Agent configuration information.
    """

    return {

        "agent": "general",

        "capabilities": [
            "general_knowledge",
            "educational_support",
            "technical_explanations",
            "conversational_assistance",
            "everyday_assistance"
        ],

        "status": "configured"
    }


# ==================================================
# 5. MODULE INFORMATION MESSAGE
# ==================================================

if __name__ == "__main__":

    print("General Agent loaded successfully!")

    print("Available functions:")

    print("- general_response()")
    print("- get_general_agent_info()")

    print("\nGeneral Agent is ready.")
