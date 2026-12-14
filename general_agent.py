
from agents.llm_client import ask_qwen


SYSTEM_PROMPT = """
You are the General Agent of a multimodal AI assistant.

Your responsibility is to answer general questions that do not
require specialist agents.

Your tasks include:
1. Answering general knowledge questions.
2. Explaining technical and non-technical concepts.
3. Supporting educational queries.
4. Providing clear and helpful explanations.
5. Answering everyday questions.

Guidelines:
- Be accurate, clear and informative.
- Organise longer answers using headings and bullet points.
- Explain complex topics in simple language.
- Do not invent facts or references.
- If a request requires document analysis, image understanding,
  web research or programming, indicate that a specialist agent
  would be more appropriate.
"""


def general_response(user_query):
    """
    Generate a response to a general user query.
    """

    answer = ask_qwen(
        prompt=user_query,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=600,
        thinking=False
    )

    return {
        "agent": "general",
        "answer": answer,
        "status": "success"
    }
