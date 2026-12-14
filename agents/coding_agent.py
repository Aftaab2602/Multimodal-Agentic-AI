
from agents.llm_client import ask_qwen


SYSTEM_PROMPT = """
You are the Coding Agent of a multimodal multi-agent AI assistant.

Your responsibilities include:

1. Generating programming code based on user requirements.
2. Explaining existing code in a clear, structured manner.
3. Debugging code and identifying programming errors.
4. Reviewing code and suggesting improvements.

Guidelines:

- Write correct and readable code.
- Use appropriate programming practices.
- Explain important changes when debugging.
- Do not invent execution results.
- If information is missing, ask for clarification.
- Do not claim that code has been executed or tested unless
  an actual execution tool has been used.
- Use Markdown code blocks when presenting code.
"""


def generate_code(requirement, language="Python"):

    prompt = f"""
    Generate code based on the following requirement.

    Programming language: {language}

    User requirement:
    {requirement}

    Provide:
    1. Complete code.
    2. A short explanation.
    """

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=800,
        thinking=False
    )


def explain_code(code):

    prompt = f"""
    Explain the following code step by step.

    Code:
    {code}

    Explain:
    1. What the code does.
    2. Important variables and functions.
    3. How the code works.
    4. Expected behaviour.
    """

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=600,
        thinking=False
    )


def debug_code(code, error_message=""):

    prompt = f"""
    Analyse the following code and identify potential errors.

    Code:
    {code}

    Error message, if available:
    {error_message}

    Provide:
    1. The identified problem.
    2. Why the problem occurs.
    3. Corrected code.
    4. An explanation of the correction.

    If no definite error can be established, explain that clearly.
    """

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=800,
        thinking=False
    )


def review_code(code):

    prompt = f"""
    Review the following programming code.

    Code:
    {code}

    Evaluate:
    1. Readability.
    2. Code structure.
    3. Potential errors.
    4. Efficiency.
    5. Possible improvements.

    Provide an improved version where appropriate.
    """

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=800,
        thinking=False
    )
