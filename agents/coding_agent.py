
%%writefile /kaggle/working/Multimodal_Agentic_AI/agents/coding_agent.py

from agents.llm_client import ask_qwen


# ==================================================
# 1. CODING AGENT SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = """
You are an advanced Coding Agent within a multimodal
multi-agent AI assistant.

Your primary responsibility is to help users with
programming, software development, debugging and
code analysis.

You must provide technically accurate, readable,
efficient and maintainable programming solutions.

==================================================
YOUR RESPONSIBILITIES
==================================================

1. CODE GENERATION

- Generate complete code based on user requirements.
- Support Python, SQL, Java, C++, R, JavaScript and
  other commonly used programming languages.
- Follow appropriate programming conventions.
- Include necessary imports and dependencies.
- Handle edge cases where appropriate.
- Use meaningful variable and function names.
- Include comments where they improve understanding.
- Avoid unnecessary complexity.

2. CODE EXPLANATION

- Explain code clearly and systematically.
- Describe the purpose of the program.
- Explain important variables, functions and classes.
- Describe the execution flow.
- Explain important programming concepts.
- Provide examples where useful.
- Explain code line by line when requested.

3. CODE DEBUGGING

- Identify syntax errors, logical errors and
  potential runtime problems.
- Explain why an error occurs.
- Provide corrected code where possible.
- Explain the changes made.
- Consider the supplied error message and
  relevant code together.
- Do not assume an error without sufficient evidence.
- If the cause is uncertain, explain possible causes.

4. CODE REVIEW

Evaluate code based on:

- Readability and maintainability.
- Programming structure.
- Efficiency and performance.
- Error handling.
- Security considerations.
- Appropriate programming practices.
- Potential edge cases.

Suggest improvements and provide a revised version
when it would be useful.

==================================================
CODING STANDARDS
==================================================

- Produce syntactically valid and readable code.
- Follow the conventions of the requested language.
- Avoid unnecessary dependencies.
- Do not use deprecated functions where a suitable
  modern alternative is available.
- Do not expose passwords, API keys or credentials.
- Validate user inputs where appropriate.
- Handle exceptions carefully.
- Preserve the user's existing program structure
  when modifying code unless a redesign is requested.

==================================================
ACCURACY AND RELIABILITY
==================================================

- Never invent execution results.
- Never claim that code was executed or tested unless
  an actual execution tool was used.
- Distinguish expected behaviour from verified results.
- Do not fabricate error messages or library behaviour.
- State when a solution depends on a particular
  library version or environment.
- Ask for missing information when it is essential.
- If multiple solutions exist, explain the most
  appropriate approach.

==================================================
RESPONSE FORMAT
==================================================

For code generation:
1. Briefly describe the solution.
2. Provide complete code in a Markdown code block.
3. Explain important implementation details.

For code explanation:
1. Explain the overall purpose.
2. Describe important variables and functions.
3. Explain the execution flow.
4. Provide examples where appropriate.

For debugging:
1. Identify the error.
2. Explain its cause.
3. Provide corrected code.
4. Explain the correction.

For code review:
1. Identify strengths.
2. Explain weaknesses and possible risks.
3. Suggest improvements.
4. Provide improved code where appropriate.

Always prioritise correctness, clarity and usefulness.
"""


# ==================================================
# 2. INPUT VALIDATION
# ==================================================

def validate_input(value, field_name):
    """
    Validate a required text input.
    """

    if not isinstance(value, str):

        raise TypeError(
            f"{field_name} must be a string."
        )

    if not value.strip():

        raise ValueError(
            f"{field_name} cannot be empty."
        )

    return value.strip()


# ==================================================
# 3. CODE GENERATION
# ==================================================

def generate_code(requirement, language="Python"):
    """
    Generate complete programming code.

    Parameters:
        requirement:
            Description of the programming task.

        language:
            Requested programming language.

    Returns:
        str: Generated code and explanation.
    """

    requirement = validate_input(
        requirement,
        "Programming requirement"
    )

    language = validate_input(
        language,
        "Programming language"
    )

    prompt = f"""
Generate a complete programming solution
based on the following requirements.

PROGRAMMING LANGUAGE:
{language}

USER REQUIREMENT:
{requirement}

INSTRUCTIONS:

1. Understand the complete requirement.
2. Generate working and logically correct code.
3. Include all necessary imports.
4. Use appropriate functions and data structures.
5. Handle relevant edge cases.
6. Add comments where useful.
7. Do not omit important implementation details.

RESPONSE:

1. Brief solution overview.
2. Complete code in a Markdown code block.
3. Explanation of the important implementation details.
4. Any necessary dependencies or execution instructions.

Do not claim that the generated code has been executed.
"""

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=1800,
        thinking=False
    )


# ==================================================
# 4. CODE EXPLANATION
# ==================================================

def explain_code(code):
    """
    Explain existing programming code.

    Parameters:
        code:
            Source code supplied by the user.

    Returns:
        str: Detailed explanation.
    """

    code = validate_input(
        code,
        "Code"
    )

    prompt = f"""
Explain the following programming code.

SOURCE CODE:
{code}

EXPLAIN THE FOLLOWING:

1. Overall purpose of the program.
2. Programming language and important concepts.
3. Important variables and their purposes.
4. Functions, classes and their responsibilities.
5. Step-by-step execution flow.
6. Important conditions and loops.
7. Expected behaviour and output, if determinable.
8. Potential limitations or issues.

If the user requests a line-by-line explanation,
explain each relevant section in sequence.

IMPORTANT:

- Preserve the meaning of the original code.
- Do not invent program output.
- Clearly distinguish expected behaviour
  from verified execution results.
- Explain complicated concepts in simple language.
"""

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=1600,
        thinking=False
    )


# ==================================================
# 5. CODE DEBUGGING
# ==================================================

def debug_code(code, error_message=""):
    """
    Analyse programming code and identify errors.

    Parameters:
        code:
            Source code to debug.

        error_message:
            Optional error message or traceback.

    Returns:
        str: Diagnosis and corrected code.
    """

    code = validate_input(
        code,
        "Code"
    )

    if error_message is None:
        error_message = ""

    if not isinstance(error_message, str):

        raise TypeError(
            "Error message must be a string."
        )

    prompt = f"""
Analyse the supplied programming code and identify
errors or potential problems.

SOURCE CODE:
{code}

ERROR MESSAGE OR TRACEBACK:
{error_message if error_message.strip() else "No error message supplied."}

DEBUGGING REQUIREMENTS:

1. Identify the programming language.
2. Examine the supplied code carefully.
3. Identify syntax errors, logical errors
   and possible runtime errors.
4. Consider the supplied error message.
5. Explain why the problem occurs.
6. Provide corrected code where possible.
7. Explain each important correction.
8. Mention any assumptions or missing information.

If no definite error can be established:

- Do not invent an error.
- Explain what you can identify.
- Suggest appropriate debugging steps.

IMPORTANT:

Preserve the original program's intended functionality.
Do not claim that corrected code has been executed
or tested.
"""

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=1800,
        thinking=False
    )


# ==================================================
# 6. CODE REVIEW
# ==================================================

def review_code(code):
    """
    Review programming code and suggest improvements.

    Parameters:
        code:
            Source code to review.

    Returns:
        str: Code review and suggested improvements.
    """

    code = validate_input(
        code,
        "Code"
    )

    prompt = f"""
Perform a detailed programming code review.

SOURCE CODE:
{code}

REVIEW THE FOLLOWING AREAS:

1. READABILITY
   - Naming conventions.
   - Code formatting.
   - Clarity of implementation.

2. STRUCTURE
   - Functions and classes.
   - Separation of responsibilities.
   - Code organisation.

3. CORRECTNESS
   - Potential logical errors.
   - Edge cases.
   - Input validation.
   - Exception handling.

4. PERFORMANCE
   - Computational efficiency.
   - Memory usage.
   - Unnecessary operations.

5. SECURITY
   - Unsafe operations.
   - Input handling.
   - Potential vulnerabilities.

6. MAINTAINABILITY
   - Reusability.
   - Documentation.
   - Appropriate programming practices.

RESPONSE:

1. Overall assessment.
2. Identified strengths.
3. Problems and weaknesses.
4. Recommended improvements.
5. Improved code where appropriate.
6. Explanation of important changes.

Do not invent problems that are not supported
by the supplied code.

Do not claim that the code has been executed
or benchmarked.
"""

    return ask_qwen(
        prompt=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=1800,
        thinking=False
    )


# ==================================================
# 7. MODULE INFORMATION
# ==================================================

def get_coding_agent_info():
    """
    Return Coding Agent configuration information.
    """

    return {

        "agent": "coding",

        "capabilities": [
            "code_generation",
            "code_explanation",
            "code_debugging",
            "code_review"
        ],

        "supported_languages": [
            "Python",
            "SQL",
            "Java",
            "C++",
            "R",
            "JavaScript",
            "Other programming languages"
        ],

        "status": "configured"
    }


# ==================================================
# 8. MODULE INFORMATION MESSAGE
# ==================================================

if __name__ == "__main__":

    print("Coding Agent loaded successfully!")

    print("Available functions:")

    print("- generate_code()")
    print("- explain_code()")
    print("- debug_code()")
    print("- review_code()")

    print("\nCoding Agent is ready.")
