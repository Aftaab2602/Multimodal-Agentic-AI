import requests

# --------------------------------------------------
# OLLAMA CONFIGURATION
# --------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_NAME = "qwen3:14b"

REQUEST_TIMEOUT = (30, 600)

CONTEXT_LENGTH = 4096

KEEP_ALIVE = "10m"


# --------------------------------------------------
# MAIN QWEN LLM CLIENT
# --------------------------------------------------

def ask_qwen(
    prompt,
    system_prompt=None,
    max_tokens=300,
    thinking=False
):
    """
    Send a prompt to the Qwen model through Ollama.

    Parameters:
        prompt (str): User prompt.
        system_prompt (str, optional): System instructions.
        max_tokens (int): Maximum generated tokens.
        thinking (bool): Enable or disable model thinking.

    Returns:
        str: Generated response from Qwen.
    """

    # Validate prompt
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The prompt cannot be empty.")

    # Validate token limit
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")

    # Construct conversation messages
    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": str(system_prompt)
        })

    messages.append({
        "role": "user",
        "content": prompt.strip()
    })

    # Ollama request payload
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "think": bool(thinking),
        "keep_alive": KEEP_ALIVE,
        "options": {
            "num_ctx": CONTEXT_LENGTH,
            "num_predict": max_tokens,
            "temperature": 0.2
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        # Validate Ollama response structure
        if "message" not in result:
            raise RuntimeError(
                "Ollama returned an invalid response: "
                "missing message field."
            )

        message = result["message"]

        content = message.get("content", "")

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "Qwen returned an empty response."
            )

        return content.strip()

    except requests.exceptions.ConnectionError as error:

        raise ConnectionError(
            "Unable to connect to Ollama. "
            "Check whether the Ollama server is running "
            "and accessible at " + OLLAMA_URL
        ) from error

    except requests.exceptions.Timeout as error:

        raise TimeoutError(
            "The Qwen request timed out. "
            "The model may need more time to generate a response."
        ) from error

    except requests.exceptions.HTTPError as error:

        error_details = response.text[:1000]

        raise RuntimeError(
            f"Ollama HTTP error: {error}\n"
            f"Details: {error_details}"
        ) from error

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"An Ollama request error occurred: {error}"
        ) from error

    except ValueError as error:

        raise RuntimeError(
            f"Unable to decode the Ollama response: {error}"
        ) from error


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

def get_model_info():

    return {
        "provider": "Ollama",
        "model": MODEL_NAME,
        "endpoint": OLLAMA_URL,
        "context_length": CONTEXT_LENGTH,
        "keep_alive": KEEP_ALIVE,
        "thinking_supported": True
    }
