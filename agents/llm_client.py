
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:14b"


def ask_qwen(
    prompt,
    system_prompt=None,
    max_tokens=300,
    thinking=False
):
    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "think": thinking,
        "keep_alive": "10m",
        "options": {
            "num_ctx": 4096,
            "num_predict": max_tokens
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    return response.json()["message"]["content"]
