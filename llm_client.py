import requests

from config import OLLAMA_GENERATE_URL, OLLAMA_MODEL_NAME


def call_ollama(prompt: str, model_name: str = OLLAMA_MODEL_NAME) -> str:
    """
    调用本地 Ollama。
    """
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 120,
            "repeat_penalty": 1.15,
        },
    }

    response = requests.post(
        OLLAMA_GENERATE_URL,
        json=payload,
        timeout=180,
    )

    response.raise_for_status()

    data = response.json()
    return data.get("response", "").strip()