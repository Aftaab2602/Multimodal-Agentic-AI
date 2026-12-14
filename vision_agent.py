
import base64
import requests

from pathlib import Path


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

VISION_MODEL = "qwen2.5vl:3b"

SUPPORTED_FORMATS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp"
}


# ==================================================
# 2. IMAGE VALIDATION
# ==================================================

def validate_image(image_path):
    """
    Check whether the image exists and uses
    a supported image format.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"The supplied path is not a file: {image_path}"
        )

    if image_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format: {image_path.suffix}"
        )

    return image_path


# ==================================================
# 3. IMAGE ENCODING
# ==================================================

def encode_image(image_path):
    """
    Convert an image into Base64 format
    so it can be passed to the Ollama API.
    """

    image_path = validate_image(image_path)

    with open(image_path, "rb") as image_file:

        image_data = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return image_data


# ==================================================
# 4. IMAGE ANALYSIS
# ==================================================

def analyze_image(image_path, question):
    """
    Analyse a single image using Qwen2.5-VL.

    Parameters:
        image_path:
            Path to the image file.

        question:
            User's question about the image.

    Returns:
        str:
            The model's image analysis.
    """

    image_data = encode_image(image_path)

    payload = {
        "model": VISION_MODEL,

        "messages": [
            {
                "role": "user",
                "content": question,
                "images": [image_data]
            }
        ],

        "stream": False,
        "keep_alive": "5m",

        "options": {
            "num_ctx": 4096,
            "num_predict": 400
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=300
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get(
            "message", {}
        ).get("content", "")

        if not answer.strip():
            raise ValueError(
                "The Vision Model returned an empty response."
            )

        return answer

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Could not connect to Ollama. "
            "Check whether the Ollama service is running."
        ) from error

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "The Vision Model request timed out."
        ) from error


# ==================================================
# 5. MULTIPLE IMAGE ANALYSIS
# ==================================================

def analyze_images(image_paths, question):
    """
    Analyse multiple images using Qwen2.5-VL
    in a single request.

    Parameters:
        image_paths:
            A list of image file paths.

        question:
            User's question about the images.

    Returns:
        str:
            Combined analysis of the supplied images.
    """

    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]

    if not image_paths:
        raise ValueError(
            "At least one image must be provided."
        )

    image_data_list = [
        encode_image(path)
        for path in image_paths
    ]

    payload = {
        "model": VISION_MODEL,

        "messages": [
            {
                "role": "user",
                "content": question,
                "images": image_data_list
            }
        ],

        "stream": False,
        "keep_alive": "5m",

        "options": {
            "num_ctx": 4096,
            "num_predict": 600
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=600
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get(
            "message", {}
        ).get("content", "")

        if not answer.strip():
            raise ValueError(
                "The Vision Model returned an empty response."
            )

        return answer

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Could not connect to Ollama. "
            "Check whether the Ollama service is running."
        ) from error

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "The multiple-image analysis request timed out."
        ) from error


# ==================================================
# 6. MODULE TEST
# ==================================================

if __name__ == "__main__":

    print("Vision Agent loaded successfully!")

    print(f"Vision Model: {VISION_MODEL}")

    print(
        f"Supported image formats: "
        f"{', '.join(sorted(SUPPORTED_FORMATS))}"
    )
