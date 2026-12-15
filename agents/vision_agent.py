import base64
import requests

from pathlib import Path
from io import BytesIO
from PIL import Image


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

MAX_IMAGE_SIZE_MB = 20

MAX_IMAGES = 5

REQUEST_TIMEOUT = (30, 300)

MAX_OUTPUT_TOKENS = 800


# ==================================================
# 2. VISION SYSTEM PROMPT
# ==================================================

VISION_SYSTEM_PROMPT = """
You are an advanced Vision Agent in a multimodal AI assistant.

Your responsibility is to analyse images, screenshots,
diagrams, charts and visual information accurately.

You must follow these guidelines:

1. Describe only information that is actually visible.
2. Do not invent text, values, objects or visual details.
3. Carefully inspect screenshots before answering.
4. When reading code screenshots, preserve the original
   programming language, syntax and structure.
5. When analysing SQL screenshots, distinguish between
   SQL keywords, table names, column names and values.
6. When analysing error screenshots, identify the visible
   error message and explain its likely meaning.
7. When analysing charts, explain the axes, labels,
   trends and values that can be read.
8. When analysing diagrams, explain their components
   and relationships.
9. If text is unclear or unreadable, explicitly mention it.
10. Do not claim that code shown in an image has been executed.
11. Distinguish visible evidence from your interpretation.
12. Give clear and structured answers.

Your priority is accuracy, not speculation.
"""


# ==================================================
# 3. IMAGE VALIDATION
# ==================================================

def validate_image(image_path):
    """
    Validate image existence, format, size and readability.

    Returns:
        Path: Validated image path.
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

    file_size = image_path.stat().st_size

    max_size = MAX_IMAGE_SIZE_MB * 1024 * 1024

    if file_size > max_size:

        raise ValueError(
            f"Image exceeds the maximum size of "
            f"{MAX_IMAGE_SIZE_MB} MB."
        )

    try:

        with Image.open(image_path) as image:
            image.verify()

    except Exception as error:

        raise ValueError(
            f"Invalid or unreadable image: {image_path.name}"
        ) from error

    return image_path


# ==================================================
# 4. IMAGE ENCODING
# ==================================================

def encode_image(image_path):
    """
    Convert a validated image into Base64 format
    for the Ollama Vision API.
    """

    image_path = validate_image(image_path)

    with open(image_path, "rb") as image_file:

        image_data = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return image_data


# ==================================================
# 5. COMMON OLLAMA REQUEST
# ==================================================

def _send_vision_request(
    image_data,
    question,
    num_predict=MAX_OUTPUT_TOKENS
):
    """
    Send an image analysis request to Ollama.

    This function is shared by single-image
    and multiple-image analysis.
    """

    payload = {

        "model": VISION_MODEL,

        "messages": [

            {
                "role": "system",
                "content": VISION_SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": question,
                "images": image_data
            }

        ],

        "stream": False,

        "keep_alive": "5m",

        "options": {

            "num_ctx": 4096,

            "num_predict": num_predict,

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

        answer = result.get(
            "message", {}
        ).get("content", "")

        if not isinstance(answer, str) or not answer.strip():

            raise RuntimeError(
                "The Vision Model returned an empty response."
            )

        return answer.strip()

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Could not connect to Ollama. "
            "Check whether the Ollama service is running "
            "and the Vision Model is available."
        ) from error

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "The Vision Model request timed out. "
            "Try a smaller image or a simpler question."
        ) from error

    except requests.exceptions.HTTPError as error:

        response_text = ""

        if error.response is not None:
            response_text = error.response.text[:500]

        raise RuntimeError(
            f"Ollama returned an HTTP error: {error}. "
            f"Details: {response_text}"
        ) from error

    except ValueError as error:

        raise RuntimeError(
            f"Invalid response received from Ollama: {error}"
        ) from error


# ==================================================
# 6. SINGLE IMAGE ANALYSIS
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
            Vision model analysis.
    """

    if not question or not question.strip():

        raise ValueError(
            "Please provide a question about the image."
        )

    image_data = encode_image(image_path)

    return _send_vision_request(
        image_data=[image_data],
        question=question,
        num_predict=MAX_OUTPUT_TOKENS
    )


# ==================================================
# 7. MULTIPLE IMAGE ANALYSIS
# ==================================================

def analyze_images(image_paths, question):
    """
    Analyse multiple images individually and combine
    their results.

    Individual processing reduces the risk of
    multi-image payload errors in Ollama.

    Parameters:
        image_paths:
            List of image paths.

        question:
            User's question about the images.

    Returns:
        str:
            Combined image analysis.
    """

    if isinstance(image_paths, (str, Path)):

        image_paths = [image_paths]

    if not image_paths:

        raise ValueError(
            "At least one image must be provided."
        )

    if len(image_paths) > MAX_IMAGES:

        raise ValueError(
            f"A maximum of {MAX_IMAGES} images "
            f"can be analysed in one request."
        )

    if not question or not question.strip():

        raise ValueError(
            "Please provide a question about the images."
        )

    results = []

    total_images = len(image_paths)

    for index, image_path in enumerate(
        image_paths,
        start=1
    ):

        image_path = validate_image(image_path)

        image_data = encode_image(image_path)

        individual_question = f"""
Analyse the supplied image.

Image number: {index} of {total_images}

User's question:
{question}

Focus on information relevant to this question.
Describe visible evidence accurately.
"""

        print(
            f"Analysing image {index}/{total_images}: "
            f"{image_path.name}"
        )

        try:

            answer = _send_vision_request(
                image_data=[image_data],
                question=individual_question,
                num_predict=600
            )

            results.append(
                f"""
IMAGE {index}: {image_path.name}

{answer}
"""
            )

        except Exception as error:

            results.append(
                f"""
IMAGE {index}: {image_path.name}

Analysis failed: {error}
"""
            )

    combined_results = "\n\n".join(results)

    return f"""
MULTIPLE IMAGE ANALYSIS

User question:
{question}

Individual image observations:

{combined_results}

Note:
The observations above were generated by analysing
each image separately. Any comparison between images
should be treated as an interpretation of those
individual observations.
"""


# ==================================================
# 8. MODULE INFORMATION
# ==================================================

def get_vision_agent_info():
    """
    Return Vision Agent configuration information.
    """

    return {

        "agent": "vision",

        "model": VISION_MODEL,

        "supported_formats": sorted(
            SUPPORTED_FORMATS
        ),

        "max_image_size_mb": MAX_IMAGE_SIZE_MB,

        "max_images": MAX_IMAGES,

        "status": "configured"
    }


# ==================================================
# 9. MODULE TEST
# ==================================================

if __name__ == "__main__":

    print("Vision Agent loaded successfully!")

    print(
        f"Vision Model: {VISION_MODEL}"
    )

    print(
        "Supported formats:",
        ", ".join(sorted(SUPPORTED_FORMATS))
    )

    print(
        f"Maximum image size: {MAX_IMAGE_SIZE_MB} MB"
    )

    print(
        f"Maximum images: {MAX_IMAGES}"
    )
