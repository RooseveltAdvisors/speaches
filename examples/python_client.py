#!/usr/bin/env python3

import logging
import sys
import time
from pathlib import Path

import requests
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class TranscriptionResponse(BaseModel):
    text: str


class HealthResponse(BaseModel):
    message: str


def check_health(base_url: str = "http://0.0.0.0:8000", timeout: int = 5) -> bool:
    try:
        response = requests.get(f"{base_url}/health", timeout=timeout)
        response.raise_for_status()
        health = HealthResponse(**response.json())
        logger.info(f"Health check passed: {health.message}")
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Health check failed: {e}")
        return False


def wait_for_service(
    base_url: str = "http://0.0.0.0:8000", max_attempts: int = 30, delay: int = 2
) -> bool:
    logger.info("Waiting for service to be ready...")
    for attempt in range(1, max_attempts + 1):
        if check_health(base_url):
            logger.info("Service is ready!")
            return True
        logger.info(f"Service not ready yet, attempt {attempt}/{max_attempts}")
        time.sleep(delay)
    logger.error("Service did not become ready in time")
    return False


def download_model(model_id: str, base_url: str = "http://0.0.0.0:8000") -> bool:
    import urllib.parse

    logger.info(f"Downloading model: {model_id}")
    model_id_encoded = urllib.parse.quote(model_id, safe="")

    try:
        response = requests.post(
            f"{base_url}/v1/models/{model_id_encoded}", timeout=600
        )
        response.raise_for_status()
        logger.info(f"Model {model_id} downloaded successfully")
        return True
    except requests.exceptions.RequestException:
        logger.exception(f"Failed to download model {model_id}")
        return False


def transcribe_audio(
    audio_file_path: Path,
    base_url: str = "http://0.0.0.0:8000",
    model: str = "Systran/faster-distil-whisper-large-v3",
    language: str = "en",
    response_format: str = "json",
    temperature: float = 0.0,
) -> str | None:
    if not audio_file_path.exists():
        logger.error(f"Audio file not found: {audio_file_path}")
        return None

    logger.info(f"Transcribing audio file: {audio_file_path}")
    logger.info(f"Model: {model}, Language: {language}")

    try:
        with audio_file_path.open("rb") as audio_file:
            files = {"file": (audio_file_path.name, audio_file, "audio/mpeg")}
            data = {
                "model": model,
                "language": language,
                "response_format": response_format,
                "temperature": str(temperature),
            }

            response = requests.post(
                f"{base_url}/v1/audio/transcriptions",
                files=files,
                data=data,
                timeout=300,
            )
            response.raise_for_status()

            if response_format == "json":
                transcription = TranscriptionResponse(**response.json())
                logger.info("Transcription completed successfully")
                return transcription.text
            else:
                logger.info("Transcription completed successfully")
                return response.text

    except requests.exceptions.Timeout:
        logger.exception("Request timed out")
        return None
    except requests.exceptions.RequestException:
        logger.exception("Request failed")
        return None
    except Exception:
        logger.exception("Unexpected error occurred")
        return None


def main() -> int:
    base_url = "http://0.0.0.0:8000"

    if not wait_for_service(base_url):
        logger.error("Service is not available. Please start the Docker container.")
        return 1

    model = "Systran/faster-distil-whisper-large-v3"
    logger.info(f"Ensuring model {model} is downloaded...")
    if not download_model(model, base_url):
        logger.error("Failed to download model")
        return 1

    audio_file = Path(__file__).parent.parent / "2025-10-15_09_31_34.mp3"

    if not audio_file.exists():
        logger.error(f"Audio file not found: {audio_file}")
        logger.info("Please ensure the audio file exists in the project root.")
        return 1

    transcription = transcribe_audio(audio_file, base_url, model)

    if transcription:
        logger.info("=" * 80)
        logger.info("TRANSCRIPTION RESULT:")
        logger.info("=" * 80)
        print(transcription)
        logger.info("=" * 80)
        return 0
    else:
        logger.error("Transcription failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
