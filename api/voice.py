"""Local voice input and output adapters; no audio or speech text is persisted here."""

from functools import lru_cache
from io import BytesIO
import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave

from api.config import settings


class VoiceInputError(RuntimeError):
    """A safe, user-displayable voice transcription error."""


class VoiceOutputError(RuntimeError):
    """A safe, user-displayable local speech-generation error."""


@lru_cache(maxsize=1)
def _whisper_model():
    """Load the small English model only on the first voice-input request."""
    from faster_whisper import WhisperModel

    settings.whisper_cache_dir.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        "base.en",
        device="cpu",
        compute_type="int8",
        download_root=str(settings.whisper_cache_dir),
    )


def transcribe_audio(audio: bytes) -> str:
    """Transcribe browser-recorded audio in memory, in English, on CPU."""
    if not audio:
        raise VoiceInputError("No audio was recorded. Please record again.")
    if len(audio) > settings.max_voice_audio_bytes:
        raise VoiceInputError(
            "This recording is too large to process. Please record a shorter clip."
        )

    try:
        segments, _ = _whisper_model().transcribe(
            BytesIO(audio),
            language="en",
            task="transcribe",
            vad_filter=True,
        )
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
    except Exception as exc:
        raise VoiceInputError(
            "Transcription failed. Please record again and retry."
        ) from exc

    if not transcript:
        raise VoiceInputError(
            "No English speech was detected. Please record again and retry."
        )
    return transcript


_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_CODE_FENCE = re.compile(r"```[^\n]*\n?(.*?)```", re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]*>")
CHUNK_CHARACTERS = 600


def clean_answer_for_speech(answer: str) -> str:
    """Remove common Markdown presentation markers while preserving answer text."""
    text = _CODE_FENCE.sub(r"\1", answer)
    text = _MARKDOWN_IMAGE.sub(r"\1", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = _HTML_TAG.sub(" ", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"~~(.*?)~~", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\w)(\*|_)(.+?)\1(?!\w)", r"\2", text, flags=re.DOTALL)
    return re.sub(r"\s+", " ", text).strip()


def _split_speech_text(text: str) -> list[str]:
    """Split long speech at sentence boundaries, with a whitespace fallback."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        for word in sentence.split():
            while len(word) > CHUNK_CHARACTERS:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(word[:CHUNK_CHARACTERS])
                word = word[CHUNK_CHARACTERS:]

            if current and len(current) + len(word) + 1 > CHUNK_CHARACTERS:
                chunks.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
    if current:
        chunks.append(current)
    return chunks


def _merge_wav_chunks(audio_chunks: list[bytes]) -> bytes:
    if not audio_chunks:
        raise VoiceOutputError(
            "The GPU TTS service returned invalid audio. Please retry voice output."
        )

    frames = []
    audio_format = None
    for audio in audio_chunks:
        try:
            with wave.open(BytesIO(audio), "rb") as wav:
                current_format = (
                    wav.getnchannels(),
                    wav.getsampwidth(),
                    wav.getframerate(),
                    wav.getcomptype(),
                )
                chunk_frames = wav.readframes(wav.getnframes())
        except (EOFError, OSError, wave.Error) as exc:
            raise VoiceOutputError(
                "The GPU TTS service returned invalid audio. Please retry voice output."
            ) from exc

        if current_format[3] != "NONE":
            raise VoiceOutputError(
                "The GPU TTS service returned invalid audio. Please retry voice output."
            )
        if audio_format is None:
            audio_format = current_format
        elif current_format != audio_format:
            raise VoiceOutputError(
                "Speech generation returned inconsistent audio formats. "
                "Please retry voice output."
            )
        frames.append(chunk_frames)

    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(audio_format[0])
        wav.setsampwidth(audio_format[1])
        wav.setframerate(audio_format[2])
        wav.writeframes(b"".join(frames))
    return output.getvalue()


def synthesize_speech(answer: str) -> bytes:
    """Request cloned WAV speech from the optional, local SGLang-Omni service."""
    text = clean_answer_for_speech(answer)
    if not text:
        raise VoiceOutputError("There is no answer text available to speak.")

    try:
        reference_text = settings.tts_reference_text_path.read_text(
            encoding="utf-8"
        ).strip()
    except (OSError, UnicodeError) as exc:
        raise VoiceOutputError(
            "The voice reference transcript is unavailable. "
            "Check the configured reference file."
        ) from exc
    if not reference_text:
        raise VoiceOutputError("The voice reference transcript is empty.")

    audio_chunks = []
    for chunk in _split_speech_text(text):
        body = json.dumps(
            {
                "model": settings.tts_model_id,
                "input": chunk,
                "voice": "default",
                "language": "English",
                "response_format": "wav",
                "references": [
                    {
                        "audio_path": str(settings.tts_reference_audio_path),
                        "text": reference_text,
                    }
                ],
            }
        ).encode("utf-8")
        try:
            request = Request(
                f"{settings.tts_base_url.rstrip('/')}/v1/audio/speech",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=settings.tts_timeout_seconds) as response:
                audio_chunks.append(response.read())
        except HTTPError as exc:
            raise VoiceOutputError(
                "Speech generation failed. Please retry voice output."
            ) from exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            raise VoiceOutputError(
                "Local voice output is unavailable. "
                "Check that the GPU TTS service is running."
            ) from exc

    return _merge_wav_chunks(audio_chunks)
