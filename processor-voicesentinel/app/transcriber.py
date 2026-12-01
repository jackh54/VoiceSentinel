import asyncio
import io
import logging
import os
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

TARGET_SAMPLE_RATE = 16000


def _decode_wav_bytes(audio_data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio_data), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    return samples, sample_rate


def _resample_to_target(audio: np.ndarray, sample_rate: int, target_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    if sample_rate == target_rate or len(audio) == 0:
        return audio
    ratio = sample_rate / target_rate
    indices = (np.arange(int(len(audio) / ratio)) * ratio).astype(np.int64)
    indices = indices[indices < len(audio)]
    return audio[indices]


class FasterWhisperTranscriber:
    def __init__(self, model_name: str = "Systran/faster-whisper-large-v3", language: str = "auto", config: dict = None):
        self.model_name = model_name
        self.language = language
        self.config = config or {}
        self.model = None
        self._load_model()
        transcription = self.config.get("transcription", {})
        self.timeout_seconds = transcription.get("timeout_seconds", 30)
        self.beam_size = max(1, int(transcription.get("beam_size", 5)))
        self.vad_filter = bool(transcription.get("vad_filter", True))
        self.use_memory_input = bool(transcription.get("use_memory_input", False))
        audio_cfg = self.config.get("audio", {})
        min_ms = int(audio_cfg.get("min_audio_length_ms", 50))
        sample_rate = int(audio_cfg.get("sample_rate", TARGET_SAMPLE_RATE))
        channels = int(audio_cfg.get("channels", 1))
        self._min_audio_bytes = 44 + int(min_ms * (sample_rate * channels * 2) / 1000.0)
        self._wav_bytes_per_second = sample_rate * channels * 2

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel

            os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
            os.environ['TQDM_DISABLE'] = '1'

            hf_token = self.config.get("transcription", {}).get("huggingface_token", "")
            if hf_token:
                os.environ['HF_TOKEN'] = hf_token
                logger.info("Hugging Face token configured for model downloads")

            device = self.config.get("transcription", {}).get("device", "cpu")
            compute_type = self.config.get("transcription", {}).get("compute_type", "int8")
            cpu_threads = self.config.get("transcription", {}).get("cpu_threads", 2)
            processing = self.config.get("processing", {}) or {}
            # One model worker per STT slot; otherwise concurrent transcribe() calls queue inside CTranslate2.
            stt_workers = max(1, int(processing.get("stt_concurrency") or processing.get("worker_count") or 1))
            # Own pool, one thread per model worker: a stuck transcription must not starve the
            # default executor that license checks, load reports and log writes share.
            self._executor = ThreadPoolExecutor(max_workers=stt_workers, thread_name_prefix="stt")

            logger.info(
                "Loading Faster Whisper model=%s device=%s compute=%s (first run may download several GB)",
                self.model_name,
                device,
                compute_type,
            )

            for log_name in ('huggingface_hub', 'huggingface_hub.file_download', 'tqdm'):
                logging.getLogger(log_name).setLevel(logging.WARNING)
                logging.getLogger(log_name).propagate = True

            self.model = WhisperModel(
                self.model_name,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                num_workers=stt_workers,
            )

            logger.info("Faster Whisper model loaded: %s", self.model_name)
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _max_new_tokens(self, audio_data: bytes) -> int:
        seconds = max(0, len(audio_data) - 44) / self._wav_bytes_per_second
        # Fast speech is ~4 tokens/s; this leaves room for it while stopping a looping
        # decode long before Whisper's 448-token limit.
        return min(224, int(6 * seconds) + 16)

    def _transcribe_sync(self, audio_data: bytes) -> tuple:
        language = None if self.language == "auto" else self.language
        transcribe_kwargs = {
            "language": language,
            "beam_size": self.beam_size,
            "temperature": 0.0,
            "vad_filter": self.vad_filter,
            # Clips are at most 30 s, so one window covers them; timestamps only add seek
            # passes that re-encode the audio when a decode is cut short.
            "without_timestamps": True,
            "condition_on_previous_text": False,
            "max_new_tokens": self._max_new_tokens(audio_data),
        }

        if self.use_memory_input:
            try:
                audio_array, sample_rate = _decode_wav_bytes(audio_data)
                audio_array = _resample_to_target(audio_array, sample_rate)
                segments, info = self.model.transcribe(audio_array, **transcribe_kwargs)
                return self._segments_to_result(segments, info)
            except Exception as e:
                logger.debug("In-memory transcribe failed, falling back to temp file: %s", e)

        segments, info = self.model.transcribe(io.BytesIO(audio_data), **transcribe_kwargs)
        return self._segments_to_result(segments, info)

    @staticmethod
    def _segments_to_result(segments, info) -> tuple:
        transcript = "\n".join(
            seg.text.strip() for seg in segments if seg.text and seg.text.strip()
        ).strip()
        raw = getattr(info, "language", None) if info is not None else None
        if isinstance(raw, str) and raw.strip():
            detected_language = raw.strip()
        else:
            detected_language = "unknown"
        return transcript, detected_language

    async def transcribe(self, audio_data: bytes) -> tuple:
        if not self.model or len(audio_data) < self._min_audio_bytes:
            return "", "unknown"

        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self._executor, self._transcribe_sync, audio_data)
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            # The thread can't be cancelled. Hold the caller's STT slot until it really
            # finishes, so the next job doesn't queue inside CTranslate2 behind it.
            logger.error("Transcription timed out after %ss; waiting for the thread to finish", self.timeout_seconds)
            await asyncio.gather(future, return_exceptions=True)
            raise


def create_transcriber(transcriber_type: str, **kwargs):
    return FasterWhisperTranscriber(**kwargs)
