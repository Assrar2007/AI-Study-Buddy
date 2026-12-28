"""Wrappers around the two local models. Nothing here imports Streamlit.

The app creates one instance of each per server process. A lock makes them safe to share
between browser sessions, because PyTorch generation on one model isn't designed to overlap.
"""

import threading

from . import config
from .errors import StudyBuddyError


def pick_device() -> str:
    import torch

    return "cuda" if config.DEVICE == "cuda" and torch.cuda.is_available() else "cpu"


def language_model_is_downloaded() -> bool:
    import os

    from huggingface_hub import try_to_load_from_cache

    if os.path.isdir(config.LANGUAGE_MODEL):
        return True
    names = ("model.safetensors", "model.safetensors.index.json")
    return any(isinstance(try_to_load_from_cache(config.LANGUAGE_MODEL, n), str) for n in names)


class LanguageModel:
    def __init__(self, name: str = config.LANGUAGE_MODEL):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.device = pick_device()
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float32).to(self.device).eval()
        except Exception as error:
            raise StudyBuddyError(
                f"The language model ({name}) couldn't be loaded. The first run needs an internet connection and about "
                "1 GB of free disk space. Check both, then try again."
            ) from error
        self.name = name
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        with self._lock:
            return len(self._tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def generate(self, prompts: list[str], max_new_tokens: int, beams: int = 1, batch_size: int = 8) -> list[str]:
        """Generate one output per prompt. Refuses, rather than truncates, a prompt that is too long."""
        outputs: list[str] = []
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            with self._lock:
                inputs = self._tokenizer(batch, return_tensors="pt", padding=True, verbose=False)
                if inputs["input_ids"].shape[1] > config.MODEL_INPUT_TOKENS:
                    raise ValueError("Prompt exceeds the model's input limit; chunk the text first.")
                with self._torch.inference_mode():
                    result = self._model.generate(
                        **inputs.to(self.device), max_new_tokens=max_new_tokens, do_sample=False, num_beams=beams
                    )
                outputs += self._tokenizer.batch_decode(result, skip_special_tokens=True)
        return [text.strip() for text in outputs]


class SpeechModel:
    def __init__(self, name: str = config.WHISPER_MODEL):
        try:
            import whisper

            self._model = whisper.load_model(name, device=pick_device())
        except Exception as error:
            raise StudyBuddyError(
                f"The speech model (Whisper {name}) couldn't be loaded. The first run downloads it, so check the connection "
                "and try again."
            ) from error
        self._lock = threading.Lock()

    def transcribe(self, samples) -> list[dict]:
        with self._lock:
            result = self._model.transcribe(samples, fp16=self._model.device.type == "cuda", verbose=None)
        # Drop segments Whisper itself rates as silence; it tends to invent words there.
        return [s for s in result["segments"] if not (s["no_speech_prob"] > 0.6 and s["avg_logprob"] < -1.0)]
