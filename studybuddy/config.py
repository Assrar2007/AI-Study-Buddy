"""Limits and settings. Values marked (env) can be overridden by environment variables."""

import os

LANGUAGE_MODEL = os.environ.get("STUDY_BUDDY_MODEL", "google/flan-t5-base")  # (env)
WHISPER_MODEL = os.environ.get("STUDY_BUDDY_WHISPER", "tiny")  # (env)
DEVICE = os.environ.get("STUDY_BUDDY_DEVICE", "cpu")  # (env) "cpu" or "cuda"

MAX_PDF_MB = 25
MAX_PDF_PAGES = 300
MAX_AUDIO_MB = 50
MAX_AUDIO_MINUTES = 60
MAX_SOURCE_CHARS = 400_000
MAX_BACKUP_MB = 10
MAX_SESSIONS = 10

# FLAN-T5 is trained on 512-token inputs. Chunks leave room for the instructions.
MODEL_INPUT_TOKENS = 512
CHUNK_TOKENS = 360

AUDIO_TYPES = ["wav", "mp3", "m4a", "ogg", "flac"]
