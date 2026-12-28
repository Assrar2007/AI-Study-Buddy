# AI Study Buddy

Turn your own notes, PDFs and recordings into summaries, explanations, flashcards and quizzes, and ask questions about them. The models run on the machine hosting the app. No API key is needed.

## Features

- **Source**: paste text, or import a PDF or recording. Check and edit the text, and choose which sections to study.
- **Summary**: the main points of each section, with key sentences quoted from the source.
- **Explain**: the main idea of each section, terms the source defines, and the sentences that say how and why.
- **Flashcards**: reveal answers, mark cards as known, and review only the ones you don't know.
- **Quiz**: multiple choice with scoring, a source quote for each answer, and retry.
- **Ask**: answers questions from your selected material, or says it can't find support for an answer.
- **Export**: a paginated PDF study pack with source references.
- **Sessions**: up to 10 at once, each with a JSON backup you can reopen later.

Text highlighted in yellow is always quoted from your source. Results are marked out of date when the source or settings change.

## Run it

You need Python 3.11 or newer. Audio import also needs [ffmpeg](https://ffmpeg.org/download.html) on your `PATH`.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS or Linux
pip install -r requirements.txt
streamlit run app.py
```

## Supported files

| Type | Formats | Limits |
| --- | --- | --- |
| Text | Pasted | 400,000 characters per session |
| PDF | Selectable text, not password-protected | 25 MB, 300 pages |
| Audio | WAV, MP3, M4A, OGG, FLAC | 50 MB, 60 minutes |

Scanned PDFs aren't supported, because the app doesn't read text from images. Pages without text are listed after import. Limits are set in `studybuddy/config.py`; also change `maxUploadSize` in `.streamlit/config.toml` if you raise one above 50 MB.

## Models

| | FLAN-T5-base | Whisper tiny |
| --- | --- | --- |
| Used for | All text features | Audio import |
| Download | About 950 MB, on first use | About 73 MB, on first use |

Each model loads once per server and is shared by all sessions, one request at a time. Measured on a Windows laptop limited to two CPU threads:

- Memory: about 1.4 GB with the language model, 1.6 GB with both.
- Loading the language model from disk: 10 to 45 seconds. The first run also downloads it.
- A three-section summary took 9 seconds, a five-question quiz 12 seconds, and a chat answer under 1 second. Time grows with the length of the source.

Optional environment variables:

| Variable | Default | Example |
| --- | --- | --- |
| `STUDY_BUDDY_MODEL` | `google/flan-t5-base` | `google/flan-t5-small` uses less memory but is less accurate |
| `STUDY_BUDDY_WHISPER` | `tiny` | `base` or `small` for better transcripts |
| `STUDY_BUDDY_DEVICE` | `cpu` | `cuda`, if PyTorch can use your GPU (not tested) |

## Accuracy

FLAN-T5-base is a small model, so check anything important against the original.

- **Long sources** are split into parts of up to 360 tokens at sentence and section boundaries. Every selected section is processed, and nothing is cut off. Results list the sections they were made from.
- **Flashcards and quizzes** take each answer from the source. The model writes the question, then has to find the same answer again. If it can't, a fill-in-the-blank sentence is used instead. A question can still be awkward or have more than one reasonable answer.
- **Summaries and main ideas** are dropped if they use numbers or too many words that aren't in the source. This doesn't catch every mistake: true words can be combined into a false statement.
- **Explanations** stay close to the source's wording. This model can't reliably rewrite text in simpler language.
- **Ask** works best with short factual questions. It doesn't remember earlier questions, and it sometimes declines a question the source does answer.
- **Transcripts** from Whisper tiny often mishear names and technical terms.
- The app is built for English.

## Privacy

- Files and text are processed on the machine running the app and aren't sent to any other service. If you use a hosted copy, that machine is the host's server.
- Sessions are kept in server memory for your browser tab. Refreshing, closing the tab or restarting the server clears them. There is no database.
- Audio is written to a temporary file for decoding, which is deleted whether or not decoding succeeds.
- Backups and PDFs are saved only when you download them. A backup contains your full source text.
- The app contacts Hugging Face and OpenAI's download server to fetch the models. Streamlit usage statistics are turned off.

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub.
2. In Community Cloud, create an app with `app.py` as the entry point and Python 3.12 or 3.13.
3. Deploy. `requirements.txt` installs the CPU build of PyTorch, and `packages.txt` installs ffmpeg.

Community Cloud allows [about 2.7 GB of memory](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app). Keep the default models there. Apps sleep after 12 hours without visits, and the models may have to download again afterwards.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| The language model couldn't be loaded | Check the internet connection and that 1 GB of disk space is free, then try again. |
| "Audio needs ffmpeg" | Install ffmpeg and restart the app. On Community Cloud, keep `packages.txt`. |
| "This looks like a scanned or image-only PDF" | Run it through an OCR tool, or paste the text. |
| Fewer cards or questions than requested | The source didn't have enough distinct facts. Add material or include more sections. |
| Community Cloud says the app is over its limits | Reboot it, or set `STUDY_BUDDY_MODEL` to `google/flan-t5-small`. |

## Development

```
pip install -r requirements-dev.txt
pytest              # fast tests with a scripted model
pytest -m model     # tests with the real language model
```

- `app.py`: entry point
- `studybuddy/extraction.py`: PDF, audio and text import
- `studybuddy/chunking.py`, `text.py`, `terms.py`: sections, sentences, chunks and key terms
- `studybuddy/models.py`: model loading and inference
- `studybuddy/generation.py`, `grounding.py`: study material and checks against the source
- `studybuddy/session.py`, `export_pdf.py`: sessions, backups and PDF export
- `studybuddy/ui/`: Streamlit views

The PDF font is DejaVu Sans; see `assets/fonts/LICENSE_DEJAVU`. PyMuPDF is licensed under the AGPL or a commercial licence, which matters if you distribute a closed-source version.
