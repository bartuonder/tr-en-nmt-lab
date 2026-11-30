"""Gradio demo that translates Turkish text with a CTranslate2 bundle.

The bundle is a local directory (``NMT_BUNDLE``) or a directory of a model repository
(``NMT_MODEL_REPO``, optionally ``NMT_MODEL``: ``student`` or ``teacher``).
"""

import os
from pathlib import Path

# No usage statistics leave the machine that runs the demo.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr

from nmt.serving import Translator

MAX_LINES = 16


def bundle_directory() -> Path:
    if local := os.environ.get("NMT_BUNDLE"):
        return Path(local)
    from huggingface_hub import snapshot_download

    name = os.environ.get("NMT_MODEL", "student")
    repository = os.environ["NMT_MODEL_REPO"]
    return Path(snapshot_download(repository, allow_patterns=[f"{name}/*"])) / name


def translate_text(translator: Translator, text: str) -> str:
    """Translate line by line; blank lines stay blank."""
    lines = text.splitlines()
    kept = [line for line in lines if line.strip()]
    if len(kept) > MAX_LINES:
        raise gr.Error(f"Please send at most {MAX_LINES} lines.")
    for line in kept:
        if problem := translator.problem(line):
            raise gr.Error(problem)
    # One line at a time, so that a translation never depends on the other lines.
    translated = iter([translator.translate([line])[0] for line in kept])
    return "\n".join(next(translated) if line.strip() else "" for line in lines)


def build_demo(translator: Translator) -> "gr.Interface":
    return gr.Interface(
        fn=lambda text: translate_text(translator, text),
        inputs=gr.Textbox(label="Turkish", lines=5, placeholder="Bir sonraki hafta..."),
        outputs=gr.Textbox(label="English", lines=5),
        title="Turkish to English translation",
        description=(
            f"A small research model (`{translator.info.model}`). Its translations are often "
            "wrong; do not rely on them."
        ),
        flagging_mode="never",
    )


if __name__ == "__main__":
    build_demo(Translator(bundle_directory())).launch()
