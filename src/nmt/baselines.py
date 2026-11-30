"""Pretrained reference systems, used for inference only.

They were trained on far more data than this project and only give orientation.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nmt.files import read_lines, sha256_file, write_json
from nmt.provenance import git_commit
from nmt.study_eval import EvaluationPlan, score_split

Translate = Callable[[list[str]], list[str]]

BEAM_SIZE = 5
MAX_NEW_TOKENS = 256
BATCH_SIZE = 16


@dataclass(frozen=True)
class Reference:
    name: str
    model_id: str
    revision: str
    # SHA-256 of pytorch_model.bin at that revision.
    weights_sha256: str
    # As declared on the model page.
    license: str
    source_language: str | None = None
    target_language: str | None = None


REFERENCES = (
    Reference(
        "opus-mt-tr-en",
        "Helsinki-NLP/opus-mt-tr-en",
        "19c65427cc2af5f191337d4899e0348c4af25902",
        "e2b820f31c9348b0ae33d77ac23bd1686fa60a8afa0b9511bc7d9a35c125b534",
        "apache-2.0",
    ),
    Reference(
        "nllb-200-distilled-600M",
        "facebook/nllb-200-distilled-600M",
        "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
        "c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42",
        "cc-by-nc-4.0",
        "tur_Latn",
        "eng_Latn",
    ),
)


def load_translator(reference: Reference) -> Translate:
    """Load the pinned model. Needs the ``baselines`` dependency group."""
    # Imported here so that the rest of the project does not depend on this library.
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    weights = hf_hub_download(reference.model_id, "pytorch_model.bin", revision=reference.revision)
    if sha256_file(Path(weights)) != reference.weights_sha256:
        raise ValueError(f"{reference.model_id}: weights do not match the pinned checksum")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = {"revision": reference.revision}
    if reference.source_language:
        options["src_lang"] = reference.source_language
    tokenizer = AutoTokenizer.from_pretrained(reference.model_id, **options)
    # Otherwise the library may fetch converted weights from another, unpinned revision.
    model = AutoModelForSeq2SeqLM.from_pretrained(
        reference.model_id,
        revision=reference.revision,
        use_safetensors=False,
        dtype=torch.float32,
    )
    model = model.to(device).eval()
    generation: dict[str, Any] = {"num_beams": BEAM_SIZE, "max_new_tokens": MAX_NEW_TOKENS}
    if reference.target_language:
        generation["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids(
            reference.target_language
        )

    def translate(lines: list[str]) -> list[str]:
        order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
        outputs = [""] * len(lines)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            encoded = tokenizer([lines[i] for i in batch], return_tensors="pt", padding=True)
            with torch.inference_mode():
                generated = model.generate(**encoded.to(device), max_length=None, **generation)
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for index, text in zip(batch, decoded, strict=True):
                # One output per line: a line break inside it would shift the alignment.
                outputs[index] = " ".join(text.splitlines())
            print(f"{reference.name}: {start + len(batch)}/{len(lines)}", flush=True)
        return outputs

    return translate


def evaluate_reference(
    reference: Reference,
    load: Callable[[], Translate],
    plan: EvaluationPlan,
    runs_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    """Translate and score the validation and test sets, once per reference system."""
    results = results_dir / f"{reference.name}.json"
    if results.exists():
        return json.loads(results.read_text(encoding="utf-8"))
    commit = git_commit()
    translate = load()
    result: dict[str, Any] = {
        "git_commit": commit,
        **asdict(reference),
        "decode": {
            "beam_size": BEAM_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "length_penalty": "model default",
            "precision": "fp32",
        },
    }
    for split in ("valid", "test"):
        sources = read_lines(Path(getattr(plan, f"{split}_source")))
        output = runs_dir / reference.name / "eval" / f"{split}.hyp"
        result[split] = score_split(output, split, plan, translate(sources))
    write_json(results, result)
    return result
