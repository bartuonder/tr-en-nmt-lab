"""IWSLT14 German-English, a public benchmark used to validate the pipeline.

The split follows the preparation script of the fairseq examples; its Moses tokenization is
not applied, because SentencePiece works on raw text.
"""

import html
import re
import tarfile
from pathlib import Path

from nmt.cleaning import Pair
from nmt.wmt16 import Source

ARCHIVE = Source(
    "https://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz",
    "2c0e4d19e99384ffc7a395d6639297f98fd86a424b02a2ac1f52cd1ff85cf275",
)
TEST_SETS = ("TED.dev2010", "TEDX.dev2012", "TED.tst2010", "TED.tst2011", "TED.tst2012")
_SKIPPED_TAGS = ("<url>", "<talkid>", "<keywords>")


def read_splits(archive: Path, max_words: int) -> dict[str, list[Pair]]:
    """Return lowercased train, valid and test pairs. Only training pairs are filtered."""
    with tarfile.open(archive) as bundle:

        def text(name: str) -> str:
            handle = bundle.extractfile(f"de-en/{name}")
            if handle is None:
                raise ValueError(f"{archive}: {name} is not a file")
            return handle.read().decode("utf-8")

        # Each side is filtered on its own: the order of the metadata lines differs between the
        # two languages in some talks, while the remaining lines stay aligned.
        sides = [
            [
                _clean(line)
                for line in text(f"train.tags.de-en.{language}").split("\n")[:-1]
                if not line.startswith(_SKIPPED_TAGS)
            ]
            for language in ("de", "en")
        ]
        test = []
        for name in TEST_SETS:
            segments = [
                re.findall(r"<seg[^>]*>(.*?)</seg>", text(f"IWSLT14.{name}.de-en.{language}.xml"))
                for language in ("de", "en")
            ]
            test += [(_clean(de), _clean(en)) for de, en in zip(*segments, strict=True)]

    pairs = [
        (_clean(de), _clean(en))
        for de, en in zip(*sides, strict=True)
        if not de.startswith(_SKIPPED_TAGS)
    ]
    pairs = [
        pair for pair in pairs if all(pair) and max(len(side.split()) for side in pair) <= max_words
    ]
    return {
        "train": [pair for number, pair in enumerate(pairs, start=1) if number % 23],
        "valid": [pair for number, pair in enumerate(pairs, start=1) if number % 23 == 0],
        "test": test,
    }


def _clean(line: str) -> str:
    # Titles and descriptions keep their text; the curly apostrophe is unified as in fairseq.
    line = re.sub(r"</?(title|description)>", "", line)
    # Stray control characters such as U+0085 count as line breaks and would split a sentence.
    line = " ".join(line.splitlines())
    return html.unescape(line).replace("\u2019", "'").strip().lower()
