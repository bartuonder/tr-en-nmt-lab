import io
import tarfile
from pathlib import Path

import pytest

from nmt.iwslt14 import TEST_SETS, read_splits


def add(archive: tarfile.TarFile, name: str, text: str) -> None:
    content = text.encode()
    info = tarfile.TarInfo(name)
    info.size = len(content)
    archive.addfile(info, io.BytesIO(content))


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    path = tmp_path / "de-en.tgz"
    body = [f"Satz {i}" for i in range(1, 47)]
    with tarfile.open(path, "w:gz") as bundle:
        for language in ("de", "en"):
            tags = ["<url>http://x</url>", "<keywords>a, b</keywords>", "<talkid>1</talkid>"]
            lines = [*tags, f"<title>Titel {language}</title>", *body, ""]
            text = "".join(f"{line}\n" for line in lines)
            add(bundle, f"de-en/train.tags.de-en.{language}", text)
            for name in TEST_SETS:
                segment = f'<doc>\n<seg id="1"> It\u2019s {name} &amp; {language} </seg>\n</doc>\n'
                add(bundle, f"de-en/IWSLT14.{name}.de-en.{language}.xml", segment)
    return path


def test_markup_is_removed_and_text_lowercased(archive: Path) -> None:
    splits = read_splits(archive, max_words=175)

    assert splits["train"][0] == ("titel de", "titel en")
    assert not any("<" in side for pairs in splits.values() for pair in pairs for side in pair)


def test_every_23rd_training_pair_is_held_out(archive: Path) -> None:
    splits = read_splits(archive, max_words=175)

    # 47 pairs: the title and 46 sentences.
    assert splits["valid"] == [("satz 22", "satz 22"), ("satz 45", "satz 45")]
    assert len(splits["train"]) == 45


def test_test_sets_are_concatenated_in_order(archive: Path) -> None:
    test = read_splits(archive, max_words=175)["test"]

    assert [source for source, _ in test] == [f"it's {name.lower()} & de" for name in TEST_SETS]
    assert test[0][1] == f"it's {TEST_SETS[0].lower()} & en"


def test_overlong_and_empty_training_pairs_are_dropped(archive: Path) -> None:
    splits = read_splits(archive, max_words=1)

    assert splits["train"] == []
    assert len(splits["test"]) == len(TEST_SETS)
