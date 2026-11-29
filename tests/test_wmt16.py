import io
import json
import tarfile
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nmt.cleaning import Pair
from nmt.files import read_lines, sha256_file, write_json
from nmt.wmt16 import (
    CHECKSUMS_BEGIN,
    CHECKSUMS_END,
    OFFICIAL_MEMBERS,
    OPUS_MEMBERS,
    DataConfig,
    Source,
    Sources,
    fetch,
    prepare_wmt16,
    update_readme,
)

TRAIN = [
    ("Bu bir ev.", "This is a house."),
    ("Bu bir ev.", "This is a house."),
    ("", "Empty source."),
    ("Evet", "No, it is certainly not"),
    ("İyi günler.", "Good day."),
]
VALID = [("Merhaba dünya.", "Hello world."), ("", "Kept although empty.")]
TEST = [("Tek", "far too many words here"), ("Tek", "far too many words here")]


def publish(path: Path) -> Source:
    return Source(path.as_uri(), sha256_file(path))


def parquet(path: Path, pairs: list[Pair]) -> Source:
    rows = [{"tr": tr, "en": en} for tr, en in pairs]
    pq.write_table(pa.table({"translation": rows}), path)
    return publish(path)


def official(path: Path, split: str, pairs: list[Pair]) -> Source:
    with tarfile.open(path, "w:gz") as archive:
        for side, member in enumerate(OFFICIAL_MEMBERS[split]):
            segments = "".join(f'<seg id="{i}">{p[side]}</seg>\n' for i, p in enumerate(pairs))
            content = f'<doc docid="d">\n{segments}</doc>\n'.encode()
            info = tarfile.TarInfo(member)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return publish(path)


def opus(path: Path, pairs: list[Pair]) -> Source:
    with zipfile.ZipFile(path, "w") as archive:
        for side, member in enumerate(OPUS_MEMBERS):
            archive.writestr(member, "".join(f"{p[side]}\n" for p in pairs))
    return publish(path)


def fake_sources(
    remote: Path,
    official_test: list[Pair] = TEST,
    opus_train: list[Pair] = TRAIN,
) -> Sources:
    remote.mkdir()
    splits = {"train": TRAIN, "valid": VALID, "test": TEST}
    return Sources(
        parquet={name: parquet(remote / f"{name}.parquet", p) for name, p in splits.items()},
        official={
            "valid": official(remote / "dev.tgz", "valid", VALID),
            "test": official(remote / "test.tgz", "test", official_test),
        },
        opus=opus(remote / "en-tr.zip", opus_train),
    )


@pytest.fixture
def config(tmp_path: Path) -> DataConfig:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{CHECKSUMS_BEGIN}\nstale\n{CHECKSUMS_END}\noutro\n")
    return DataConfig(
        raw_dir=str(tmp_path / "raw"),
        data_dir=str(tmp_path / "data"),
        stats_path=str(tmp_path / "stats.json"),
        readme_path=str(readme),
    )


def test_only_training_data_is_filtered(tmp_path: Path, config: DataConfig) -> None:
    stats = prepare_wmt16(config, fake_sources(tmp_path / "remote"))

    data = Path(config.data_dir)
    assert read_lines(data / "train.tr") == ["Bu bir ev.", "İyi günler."]
    assert read_lines(data / "train.en") == ["This is a house.", "Good day."]
    for split, pairs in (("valid", VALID), ("test", TEST)):
        assert read_lines(data / f"{split}.tr") == [tr for tr, _ in pairs]
        assert read_lines(data / f"{split}.en") == [en for _, en in pairs]
    train = stats["splits"]["train"]
    assert train["before"]["pairs"] == 5
    assert train["after"]["pairs"] == 2
    assert train["removed"] == {"empty": 1, "duplicate": 1, "length_ratio": 1, "too_long": 0}
    assert stats["splits"]["test"]["counts"]["pairs"] == 2


def test_statistics_record_provenance(tmp_path: Path, config: DataConfig) -> None:
    sources = fake_sources(tmp_path / "remote")

    stats = prepare_wmt16(config, sources)

    assert stats["sources"]["parquet_train"]["sha256"] == sources.parquet["train"].sha256
    assert stats["files"]["test.en"] == sha256_file(Path(config.data_dir) / "test.en")
    assert stats["verification"] == {
        "valid_test_identical_to_official": True,
        "train_pairs_equal_unique_opus_pairs": True,
        "opus_lines": 5,
        "opus_unique_pairs": 4,
    }
    assert stats["git_commit"]
    assert stats["train_overlap"] == {
        "source_in_valid": 0,
        "source_in_test": 0,
        "target_in_valid": 0,
        "target_in_test": 0,
    }


def test_a_test_set_unlike_the_official_one_is_rejected(tmp_path: Path, config: DataConfig) -> None:
    altered = [TEST[0], ("Tek", "changed")]

    with pytest.raises(ValueError, match=r"test\.en differs from the official"):
        prepare_wmt16(config, fake_sources(tmp_path / "remote", official_test=altered))

    assert not Path(config.data_dir).exists()


def test_training_data_unlike_opus_is_rejected(tmp_path: Path, config: DataConfig) -> None:
    sources = fake_sources(tmp_path / "remote", opus_train=TRAIN[:-1])

    with pytest.raises(ValueError, match="OPUS"):
        prepare_wmt16(config, sources)


def test_verification_can_be_skipped(tmp_path: Path, config: DataConfig) -> None:
    sources = fake_sources(tmp_path / "remote", official_test=TEST[:1])
    config.verify_sources = False

    stats = prepare_wmt16(config, sources)

    assert stats["verification"] is None
    assert set(stats["sources"]) == {"parquet_train", "parquet_valid", "parquet_test"}


def test_fetch_reuses_a_verified_download(tmp_path: Path) -> None:
    remote = tmp_path / "file.bin"
    remote.write_bytes(b"payload")
    source = publish(remote)
    first = fetch(source, tmp_path / "raw")
    remote.unlink()

    assert fetch(source, tmp_path / "raw") == first
    assert first.read_bytes() == b"payload"


def test_fetch_replaces_a_corrupted_download(tmp_path: Path) -> None:
    remote = tmp_path / "file.bin"
    remote.write_bytes(b"payload")
    source = publish(remote)
    path = fetch(source, tmp_path / "raw")
    path.write_bytes(b"corrupted")

    assert fetch(source, tmp_path / "raw").read_bytes() == b"payload"


def test_fetch_rejects_a_wrong_checksum(tmp_path: Path) -> None:
    remote = tmp_path / "file.bin"
    remote.write_bytes(b"payload")

    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch(Source(remote.as_uri(), "0" * 64), tmp_path / "raw")

    assert list((tmp_path / "raw").iterdir()) == []


def test_readme_checksum_block_is_replaced(tmp_path: Path, config: DataConfig) -> None:
    stats = prepare_wmt16(config, fake_sources(tmp_path / "remote"))
    write_json(Path(config.stats_path), stats)
    readme = Path(config.readme_path)

    update_readme(readme, json.loads(Path(config.stats_path).read_text()))
    once = readme.read_text()
    update_readme(readme, stats)

    assert readme.read_text() == once
    assert once.startswith("intro\n") and once.endswith("outro\n")
    assert "stale" not in once
    for checksum in [*stats["files"].values(), stats["sources"]["opus_train"]["sha256"]]:
        assert checksum in once


def test_readme_without_markers_is_rejected(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("no markers\n")

    with pytest.raises(ValueError, match="marker"):
        update_readme(readme, {"sources": {}, "files": {}})
