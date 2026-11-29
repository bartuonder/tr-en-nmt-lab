"""WMT16 Turkish-English: pinned sources, verification and plain-text preparation."""

import re
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from nmt.cleaning import CleaningConfig, Pair, clean_pairs, count_pairs
from nmt.files import atomic_path, sha256_file, write_lines
from nmt.provenance import git_commit

LANGUAGES = ("tr", "en")
CHECKSUMS_BEGIN = "<!-- checksums:begin -->"
CHECKSUMS_END = "<!-- checksums:end -->"


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Sources:
    parquet: dict[str, Source]
    official: dict[str, Source]
    opus: Source


_HF_REVISION = "41d8a4013aa1489f28fea60ec0932af246086482"
_HF = f"https://huggingface.co/datasets/wmt/wmt16/resolve/{_HF_REVISION}/tr-en"
_WMT = "https://data.statmt.org/wmt16/translation-task"

PINNED = Sources(
    parquet={
        "train": Source(
            f"{_HF}/train-00000-of-00001.parquet",
            "0195fe43ea5ed06b7d243112459a021f33780351543d853b0d6420ab19759def",
        ),
        "valid": Source(
            f"{_HF}/validation-00000-of-00001.parquet",
            "76f7f6c9b43d09ee013ee9494009d0cd1835d773a258bc847c22f3d3ee29fa31",
        ),
        "test": Source(
            f"{_HF}/test-00000-of-00001.parquet",
            "5c2226d153ed115b81901eb32396a2b8b2c1b5f6f99035e4b1fb9e4a28c81f9f",
        ),
    },
    official={
        "valid": Source(
            f"{_WMT}/dev.tgz", "f921715925628a29d624f510ca484fc259021c0ae942808af55d76e33fad47e2"
        ),
        "test": Source(
            f"{_WMT}/test.tgz", "fd10618635ec3d08f4dbdeebc9ea11d623969daff1f712a45351a934d035036a"
        ),
    },
    opus=Source(
        "https://object.pouta.csc.fi/OPUS-SETIMES/v2/moses/en-tr.txt.zip",
        "b6529d83083b309cb0cca766a0e21eb40eab3745b5b8596dca2d0f0cf8c76bff",
    ),
)

# (Turkish source, English reference) inside the official archives and the OPUS package.
OFFICIAL_MEMBERS = {
    "valid": ("dev/newsdev2016-tren-src.tr.sgm", "dev/newsdev2016-tren-ref.en.sgm"),
    "test": ("test/newstest2016-tren-src.tr.sgm", "test/newstest2016-tren-ref.en.sgm"),
}
OPUS_MEMBERS = ("SETIMES.en-tr.tr", "SETIMES.en-tr.en")


@dataclass
class DataConfig:
    raw_dir: str = "data/raw/wmt16_tr_en"
    data_dir: str = "data/wmt16_tr_en"
    stats_path: str = "results/data_stats.json"
    readme_path: str = "data/README.md"
    verify_sources: bool = True
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)


def fetch(source: Source, directory: Path) -> Path:
    """Download ``source`` into ``directory`` unless a copy with its checksum is there."""
    path = directory / source.filename
    if path.exists() and sha256_file(path) == source.sha256:
        return path
    request = urllib.request.Request(source.url, headers={"User-Agent": "data-prep-client"})
    with atomic_path(path) as temporary:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256_file(temporary)
        if actual != source.sha256:
            raise ValueError(
                f"checksum mismatch for {source.url}: expected {source.sha256}, got {actual}"
            )
    return path


def prepare_wmt16(config: DataConfig, sources: Sources = PINNED) -> dict[str, Any]:
    """Write aligned text files for every split and return their statistics."""
    # Read before writing anything, so outputs cannot affect the recorded state.
    commit = git_commit()
    raw_dir, data_dir = Path(config.raw_dir), Path(config.data_dir)
    splits = {
        name: _read_parquet_pairs(fetch(source, raw_dir))
        for name, source in sources.parquet.items()
    }
    used = {f"parquet_{name}": source for name, source in sources.parquet.items()}
    verification = None
    if config.verify_sources:
        verification = _verify(splits, sources, raw_dir)
        used |= {f"official_{name}": source for name, source in sources.official.items()}
        used["opus_train"] = sources.opus

    train, removed = clean_pairs(splits["train"], config.cleaning)
    split_stats: dict[str, Any] = {
        "train": {
            "before": count_pairs(splits["train"]),
            "after": count_pairs(train),
            "removed": removed,
        }
    }
    prepared = {"train": train, "valid": splits["valid"], "test": splits["test"]}
    files = {}
    for name, pairs in prepared.items():
        if name != "train":
            split_stats[name] = {"counts": count_pairs(pairs)}
        for side, language in enumerate(LANGUAGES):
            path = data_dir / f"{name}.{language}"
            write_lines(path, [pair[side] for pair in pairs])
            files[path.name] = sha256_file(path)

    return {
        "git_commit": commit,
        "config": asdict(config),
        "sources": {name: asdict(source) for name, source in used.items()},
        "verification": verification,
        "splits": split_stats,
        "train_overlap": _overlap(train, prepared),
        "files": files,
    }


def update_readme(path: Path, stats: dict[str, Any]) -> None:
    """Rewrite the checksum table between the markers of the data README."""
    text = path.read_text(encoding="utf-8")
    head, begin, rest = text.partition(CHECKSUMS_BEGIN)
    _, end, tail = rest.partition(CHECKSUMS_END)
    if not begin or not end:
        raise ValueError(f"{path}: checksum markers not found")
    rows = [
        (f"`{Source(**used).filename}` (source)", used["sha256"])
        for used in stats["sources"].values()
    ]
    rows += [(f"`{name}` (prepared)", checksum) for name, checksum in stats["files"].items()]
    table = "\n".join(
        ["| File | SHA-256 |", "|---|---|", *(f"| {name} | `{value}` |" for name, value in rows)]
    )
    with atomic_path(path) as temporary:
        temporary.write_text(f"{head}{begin}\n{table}\n{end}{tail}", encoding="utf-8")


def _read_parquet_pairs(path: Path) -> list[Pair]:
    rows = pq.read_table(path, columns=["translation"]).column("translation").to_pylist()
    return [(row["tr"], row["en"]) for row in rows]


def _read_sgm_segments(archive: Path, member: str) -> list[str]:
    with tarfile.open(archive) as bundle:
        handle = bundle.extractfile(member)
        if handle is None:
            raise ValueError(f"{archive}: {member} is not a file")
        text = handle.read().decode("utf-8")
    return re.findall(r"<seg[^>]*>(.*?)</seg>", text, flags=re.DOTALL)


def _verify(splits: dict[str, list[Pair]], sources: Sources, raw_dir: Path) -> dict[str, Any]:
    for name, source in sources.official.items():
        archive = fetch(source, raw_dir)
        for side, (language, member) in enumerate(
            zip(LANGUAGES, OFFICIAL_MEMBERS[name], strict=True)
        ):
            lines = [pair[side] for pair in splits[name]]
            if lines != _read_sgm_segments(archive, member):
                raise ValueError(f"{name}.{language} differs from the official {member}")

    with zipfile.ZipFile(fetch(sources.opus, raw_dir)) as bundle:
        sides = [bundle.read(m).decode("utf-8").split("\n")[:-1] for m in OPUS_MEMBERS]
    opus = [(tr.strip(), en.strip()) for tr, en in zip(*sides, strict=True)]
    unique = set(opus)
    train = {(tr.strip(), en.strip()) for tr, en in splits["train"]}
    if train != unique:
        raise ValueError(
            f"training pairs differ from OPUS SETIMES: {len(train - unique)} not in OPUS, "
            f"{len(unique - train)} missing from the training data"
        )
    return {
        "valid_test_identical_to_official": True,
        "train_pairs_equal_unique_opus_pairs": True,
        "opus_lines": len(opus),
        "opus_unique_pairs": len(unique),
    }


def _overlap(train: list[Pair], prepared: dict[str, list[Pair]]) -> dict[str, int]:
    """Count training pairs whose source or target also occurs in an evaluation split."""
    counts = {}
    for side, label in enumerate(("source", "target")):
        for name in ("valid", "test"):
            held_out = {pair[side].strip() for pair in prepared[name]} - {""}
            counts[f"{label}_in_{name}"] = sum(pair[side] in held_out for pair in train)
    return counts
