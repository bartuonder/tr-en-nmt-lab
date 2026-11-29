"""Prepare IWSLT14 German-English and its tokenizer. Run from the repository root."""

import argparse
from pathlib import Path

from nmt.files import sha256_file, write_json, write_lines
from nmt.iwslt14 import ARCHIVE, read_splits
from nmt.provenance import git_commit
from nmt.tokenizer import TokenizerConfig, train_tokenizer
from nmt.wmt16 import fetch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/iwslt14"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/iwslt14_de_en"))
    parser.add_argument("--max-words", type=int, default=175)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--result", type=Path, default=Path("results/m3_iwslt14_data.json"))
    args = parser.parse_args()
    commit = git_commit()
    splits = read_splits(fetch(ARCHIVE, args.raw_dir), args.max_words)
    files = {}
    for split, pairs in splits.items():
        for side, language in enumerate(("de", "en")):
            path = args.data_dir / f"{split}.{language}"
            write_lines(path, [pair[side] for pair in pairs])
            files[path.name] = sha256_file(path)
        print(f"{split:<6}{len(pairs):>9,} pairs")
    tokenizer = TokenizerConfig(model_type="bpe", vocab_size=args.vocab_size)
    inputs = [args.data_dir / "train.de", args.data_dir / "train.en"]
    model = train_tokenizer(tokenizer, inputs, args.data_dir)
    write_json(
        args.result,
        {
            "git_commit": commit,
            "source": {"url": ARCHIVE.url, "sha256": ARCHIVE.sha256},
            "license_stated_in_archive": "Creative Commons BY-NC-ND 3.0 (TED)",
            "max_words": args.max_words,
            "lowercased": True,
            "pairs": {split: len(pairs) for split, pairs in splits.items()},
            "files": files,
            "tokenizer": {"name": tokenizer.name, "sha256": sha256_file(model)},
        },
    )


if __name__ == "__main__":
    main()
