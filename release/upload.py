"""Prepare the model repository and the demo Space, and upload them only when asked to.

Without ``--execute`` nothing leaves the machine: the files are collected under ``--staging``
and listed. Uploading needs ``HF_TOKEN`` in the environment and a license in the model card.
Run from the repository root.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

from nmt.serving import INFO_FILE, read_info

ROOT = Path(__file__).resolve().parents[1]
# The modules the demo imports, none of which needs PyTorch.
SPACE_MODULES = ("__init__", "ct2_runtime", "files", "provenance", "serving", "tokenizer")
PLACEHOLDER = "OWNER/REPOSITORY"
NO_LICENSE = "unspecified"


def card_license(card: str) -> str:
    header = yaml.safe_load(card.split("---\n", 2)[1])
    return header.get("license_name") or header["license"]


def stage_model(card_path: Path, bundles: Path, models: list[str], repo: str, out: Path) -> Path:
    """Copy the card and the verified bundles into a new directory ``out``."""
    out.mkdir(parents=True)
    card = card_path.read_text(encoding="utf-8").replace(PLACEHOLDER, repo)
    (out / "README.md").write_text(card, encoding="utf-8")
    for name in models:
        info = read_info(bundles / name)
        (out / name).mkdir()
        for file in (*info.files, INFO_FILE):
            shutil.copyfile(bundles / name / file, out / name / file)
    return out


def stage_space(source: Path, out: Path) -> Path:
    out.mkdir(parents=True)
    for file in ("app.py", "README.md", "requirements.txt"):
        shutil.copyfile(source / "space" / file, out / file)
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    (out / "nmt").mkdir()
    for module in SPACE_MODULES:
        shutil.copyfile(ROOT / "src" / "nmt" / f"{module}.py", out / "nmt" / f"{module}.py")
    return out


def listing(directory: Path) -> list[str]:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    return [
        f"  {path.relative_to(directory)}  {path.stat().st_size / 1e6:.1f} MB" for path in files
    ]


def upload(folder: Path, repo: str, kind: str, private: bool, token: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    options = {"space_sdk": "gradio"} if kind == "space" else {}
    api.create_repo(repo, repo_type=kind, private=private, exist_ok=True, **options)
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type=kind)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-repo", required=True, help="for example name/tr-en-nmt")
    parser.add_argument("--space-repo", help="also prepare the demo Space under this name")
    parser.add_argument("--models", nargs="+", default=["student", "teacher"])
    parser.add_argument("--bundles", type=Path, default=Path("runs/serving"))
    parser.add_argument("--card", type=Path, default=ROOT / "release" / "model_card.md")
    parser.add_argument("--staging", type=Path, default=Path("runs/release"))
    parser.add_argument("--public", action="store_true", help="default: private repositories")
    parser.add_argument("--execute", action="store_true", help="upload; the default is a dry run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    license_name = card_license(args.card.read_text(encoding="utf-8"))
    if args.execute:
        if license_name == NO_LICENSE:
            print("not uploading: choose a license in docs/templates/model_card.md first")
            return 1
        if not token:
            print("not uploading: set HF_TOKEN in the environment")
            return 1
    if args.staging.exists():
        print(f"{args.staging} exists; move it away or give another --staging")
        return 1
    targets = [
        (
            "model",
            args.model_repo,
            stage_model(
                args.card, args.bundles, args.models, args.model_repo, args.staging / "model"
            ),
        )
    ]
    if args.space_repo:
        space = stage_space(ROOT / "release", args.staging / "space")
        targets.append(("space", args.space_repo, space))
    visibility = "public" if args.public else "private"
    for kind, repo, folder in targets:
        print(f"{kind} {repo} ({visibility}) from {folder}:")
        print("\n".join(listing(folder)))
    if not args.execute:
        note = " (no license chosen yet)" if license_name == NO_LICENSE else ""
        print(f"dry run: nothing was uploaded{note}")
        return 0
    for kind, repo, folder in targets:
        upload(folder, repo, kind, not args.public, token)
        print(f"uploaded {kind} {repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
