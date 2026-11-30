"""Check that the serving modes answer alike. Run from the repository root with
``PYTHONPATH=serving``.

Sentences sent one by one and in fixed requests form the same batches everywhere, so every
mode must give the offline output. With concurrent clients batches depend on timing; those
matches are counted only.
"""

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from loadtest.stack import image_id, running
from loadtest.targets import MODES, post, request_body, translations
from nmt.equivalence import sample_lines
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.provenance import git_commit
from nmt.serving import Translator

# These scenarios give every mode the same batches.
REQUIRED = ("one_by_one", "fixed_requests")


def chunks(lines: Sequence[str], size: int) -> list[list[str]]:
    return [list(lines[start : start + size]) for start in range(0, len(lines), size)]


def offline(translator: Translator, lines: Sequence[str], size: int) -> dict[str, list[str]]:
    """The expected answers: translations of the same batches without a server."""
    single = [translator.translate([line])[0] for line in lines]
    fixed = [text for chunk in chunks(lines, size) for text in translator.translate(chunk)]
    # Under concurrency there is no fixed batch; the one-by-one output is the reference.
    return {"one_by_one": single, "fixed_requests": fixed, "concurrent": single}


def ask(url: str, service: str, sentences: Sequence[str]) -> list[str]:
    return translations(service, post(url, request_body(service, sentences)))


def answers(url: str, service: str, lines: Sequence[str], size: int, clients: int) -> dict:
    one_by_one = [ask(url, service, [line])[0] for line in lines]
    fixed = [text for chunk in chunks(lines, size) for text in ask(url, service, chunk)]
    with ThreadPoolExecutor(clients) as pool:
        concurrent = list(pool.map(lambda line: ask(url, service, [line])[0], lines))
    return {"one_by_one": one_by_one, "fixed_requests": fixed, "concurrent": concurrent}


def identical(expected: Sequence[str], answered: Sequence[str]) -> int:
    return sum(a == b for a, b in zip(expected, answered, strict=True))


def check_mode(
    args: argparse.Namespace, bundles: Path, model: str, mode: str, lines: Sequence[str], expected
) -> dict[str, Any]:
    service = MODES[mode].service
    work = args.work / f"{bundles.name}--{model}--{mode}"
    with running(mode, model, work / "server.log", bundles) as base:
        url = base + MODES[mode].path
        answered = answers(url, service, lines, args.request_size, args.clients)
        image = image_id(service)
    for scenario, outputs in answered.items():
        write_lines(work / f"{scenario}.en", outputs)
    return {
        "mode": mode,
        "image_id": image,
        **{
            scenario: {
                "identical": identical(expected[scenario], outputs),
                "outputs_sha256": sha256_file(work / f"{scenario}.en"),
            }
            for scenario, outputs in answered.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", nargs="+", type=Path, default=[Path("runs/serving")])
    parser.add_argument("--models", nargs="+", default=["student", "teacher"])
    parser.add_argument("--source", type=Path, default=Path("data/wmt16_tr_en/valid.tr"))
    parser.add_argument("--sentences", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--request-size", type=int, default=16)
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--device", default="cuda", help="of the offline reference")
    parser.add_argument("--work", type=Path, default=Path("runs/loadtest/identity"))
    parser.add_argument("--out", type=Path, default=Path("results/m8/identity.json"))
    args = parser.parse_args()
    commit = git_commit()
    lines = sample_lines(read_lines(args.source), args.sentences, args.seed)
    checks = []
    for bundles in args.bundles:
        for model in args.models:
            if not (bundles / model).is_dir():
                continue
            translator = Translator(bundles / model, args.device)
            expected = offline(translator, lines, args.request_size)
            info = translator.info
            compute_type = translator.compute_type
            del translator
            modes = [check_mode(args, bundles, model, m, lines, expected) for m in MODES]
            checks.append(
                {
                    "model": model,
                    "served_model": info.model,
                    "compute_type": compute_type,
                    "modes": modes,
                }
            )
            for entry in modes:
                counts = ", ".join(
                    f"{s} {entry[s]['identical']}/{len(lines)}" for s in (*REQUIRED, "concurrent")
                )
                print(f"{model} {compute_type} {entry['mode']}: {counts}", flush=True)
    passed = all(
        entry[scenario]["identical"] == len(lines)
        for check in checks
        for entry in check["modes"]
        for scenario in REQUIRED
    )
    write_json(
        args.out,
        {
            "git_commit": commit,
            "source": str(args.source),
            "source_sha256": sha256_file(args.source),
            "sentences": len(lines),
            "seed": args.seed,
            "request_size": args.request_size,
            "clients": args.clients,
            "required_scenarios": list(REQUIRED),
            "required_passed": passed,
            "checks": checks,
        },
    )
    print(f"required scenarios identical everywhere: {passed} -> {args.out}", flush=True)
    return 0 if passed and checks else 1


if __name__ == "__main__":
    sys.exit(main())
