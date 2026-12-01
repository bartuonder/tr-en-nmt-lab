import importlib.util
import json
import re
import shutil
import sys
import tomllib
import types
from pathlib import Path

import pytest
import yaml

from nmt.serving import Translator

ROOT = Path(__file__).parents[1]
CARD = ROOT / "release" / "model_card.md"
LINES = ["hükümet açıklama yaptı", "çok güzel bir şehir .", "üç gün"]


def load(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def upload() -> types.ModuleType:
    return load(ROOT / "release" / "upload.py", "release_upload")


@pytest.fixture
def bundles(bundle: Path, tmp_path: Path) -> Path:
    for name in ("student", "teacher"):
        shutil.copytree(bundle, tmp_path / "bundles" / name)
    return tmp_path / "bundles"


def arguments(bundles: Path, tmp_path: Path, *extra: str, card: Path = CARD) -> list[str]:
    values = ["--model-repo", "someone/model", "--space-repo", "someone/demo"]
    values += ["--bundles", str(bundles), "--card", str(card)]
    return [*values, "--staging", str(tmp_path / "staging"), *extra]


def unlicensed_card(tmp_path: Path) -> Path:
    path = tmp_path / "card.md"
    text = CARD.read_text(encoding="utf-8")
    chosen = "license: cc-by-sa-4.0\n"
    assert chosen in text
    unchosen = "license: other\nlicense_name: unspecified\n"
    path.write_text(text.replace(chosen, unchosen), encoding="utf-8")
    return path


def test_a_dry_run_stages_the_files_and_uploads_nothing(
    upload, bundles: Path, tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch
) -> None:
    monkeypatch.setattr(upload, "upload", lambda *a: pytest.fail("uploaded"))

    assert upload.main(arguments(bundles, tmp_path)) == 0

    model, space = tmp_path / "staging" / "model", tmp_path / "staging" / "space"
    assert 'snapshot_download("someone/model")' in (model / "README.md").read_text()
    for name in ("student", "teacher"):
        assert Translator(model / name, "cpu").translate(LINES)
    assert {path.name for path in (space / "nmt").iterdir()} == {
        f"{module}.py" for module in upload.SPACE_MODULES
    }
    output = capsys.readouterr().out
    assert "dry run: nothing was uploaded\n" in output
    assert "student/model.bin" in output and "(private)" in output


def test_the_staged_demo_imports_only_what_it_ships(upload, bundles: Path, tmp_path: Path) -> None:
    upload.main(arguments(bundles, tmp_path))
    space = tmp_path / "staging" / "space"
    shipped = {path.stem for path in (space / "nmt").glob("*.py")}

    for path in (space / "nmt").glob("*.py"):
        for module in re.findall(r"^from nmt\.(\w+) import", path.read_text(), re.M):
            assert module in shipped, f"{path.name} needs {module}"


@pytest.mark.parametrize(
    ("licensed", "token", "reason"),
    [(False, "t", "choose a license"), (True, "", "HF_TOKEN")],
)
def test_uploading_needs_a_license_and_a_token(
    upload, bundles: Path, tmp_path: Path, monkeypatch, capsys, licensed, token, reason
) -> None:
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(upload, "upload", lambda *a: pytest.fail("uploaded"))
    card = CARD if licensed else unlicensed_card(tmp_path)

    assert upload.main(arguments(bundles, tmp_path, "--execute", card=card)) == 1

    assert reason in capsys.readouterr().out
    assert not (tmp_path / "staging").exists()


def test_execute_uploads_privately_unless_told_otherwise(
    upload, bundles: Path, tmp_path: Path, monkeypatch
) -> None:
    calls = []
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    monkeypatch.setattr(upload, "upload", lambda *a: calls.append(a))

    assert upload.main(arguments(bundles, tmp_path, "--execute")) == 0

    assert [(repo, kind, private) for _, repo, kind, private, _ in calls] == [
        ("someone/model", "model", True),
        ("someone/demo", "space", True),
    ]
    for path in (tmp_path / "staging").rglob("*"):
        assert not path.is_file() or b"secret-token" not in path.read_bytes()


def test_an_existing_staging_directory_is_left_alone(
    upload, bundles: Path, tmp_path: Path, capsys
) -> None:
    (tmp_path / "staging").mkdir()

    assert upload.main(arguments(bundles, tmp_path)) == 1
    assert "exists" in capsys.readouterr().out


def test_the_loading_example_of_the_card_translates_like_the_servers(
    bundle: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    (code,) = re.findall(r"```python\n(.*?)```", CARD.read_text(), re.DOTALL)
    shutil.copytree(bundle, tmp_path / "repo" / "student")
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda repository: str(tmp_path / "repo")
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    code = code.replace('["Merhaba dünya."]', json.dumps(LINES, ensure_ascii=False))
    namespace: dict = {}

    exec(code.replace('device="auto"', 'device="cpu"'), namespace)

    assert namespace["translations"] == Translator(bundle, "cpu").translate(LINES)


def test_a_dry_run_notes_a_missing_license(
    upload, bundles: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    upload.main(arguments(bundles, tmp_path, card=unlicensed_card(tmp_path)))

    assert "(no license chosen yet)" in capsys.readouterr().out


def test_the_code_and_the_model_files_state_their_licenses(
    upload, bundles: Path, tmp_path: Path
) -> None:
    upload.main(arguments(bundles, tmp_path))
    space = tmp_path / "staging" / "space"
    notice = (ROOT / "LICENSE").read_text(encoding="utf-8")

    assert notice.startswith("MIT License")
    assert (space / "LICENSE").read_text(encoding="utf-8") == notice
    header = (space / "README.md").read_text(encoding="utf-8").split("---\n")[1]
    assert yaml.safe_load(header)["license"] == "mit"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "[MIT license](LICENSE)" in readme and "CC BY-SA 4.0" in readme


def test_the_card_states_its_license_and_its_metadata_parses() -> None:
    header = yaml.safe_load(CARD.read_text(encoding="utf-8").split("---\n", 2)[1])

    assert header["license"] == "cc-by-sa-4.0" and "license_name" not in header
    assert header["language"] == ["tr", "en"]
    metrics = header["model-index"][0]["results"][0]["metrics"]
    assert [entry["type"] for entry in metrics] == ["bleu", "chrf"]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    gradio = types.ModuleType("gradio")
    gradio.Error = ValueError
    monkeypatch.setitem(sys.modules, "gradio", gradio)
    return load(ROOT / "release" / "space" / "app.py", "space_app")


def test_the_demo_translates_each_line_and_keeps_blank_ones(app, bundle: Path) -> None:
    translator = Translator(bundle, "cpu")

    result = app.translate_text(translator, "üç gün\n\nçok güzel bir şehir .")

    expected = [translator.translate([line])[0] for line in ("üç gün", "çok güzel bir şehir .")]
    assert result == f"{expected[0]}\n\n{expected[1]}"
    assert app.translate_text(translator, "  \n") == ""


@pytest.mark.parametrize("text", ["gün\n" * 17, "gün " * 80])
def test_the_demo_refuses_too_much_input(app, bundle: Path, text: str) -> None:
    with pytest.raises(ValueError, match=r"at most|more than"):
        app.translate_text(Translator(bundle, "cpu"), text)


def test_the_demo_uses_a_local_bundle_when_given(app, monkeypatch) -> None:
    monkeypatch.setenv("NMT_BUNDLE", "/models/student")

    assert app.bundle_directory() == Path("/models/student")


def test_the_demo_has_the_locked_versions() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked: dict[str, set[str]] = {}
    for package in lock["package"]:
        locked.setdefault(package["name"], set()).add(package["version"])
    lines = (ROOT / "release" / "space" / "requirements.txt").read_text().splitlines()
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    header = (ROOT / "release" / "space" / "README.md").read_text().split("---\n")[1]

    for name, version in pins.items():
        assert version in locked[name], name
    assert yaml.safe_load(header)["sdk_version"] in locked["gradio"]
