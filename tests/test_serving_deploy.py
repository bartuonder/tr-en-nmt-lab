import re
from pathlib import Path

import pytest
import yaml

from fastapi_app.app import Settings

ROOT = Path(__file__).parents[1]
DOCKERFILES = [ROOT / "Dockerfile", ROOT / "serving" / "triton_repo" / "Dockerfile"]


def compose() -> dict:
    return yaml.safe_load((ROOT / "serving" / "compose.yaml").read_text())


@pytest.mark.parametrize("path", DOCKERFILES, ids=lambda p: p.parent.name)
def test_base_images_are_pinned_by_digest(path: Path) -> None:
    lines = path.read_text().splitlines()
    bases = [line.split()[1] for line in lines if line.startswith("FROM ")]

    assert bases
    for base in bases:
        assert re.fullmatch(r"[^@]+:[^@]+@sha256:[0-9a-f]{64}", base), base


def test_images_take_the_uv_version_of_the_checks() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    version = re.search(r'version: "([\d.]+)"', workflow).group(1)

    assert f"ghcr.io/astral-sh/uv:{version}@" in (ROOT / "Dockerfile").read_text()


def test_the_mounted_bundles_do_not_hide_files_of_an_image() -> None:
    mounted = compose()["services"]["triton"]["volumes"][0].split(":")[-2]
    for path in DOCKERFILES:
        copied = [
            line.split()[-1] for line in path.read_text().splitlines() if line.startswith("COPY ")
        ]
        assert not any(target == mounted or target.startswith(f"{mounted}/") for target in copied)


def test_the_build_context_leaves_out_data_and_checkpoints() -> None:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    kept = [line[1:] for line in lines if line.startswith("!")]

    assert "*" in lines
    assert kept == ["pyproject.toml", "uv.lock", "src/", "serving/"]


def test_both_servers_load_the_same_bundle_read_only() -> None:
    services = compose()["services"]

    for name in ("fastapi", "triton"):
        service = services[name]
        assert service["environment"]["NMT_BUNDLE"] == "/models/${NMT_MODEL:-student}"
        assert service["volumes"] == ["${NMT_BUNDLES:-../runs/serving}:/models:ro"]
        assert service["profiles"] == [name]
        (device,) = service["deploy"]["resources"]["reservations"]["devices"]
        assert device["capabilities"] == ["gpu"]


def test_the_batching_defaults_of_compose_are_those_of_the_application() -> None:
    environment = compose()["services"]["fastapi"]["environment"]
    defaults = {
        key: re.search(r":-([^}]+)\}", value).group(1)
        for key, value in environment.items()
        if key != "NMT_BUNDLE"
    }

    assert Settings.from_env(defaults) == Settings()


def test_ports_are_reachable_from_this_machine_only() -> None:
    for service in compose()["services"].values():
        assert all(port.startswith("127.0.0.1:") for port in service["ports"])


def test_external_images_are_pinned() -> None:
    for service in compose()["services"].values():
        if "build" not in service:
            assert "@sha256:" in service["image"]


def test_prometheus_scrapes_both_servers_inside_the_network() -> None:
    config = yaml.safe_load((ROOT / "serving" / "prometheus.yml").read_text())
    services = compose()["services"]
    for job in config["scrape_configs"]:
        (target,) = job["static_configs"][0]["targets"]
        host, port = target.split(":")
        assert host == job["job_name"]
        assert any(entry.endswith(f":{port}") for entry in services[host]["ports"])
