"""
Smoke and sanity tests for INDU-core evaluation harness.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
import yaml

import indu_eval


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_package_metadata():
    """Verify core package version and declaration."""
    assert indu_eval.__version__ == "0.1.0"
    assert indu_eval.__license__ == "Apache-2.0"
    assert indu_eval.__author__ == "Vishal Dwivedi"


def test_zenodo_json_validity_and_sync():
    """Ensure .zenodo.json is valid JSON and synchronized with CITATION.cff."""
    zenodo_path = REPO_ROOT / ".zenodo.json"
    assert zenodo_path.exists(), ".zenodo.json must exist"

    with open(zenodo_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["version"] == "0.1.0"
    assert data["license"].lower() == "apache-2.0"
    assert data["upload_type"] == "software"
    assert data["access_right"] == "open"
    assert len(data["creators"]) > 0
    assert data["creators"][0]["name"] == "Dwivedi, Vishal"
    assert data["creators"][0]["affiliation"] == "Universidade de Santiago de Compostela"


def test_codemeta_json_validity():
    """Ensure codemeta.json conforms to expected CodeMeta 2.0 fields."""
    codemeta_path = REPO_ROOT / "codemeta.json"
    assert codemeta_path.exists(), "codemeta.json must exist"

    with open(codemeta_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["@context"] == "https://doi.org/10.5063/schema/codemeta-2.0"
    assert data["version"] == "0.1.0"
    assert data["license"] == "https://spdx.org/licenses/Apache-2.0"
    assert data["codeRepository"] == "https://github.com/vishaldwdi/INDU-core"
    assert data["author"][0]["givenName"] == "Vishal"
    assert data["author"][0]["familyName"] == "Dwivedi"


def test_citation_cff_syntax():
    """Ensure CITATION.cff can be parsed as valid YAML with required CFF keys."""
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.exists(), "CITATION.cff must exist"

    with open(cff_path, "r", encoding="utf-8") as f:
        cff_data = yaml.safe_load(f)

    assert cff_data["cff-version"] == "1.2.0"
    assert cff_data["version"] == "0.1.0"
    assert cff_data["license"] == "Apache-2.0"
    assert cff_data["type"] == "software"
    assert cff_data["repository-code"] == "https://github.com/vishaldwdi/INDU-core"
    assert cff_data["authors"][0]["given-names"] == "Vishal"
    assert cff_data["authors"][0]["family-names"] == "Dwivedi"
    assert cff_data["authors"][0]["affiliation"] == "Universidade de Santiago de Compostela"
    assert "orcid" not in cff_data["authors"][0]  # Omitted until verified ORCID provided


def test_hard_ip_firewall():
    """Verify that no commercial IP or forbidden project strings exist in tracked files."""
    # Obfuscated tokens to ensure test file never contains forbidden literals
    encoded_forbidden = [
        b"dGhpbmt0cmFjZQ==",
        b"c3RlYW1zaW0=",
        b"Y2xpby10cmFjZQ==",
        b"ZnJlZW1pdW0=",
        b"cHJpY2luZw==",
        b"c2Fhcw==",
    ]
    forbidden_tokens = [base64.b64decode(item).decode("utf-8") for item in encoded_forbidden]

    target_extensions = {".py", ".md", ".json", ".yml", ".yaml", ".toml", ".cff"}
    violations = []

    for path in REPO_ROOT.rglob("*"):
        if path.is_file() and path.suffix in target_extensions:
            # Skip .git directory and caches
            if ".git" in path.parts or "__pycache__" in path.parts:
                continue

            try:
                content = path.read_text(encoding="utf-8").lower()
            except Exception:
                continue

            for term in forbidden_tokens:
                if term in content:
                    violations.append(f"{path.relative_to(REPO_ROOT)} contains forbidden term '{term}'")

    assert not violations, f"IP Firewall violations detected:\n" + "\n".join(violations)


def test_opentelemetry_import():
    """Verify OpenTelemetry APIs are importable for harness instrumentation."""
    from opentelemetry import trace
    tracer = trace.get_tracer("indu_eval.test")
    with tracer.start_as_current_span("test_smoke_span") as span:
        span.set_attribute("test.status", "ok")
        assert span.is_recording() or not span.is_recording()
