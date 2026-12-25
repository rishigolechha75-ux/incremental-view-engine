"""The command line and the demo server."""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ivm import flights
from ivm.cli import main
from ivm.server import Network, create_app

AIRPORTS = [
    (c, f"{c} airport", c.lower(), "X" if c < "C" else "Y", 0.0, 0.0) for c in ("A", "B", "C", "D")
]
# D is reachable only through C; B and C form a cycle.
ROUTES = [("z1", "A", "B"), ("z1", "B", "C"), ("z2", "C", "B"), ("z2", "C", "D")]


@pytest.fixture
def client():
    with TestClient(create_app(Network(AIRPORTS, ROUTES, "A"))) as c:
        yield c


def test_closing_an_airport_cuts_off_what_lies_behind_it(client):
    assert client.get("/api/network").json()["reachable"] == ["B", "C", "D"]
    s = client.post("/api/airports/b/toggle").json()
    assert s["reachable_delta"] == {"B": -1, "C": -1, "D": -1} and s["closed"] == ["B"]
    assert s["panels"]["stranded"] == [["X", 2], ["Y", 2]]
    assert client.post("/api/recompute").json()["agree"]
    s = client.post("/api/airports/B/toggle").json()
    assert s["reachable_count"] == 3 and s["routes"] == 4


def test_moving_the_hub(client):
    s = client.post("/api/hub/D").json()
    assert s["hub"] == "D" and s["reachable_count"] == 0
    assert client.post("/api/hub/nope").status_code == 404


def test_ad_hoc_query(client):
    r = client.post("/api/query", json={"sql": "SELECT COUNT(*) AS n FROM reachable"}).json()
    assert r == {"columns": ["n"], "rows": [[3]], "total": 1}
    for bad in ("SELECT nope FROM route", "SELEC", "DROP TABLE route"):
        assert client.post("/api/query", json={"sql": bad}).status_code == 400
    assert client.get("/").status_code == 200


def test_cli_runs_the_example(capsys):
    script = Path(__file__).parent.parent / "examples" / "reach.sql"
    assert main([str(script)]) == 0
    out = capsys.readouterr().out
    assert "committed in" in out and "-1  (A, 2)" in out


def test_cli_reports_errors(tmp_path, capsys):
    bad = tmp_path / "bad.sql"
    bad.write_text("SELECT x FROM nowhere;")
    assert main([str(bad)]) == 1
    assert "unknown table nowhere" in capsys.readouterr().err


def test_download_retries_then_gives_up(monkeypatch):
    calls = []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise OSError("network down")
        return io.BytesIO(b"data")

    monkeypatch.setattr(flights.time, "sleep", lambda _: None)
    monkeypatch.setattr(flights.urllib.request, "urlopen", flaky)
    assert flights._download("u") == b"data" and len(calls) == 3
    calls.clear()
    with pytest.raises(OSError):
        flights._download("u", attempts=2)
