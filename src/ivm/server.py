"""Live demo: close airports on a map and watch recursive views update.

    uvicorn ivm.server:app --port 8321

The server holds one database with four maintained views over the OpenFlights
network. Every request is one transaction; responses carry only what changed.
"""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .database import Database
from .errors import IvmError

STATIC = Path(__file__).parent / "static"

VIEWS = {
    "reachable": """
        WITH RECURSIVE reach(code) AS (
          SELECT r.dst FROM route r JOIN hub h ON r.src = h.code
          UNION SELECT r.dst FROM reach JOIN route r ON r.src = reach.code
        ) SELECT code FROM reach""",
    "stranded": """
        SELECT a.country, COUNT(*) AS airports FROM airport a
        WHERE NOT EXISTS (SELECT 1 FROM reachable x WHERE x.code = a.code)
        GROUP BY a.country ORDER BY airports DESC, country LIMIT 8""",
    "busiest": """
        SELECT a.code, a.city, COUNT(DISTINCT r.dst) AS destinations
        FROM route r JOIN airport a ON a.code = r.src
        GROUP BY a.code, a.city ORDER BY destinations DESC, code LIMIT 8""",
    "airlines": """
        SELECT airline, COUNT(*) AS routes FROM route
        GROUP BY airline ORDER BY routes DESC, airline LIMIT 8""",
}


class Network:
    """The demo database plus the bookkeeping needed to reopen airports."""

    def __init__(self, airports: list[tuple], routes: list[tuple], hub: str):
        self.lock = threading.Lock()
        self.airports = {a[0]: a for a in airports}
        self.routes = routes
        self.closed: set[str] = set()
        self.hub = hub
        self.db = Database()
        self.db.execute("""
            CREATE TABLE airport (code VARCHAR PRIMARY KEY, name VARCHAR, city VARCHAR,
                                  country VARCHAR, lat DOUBLE, lon DOUBLE);
            CREATE TABLE route (airline VARCHAR NOT NULL, src VARCHAR NOT NULL,
                                dst VARCHAR NOT NULL);
            CREATE TABLE hub (code VARCHAR PRIMARY KEY)""")
        with self.db.transaction() as tx:
            tx.insert("airport", airports)
            tx.insert("route", routes)
            tx.insert("hub", [(hub,)])
        for name, sql in VIEWS.items():
            self.db.create_view(name, sql)

    def _open_routes(self) -> set[tuple]:
        return {r for r in self.routes if r[1] not in self.closed and r[2] not in self.closed}

    def toggle(self, code: str) -> dict:
        if code not in self.airports:
            raise HTTPException(404, f"unknown airport {code}")
        with self.lock:
            before = self._open_routes()
            self.closed ^= {code}
            after = self._open_routes()
            with self.db.transaction() as tx:
                tx.delete("route", before - after)
                tx.insert("route", after - before)
            return self.state(tx.result)

    def set_hub(self, code: str) -> dict:
        if code not in self.airports:
            raise HTTPException(404, f"unknown airport {code}")
        with self.lock:
            if code == self.hub:
                return self.state(None)
            with self.db.transaction() as tx:
                tx.delete("hub", [(self.hub,)])
                tx.insert("hub", [(code,)])
            self.hub = code
            return self.state(tx.result)

    def state(self, commit) -> dict:
        changes = commit.changes if commit else {}
        return {
            "hub": self.hub,
            "closed": sorted(self.closed),
            "routes": sum(self.db.tables["route"].rows.values()),
            "reachable_count": len(self.db.views["reachable"].rows),
            "reachable_delta": {r[0]: w for r, w in changes.get("reachable", {}).items()},
            "maintain_ms": round(commit.seconds * 1000, 3) if commit else None,
            "panels": {v: self.db.read(v) for v in ("stranded", "busiest", "airlines")},
        }


class Query(BaseModel):
    sql: str = Field(max_length=4000)


def create_app(network: Network | None = None) -> FastAPI:
    holder: dict[str, Network] = {"net": network} if network else {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if "net" not in holder:
            from . import flights  # downloads the dataset on first use

            holder["net"] = Network(*flights.rows(), hub="BOM")
        yield

    app = FastAPI(title="Incremental view engine demo", lifespan=lifespan)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/network")
    def everything() -> dict:
        net = holder["net"]
        with net.lock:
            return {
                "airports": [
                    {"code": a[0], "city": a[2], "country": a[3], "lat": a[4], "lon": a[5]}
                    for a in net.airports.values()
                ],
                "reachable": [r[0] for r in net.db.read("reachable")],
                "views": {n: " ".join(s.split()) for n, s in VIEWS.items()},
                **net.state(None),
            }

    @app.post("/api/airports/{code}/toggle")
    def toggle(code: str) -> dict:
        return holder["net"].toggle(code.upper())

    @app.post("/api/hub/{code}")
    def hub(code: str) -> dict:
        return holder["net"].set_hub(code.upper())

    @app.post("/api/recompute")
    def recompute() -> dict:
        """Evaluate all four views from scratch, for comparison, and check they agree."""
        net = holder["net"]
        with net.lock:
            start = time.perf_counter()
            agree = all(
                net.db.evaluate(net.db.views[n].sql)[1] == net.db.read(n) for n in VIEWS
            )
            return {"ms": round((time.perf_counter() - start) * 1000, 2), "agree": agree}

    @app.post("/api/query")
    def query(q: Query) -> dict:
        """Run one ad hoc SELECT over the current tables and views."""
        net = holder["net"]
        with net.lock:
            try:
                names, rows = net.db.evaluate(q.sql)
            except IvmError as e:
                raise HTTPException(400, str(e)) from None
            except Exception as e:  # noqa: BLE001 - sqlglot parse errors
                raise HTTPException(400, f"cannot parse: {str(e)[:200]}") from None
        return {"columns": names, "rows": rows[:200], "total": len(rows)}

    return app


app = create_app()
