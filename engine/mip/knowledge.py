"""Versioned local evidence. No implicit promotion of model output."""
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

from .runtime import encode


@dataclass(frozen=True)
class Revision:
    number: int
    status: str
    value: dict
    provenance: dict


class Knowledge:
    """One DB per installation. Keys are scoped by work, kind and entity."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.execute("""
                    CREATE TABLE revisions (
                        work TEXT NOT NULL, kind TEXT NOT NULL, entity TEXT NOT NULL,
                        revision INTEGER NOT NULL, status TEXT NOT NULL,
                        payload TEXT NOT NULL, provenance TEXT NOT NULL,
                        created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (work, kind, entity, revision)
                    )
                """)
                db.execute("PRAGMA user_version=1")
            elif version != 1:
                raise ValueError(f"Unknown knowledge schema: {version}")

    def append(self, work, kind, entity, value, provenance, *, status="hypothesis",
               expected=None) -> int:
        """Check expected revision to prevent confirming stale data from the UI."""
        if not all(isinstance(s, str) and s.strip() for s in (work, kind, entity)):
            raise ValueError("Missing entity key")
        if not isinstance(value, dict) or not isinstance(provenance, dict) or not provenance.get("source"):
            raise ValueError("Missing evidence")
        if status in ("confirmed", "rejected"):
            if provenance["source"] != "user" or expected is None:
                raise ValueError("User decision and expected revision required")
        elif status not in ("hypothesis", "measured"):
            raise ValueError("Unknown evidence status")
        key = work, kind, entity
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute("""SELECT COALESCE(MAX(revision),0) FROM revisions
                                 WHERE work=? AND kind=? AND entity=?""", key).fetchone()[0]
            if expected is not None and last != expected:
                raise ValueError("Stale revision")
            db.execute("""INSERT INTO revisions
                          (work,kind,entity,revision,status,payload,provenance)
                          VALUES (?,?,?,?,?,?,?)""",
                       (*key, last + 1, status, encode(value), encode(provenance)))
            return last + 1

    def get(self, work, kind, entity, *, version=None, confirmed_only=False) -> Revision | None:
        query = """SELECT revision,status,payload,provenance FROM revisions
                   WHERE work=? AND kind=? AND entity=?"""
        args = [work, kind, entity]
        if version is not None:
            query += " AND revision=?"
            args.append(version)
        if confirmed_only:
            query += " AND status IN ('confirmed','rejected')"
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(query + " ORDER BY revision DESC LIMIT 1", args).fetchone()
        if row is None or (confirmed_only and row[1] == "rejected"):
            return None
        return Revision(row[0], row[1], json.loads(row[2]), json.loads(row[3]))

    def history(self,work,kind,entity):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("""SELECT revision,status,provenance,created_utc FROM revisions
                               WHERE work=? AND kind=? AND entity=? ORDER BY revision DESC""",
                            (work,kind,entity)).fetchall()
        return [dict(revision=n,status=status,provenance=json.loads(source),when=when)
                for n,status,source,when in rows]

    def latest(self,work,kind):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("""SELECT r.revision,r.status,r.payload,r.provenance FROM revisions r
                              JOIN (SELECT entity,MAX(revision) AS n FROM revisions
                                    WHERE work=? AND kind=? GROUP BY entity) latest
                              ON r.entity=latest.entity AND r.revision=latest.n
                              WHERE r.work=? AND r.kind=? ORDER BY r.created_utc DESC,r.entity""",
                            (work,kind,work,kind)).fetchall()
        return [Revision(n,status,json.loads(value),json.loads(source)) for n,status,value,source in rows]
