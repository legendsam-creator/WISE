"""Persistent, provenance-preserving experience memory for WISE shared learning."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


STORE_SCHEMA_VERSION = 1
EXPERIENCE_SCHEMA = "WISE.LearningExperience.v1"
_SPLITS = frozenset({"train", "dev", "test"})


def canonical_json(value: Any) -> str:
    """Return deterministic JSON and reject non-JSON or non-finite values."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    )


def stable_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _nonempty(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class LearningEvidence:
    evidence_id: str
    kind: str
    source: str
    source_ref: str
    confidence: float | None = None

    def __post_init__(self) -> None:
        for field in ("evidence_id", "kind", "source", "source_ref"):
            object.__setattr__(self, field, _nonempty(getattr(self, field), field))
        if self.confidence is not None:
            value = float(self.confidence)
            if not 0.0 <= value <= 1.0:
                raise ValueError("evidence confidence must be between 0 and 1")


@dataclass(frozen=True)
class LearningExperience:
    """One objective-specific example tied to a source document and evidence."""

    example_id: str
    objective: str
    inputs: Mapping[str, Any]
    target: Any
    source: str
    source_ref: str
    document_id: str
    split: str
    evidence: tuple[LearningEvidence, ...]
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for field in (
            "example_id", "objective", "source", "source_ref", "document_id",
        ):
            object.__setattr__(self, field, _nonempty(getattr(self, field), field))
        if self.split not in _SPLITS:
            raise ValueError("split must be train, dev, or test")
        if not isinstance(self.inputs, Mapping):
            raise ValueError("inputs must be a JSON object")
        if not self.evidence:
            raise ValueError("every learning experience needs source evidence")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence IDs must be unique within an experience")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "inputs", dict(self.inputs))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        # Validate serializability at the boundary, before a write is attempted.
        canonical_json(dict(self.inputs))
        canonical_json(self.target)
        canonical_json(dict(self.metadata or {}))


@dataclass(frozen=True)
class StoredRun:
    run_id: str
    objective: str
    adapter_name: str
    training_experience_ids: tuple[str, ...]
    training_document_keys: tuple[str, ...]
    model_fingerprint: str
    status: str
    validation: Mapping[str, Any] | None = None


class LearningStore:
    """SQLite store with document-level split isolation and an append-only audit log.

    The store persists the evidence and training examples used by a model.
    Built-in learners can therefore be deterministically reconstructed instead
    of depending on an untracked in-memory model object.
    """

    def __init__(self, path: str | Path = "wise-learning.sqlite3") -> None:
        raw_path = str(path)
        self.path = ":memory:" if raw_path == ":memory:" else str(Path(raw_path).expanduser().resolve())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path, timeout=10.0, isolation_level=None, check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 10000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = FULL")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS store_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS learning_documents (
                    source TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    split TEXT NOT NULL CHECK (split IN ('train','dev','test')),
                    PRIMARY KEY (source, document_id)
                );
                CREATE TABLE IF NOT EXISTS learning_experiences (
                    example_id TEXT PRIMARY KEY,
                    objective TEXT NOT NULL,
                    source TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    split TEXT NOT NULL CHECK (split IN ('train','dev','test')),
                    inputs_json TEXT NOT NULL,
                    target_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    UNIQUE (objective, source, source_ref),
                    FOREIGN KEY (source, document_id)
                        REFERENCES learning_documents(source, document_id)
                );
                CREATE INDEX IF NOT EXISTS idx_experiences_objective_split
                    ON learning_experiences(objective, split);
                CREATE INDEX IF NOT EXISTS idx_experiences_document
                    ON learning_experiences(source, document_id);
                CREATE TABLE IF NOT EXISTS learning_runs (
                    run_id TEXT PRIMARY KEY,
                    objective TEXT NOT NULL,
                    adapter_name TEXT NOT NULL,
                    training_ids_json TEXT NOT NULL,
                    training_documents_json TEXT NOT NULL,
                    model_fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('fitted','validated','rejected','promoted')
                    ),
                    validation_json TEXT,
                    created_ns INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_objective_adapter
                    ON learning_runs(objective, adapter_name, created_ns);
                CREATE TABLE IF NOT EXISTS learning_validations (
                    run_id TEXT PRIMARY KEY,
                    accepted INTEGER NOT NULL CHECK (accepted IN (0,1)),
                    metrics_json TEXT NOT NULL,
                    evaluation_ids_json TEXT NOT NULL,
                    evaluation_documents_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_ns INTEGER NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES learning_runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS learning_promotions (
                    promotion_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL UNIQUE,
                    objective TEXT NOT NULL,
                    adapter_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    created_ns INTEGER NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES learning_runs(run_id),
                    UNIQUE (objective, adapter_name, version)
                );
                CREATE TABLE IF NOT EXISTS learning_test_evaluations (
                    promotion_id TEXT PRIMARY KEY,
                    metrics_json TEXT NOT NULL,
                    evaluation_ids_json TEXT NOT NULL,
                    evaluation_documents_json TEXT NOT NULL,
                    created_ns INTEGER NOT NULL,
                    FOREIGN KEY (promotion_id) REFERENCES learning_promotions(promotion_id)
                );
                CREATE TABLE IF NOT EXISTS learning_audit (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_kind TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_ns INTEGER NOT NULL
                );
                """
            )
            row = self._conn.execute(
                "SELECT value FROM store_metadata WHERE key='schema_version'"
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO store_metadata(key,value) VALUES('schema_version',?)",
                    (str(STORE_SCHEMA_VERSION),),
                )
            elif int(row["value"]) != STORE_SCHEMA_VERSION:
                raise RuntimeError(
                    f"unsupported learning-store schema {row['value']}; "
                    f"expected {STORE_SCHEMA_VERSION}"
                )

    def _transaction(self):
        class Transaction:
            def __init__(self, store: "LearningStore") -> None:
                self.store = store

            def __enter__(self):
                self.store._lock.acquire()
                self.store._conn.execute("BEGIN IMMEDIATE")
                return self.store._conn

            def __exit__(self, exc_type, exc, tb):
                try:
                    self.store._conn.execute(
                        "ROLLBACK" if exc_type else "COMMIT"
                    )
                finally:
                    self.store._lock.release()
                return False
        return Transaction(self)

    def _audit(
        self, connection: sqlite3.Connection, kind: str, entity_id: str,
        payload: Mapping[str, Any],
    ) -> None:
        connection.execute(
            "INSERT INTO learning_audit(event_kind,entity_id,payload_json,created_ns) "
            "VALUES(?,?,?,?)",
            (kind, entity_id, canonical_json(dict(payload)), time.time_ns()),
        )

    @staticmethod
    def _experience_payload(experience: LearningExperience) -> dict[str, Any]:
        return {
            "schema": EXPERIENCE_SCHEMA,
            "example_id": experience.example_id,
            "objective": experience.objective,
            "inputs": dict(experience.inputs),
            "target": experience.target,
            "source": experience.source,
            "source_ref": experience.source_ref,
            "document_id": experience.document_id,
            "split": experience.split,
            "evidence": [asdict(item) for item in experience.evidence],
            "metadata": dict(experience.metadata or {}),
        }

    def _add_experience_in_transaction(
        self, conn: sqlite3.Connection, experience: LearningExperience,
    ) -> bool:
        payload = self._experience_payload(experience)
        digest = stable_digest(payload)
        evidence_json = canonical_json(payload["evidence"])
        existing = conn.execute(
            "SELECT payload_digest FROM learning_experiences WHERE example_id=?",
            (experience.example_id,),
        ).fetchone()
        if existing is not None:
            if existing["payload_digest"] == digest:
                return False
            raise ValueError("example_id already exists with different content")

        document = conn.execute(
            "SELECT split FROM learning_documents WHERE source=? AND document_id=?",
            (experience.source, experience.document_id),
        ).fetchone()
        if document is None:
            conn.execute(
                "INSERT INTO learning_documents(source,document_id,split) VALUES(?,?,?)",
                (experience.source, experience.document_id, experience.split),
            )
        elif document["split"] != experience.split:
            raise ValueError(
                "document split conflict: one source document cannot appear "
                "in more than one of train/dev/test"
            )

        duplicate = conn.execute(
            "SELECT example_id FROM learning_experiences "
            "WHERE objective=? AND source=? AND source_ref=?",
            (experience.objective, experience.source, experience.source_ref),
        ).fetchone()
        if duplicate is not None:
            raise ValueError(
                "source_ref already belongs to another experience for this objective"
            )

        conn.execute(
            """
            INSERT INTO learning_experiences(
                example_id,objective,source,source_ref,document_id,split,
                inputs_json,target_json,evidence_json,metadata_json,payload_digest
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                experience.example_id, experience.objective, experience.source,
                experience.source_ref, experience.document_id, experience.split,
                canonical_json(dict(experience.inputs)),
                canonical_json(experience.target), evidence_json,
                canonical_json(dict(experience.metadata or {})), digest,
            ),
        )
        self._audit(
            conn, "experience_added", experience.example_id,
            {"objective": experience.objective, "split": experience.split,
             "source": experience.source, "document_id": experience.document_id,
             "evidence_count": len(experience.evidence)},
        )
        return True

    def add_experience(self, experience: LearningExperience) -> bool:
        """Insert one example; return False for an identical idempotent replay."""
        with self._transaction() as conn:
            return self._add_experience_in_transaction(conn, experience)

    def add_many(self, experiences: Iterable[LearningExperience]) -> dict[str, int]:
        """Insert a corpus batch in one transaction instead of fsyncing per row."""
        inserted = replayed = 0
        with self._transaction() as conn:
            for experience in experiences:
                if self._add_experience_in_transaction(conn, experience):
                    inserted += 1
                else:
                    replayed += 1
        return {"inserted": inserted, "identical_replays": replayed}

    @staticmethod
    def _row_to_experience(row: sqlite3.Row) -> LearningExperience:
        return LearningExperience(
            example_id=row["example_id"],
            objective=row["objective"],
            inputs=json.loads(row["inputs_json"]),
            target=json.loads(row["target_json"]),
            source=row["source"],
            source_ref=row["source_ref"],
            document_id=row["document_id"],
            split=row["split"],
            evidence=tuple(
                LearningEvidence(**item) for item in json.loads(row["evidence_json"])
            ),
            metadata=json.loads(row["metadata_json"]),
        )

    def experiences(
        self, objective: str, split: str | None = None,
    ) -> tuple[LearningExperience, ...]:
        objective = _nonempty(objective, "objective")
        if split is not None and split not in _SPLITS:
            raise ValueError("split must be train, dev, test, or None")
        with self._lock:
            if split is None:
                rows = self._conn.execute(
                    "SELECT * FROM learning_experiences WHERE objective=? "
                    "ORDER BY example_id", (objective,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM learning_experiences WHERE objective=? AND split=? "
                    "ORDER BY example_id", (objective, split),
                ).fetchall()
        return tuple(self._row_to_experience(row) for row in rows)

    def training_experiences_by_id(
        self, example_ids: Iterable[str], objective: str,
    ) -> tuple[LearningExperience, ...]:
        ids = tuple(example_ids)
        if not ids:
            raise ValueError("at least one training example ID is required")
        if len(ids) != len(set(ids)):
            raise ValueError("training example IDs must be unique")
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM learning_experiences WHERE example_id IN ({placeholders})",
                ids,
            ).fetchall()
        by_id = {row["example_id"]: row for row in rows}
        if set(by_id) != set(ids):
            raise ValueError("one or more stored training examples are missing")
        ordered = tuple(self._row_to_experience(by_id[item]) for item in ids)
        if any(item.objective != objective or item.split != "train" for item in ordered):
            raise ValueError("training reconstruction may use only train examples of its objective")
        return ordered

    def training_document_keys_by_id(
        self, example_ids: Iterable[str], objective: str, *,
        query_batch_size: int = 800,
    ) -> tuple[str, ...]:
        """Validate training IDs and return document keys without decoding rows.

        Run registration needs only objective/split/source/document metadata.
        Loading every JSON feature and evidence payload again after fitting
        duplicates the largest corpus allocation, so this query projects only
        the required columns and works in bounded batches.
        """
        ids = tuple(example_ids)
        objective = _nonempty(objective, "objective")
        if not ids:
            raise ValueError("at least one training example ID is required")
        if len(ids) != len(set(ids)):
            raise ValueError("training example IDs must be unique")
        if isinstance(query_batch_size, bool) or not isinstance(query_batch_size, int) or query_batch_size < 1:
            raise ValueError("query_batch_size must be a positive integer")

        found: set[str] = set()
        document_keys: set[str] = set()
        with self._lock:
            for start in range(0, len(ids), query_batch_size):
                batch = ids[start:start + query_batch_size]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    "SELECT example_id,objective,split,source,document_id "
                    f"FROM learning_experiences WHERE example_id IN ({placeholders})",
                    batch,
                ).fetchall()
                for row in rows:
                    example_id = str(row["example_id"])
                    if row["objective"] != objective or row["split"] != "train":
                        raise ValueError(
                            "training reconstruction may use only train examples "
                            "of its objective"
                        )
                    found.add(example_id)
                    document_keys.add(
                        f"{row['source']}\x1f{row['document_id']}"
                    )
        if found != set(ids):
            raise ValueError("one or more stored training examples are missing")
        return tuple(sorted(document_keys))

    def record_run(
        self, *, run_id: str, objective: str, adapter_name: str,
        training_ids: Iterable[str], model_fingerprint: str,
    ) -> StoredRun:
        run_id = _nonempty(run_id, "run_id")
        objective = _nonempty(objective, "objective")
        adapter_name = _nonempty(adapter_name, "adapter_name")
        fingerprint = _nonempty(model_fingerprint, "model_fingerprint")
        ids = tuple(training_ids)
        document_keys = self.training_document_keys_by_id(ids, objective)
        ids_json, docs_json = canonical_json(ids), canonical_json(document_keys)
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM learning_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if existing is not None:
                expected = (
                    existing["objective"], existing["adapter_name"],
                    existing["training_ids_json"], existing["model_fingerprint"],
                )
                actual = (objective, adapter_name, ids_json, fingerprint)
                if expected != actual:
                    raise ValueError("run_id already exists with different training data")
                return self._row_to_run(existing)
            conn.execute(
                """
                INSERT INTO learning_runs(
                    run_id,objective,adapter_name,training_ids_json,
                    training_documents_json,model_fingerprint,status,created_ns
                ) VALUES(?,?,?,?,?,?,?,?)
                """,
                (run_id, objective, adapter_name, ids_json, docs_json,
                 fingerprint, "fitted", time.time_ns()),
            )
            self._audit(
                conn, "model_fitted", run_id,
                {"objective": objective, "adapter": adapter_name,
                 "training_examples": len(ids), "training_documents": len(document_keys),
                 "model_fingerprint": fingerprint},
            )
            row = conn.execute(
                "SELECT * FROM learning_runs WHERE run_id=?", (run_id,)
            ).fetchone()
        return self._row_to_run(row)

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> StoredRun:
        validation = (
            json.loads(row["validation_json"])
            if row["validation_json"] is not None else None
        )
        return StoredRun(
            run_id=row["run_id"], objective=row["objective"],
            adapter_name=row["adapter_name"],
            training_experience_ids=tuple(json.loads(row["training_ids_json"])),
            training_document_keys=tuple(json.loads(row["training_documents_json"])),
            model_fingerprint=row["model_fingerprint"],
            status=row["status"], validation=validation,
        )

    def get_run(self, run_id: str) -> StoredRun:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM learning_runs WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None:
            raise KeyError(run_id)
        return self._row_to_run(row)

    def record_validation(
        self, *, run_id: str, accepted: bool, metrics: Mapping[str, Any],
        evaluation_ids: Iterable[str], reason: str,
    ) -> None:
        ids = tuple(evaluation_ids)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("validation requires unique development example IDs")
        placeholders = ",".join("?" for _ in ids)
        with self._transaction() as conn:
            run = conn.execute(
                "SELECT * FROM learning_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if run is None:
                raise KeyError(run_id)
            if run["status"] != "fitted":
                raise ValueError("a fitted run can be validated only once")
            rows = conn.execute(
                f"SELECT * FROM learning_experiences WHERE example_id IN ({placeholders})",
                ids,
            ).fetchall()
            if len(rows) != len(ids):
                raise ValueError("one or more validation examples are missing")
            examples = [self._row_to_experience(row) for row in rows]
            if any(item.objective != run["objective"] or item.split != "dev" for item in examples):
                raise ValueError("validation accepts only development examples of the same objective")
            docs = tuple(sorted({
                f"{item.source}\x1f{item.document_id}" for item in examples
            }))
            training_docs = set(json.loads(run["training_documents_json"]))
            if training_docs.intersection(docs):
                raise ValueError("training and validation documents must be disjoint")
            conn.execute(
                """
                INSERT INTO learning_validations(
                    run_id,accepted,metrics_json,evaluation_ids_json,
                    evaluation_documents_json,reason,created_ns
                ) VALUES(?,?,?,?,?,?,?)
                """,
                (run_id, int(bool(accepted)), canonical_json(dict(metrics)),
                 canonical_json(ids), canonical_json(docs), _nonempty(reason, "reason"),
                 time.time_ns()),
            )
            summary = {
                "accepted": bool(accepted), "metrics": dict(metrics), "reason": reason,
                "evaluation_ids": list(ids), "evaluation_documents": list(docs),
            }
            conn.execute(
                "UPDATE learning_runs SET status=?, validation_json=? WHERE run_id=?",
                ("validated" if accepted else "rejected", canonical_json(summary), run_id),
            )
            self._audit(
                conn, "validation_passed" if accepted else "validation_rejected",
                run_id, summary,
            )

    def record_promotion(self, run_id: str) -> dict[str, Any]:
        with self._transaction() as conn:
            run = conn.execute(
                "SELECT * FROM learning_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if run is None:
                raise KeyError(run_id)
            if run["status"] != "validated":
                raise ValueError("only a validation-passing run can be promoted")
            validation = conn.execute(
                "SELECT * FROM learning_validations WHERE run_id=?", (run_id,)
            ).fetchone()
            if validation is None or not validation["accepted"]:
                raise ValueError("promotion requires an accepted validation certificate")
            version_row = conn.execute(
                "SELECT COALESCE(MAX(version),0) AS version FROM learning_promotions "
                "WHERE objective=? AND adapter_name=?",
                (run["objective"], run["adapter_name"]),
            ).fetchone()
            version = int(version_row["version"]) + 1
            promotion_id = "promotion-" + stable_digest(
                {"run_id": run_id, "version": version}
            )[:24]
            conn.execute(
                """
                INSERT INTO learning_promotions(
                    promotion_id,run_id,objective,adapter_name,version,created_ns
                ) VALUES(?,?,?,?,?,?)
                """,
                (promotion_id, run_id, run["objective"], run["adapter_name"],
                 version, time.time_ns()),
            )
            conn.execute(
                "UPDATE learning_runs SET status='promoted' WHERE run_id=?", (run_id,)
            )
            self._audit(
                conn, "knowledge_promoted", promotion_id,
                {"run_id": run_id, "objective": run["objective"],
                 "adapter": run["adapter_name"], "version": version},
            )
        return {
            "promotion_id": promotion_id, "run_id": run_id,
            "objective": run["objective"], "adapter_name": run["adapter_name"],
            "version": version,
        }

    def latest_promotion(
        self, objective: str, adapter_name: str,
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.*, r.training_ids_json, r.training_documents_json,
                       r.model_fingerprint, r.status
                FROM learning_promotions p
                JOIN learning_runs r ON r.run_id=p.run_id
                WHERE p.objective=? AND p.adapter_name=?
                ORDER BY p.version DESC LIMIT 1
                """,
                (objective, adapter_name),
            ).fetchone()
        if row is None:
            raise KeyError((objective, adapter_name))
        return dict(row)

    def record_test_evaluation(
        self, *, promotion_id: str, metrics: Mapping[str, Any],
        evaluation_ids: Iterable[str],
    ) -> None:
        ids = tuple(evaluation_ids)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("test evaluation requires unique test example IDs")
        placeholders = ",".join("?" for _ in ids)
        with self._transaction() as conn:
            promotion = conn.execute(
                """
                SELECT p.*, r.training_documents_json
                FROM learning_promotions p
                JOIN learning_runs r ON r.run_id=p.run_id
                WHERE p.promotion_id=?
                """, (promotion_id,),
            ).fetchone()
            if promotion is None:
                raise KeyError(promotion_id)
            existing = conn.execute(
                "SELECT 1 FROM learning_test_evaluations WHERE promotion_id=?",
                (promotion_id,),
            ).fetchone()
            if existing is not None:
                raise ValueError("the frozen test evaluation for this promotion already exists")
            validation = conn.execute(
                "SELECT evaluation_documents_json FROM learning_validations WHERE run_id=?",
                (promotion["run_id"],),
            ).fetchone()
            rows = conn.execute(
                f"SELECT * FROM learning_experiences WHERE example_id IN ({placeholders})",
                ids,
            ).fetchall()
            if len(rows) != len(ids):
                raise ValueError("one or more test examples are missing")
            examples = [self._row_to_experience(row) for row in rows]
            if any(
                item.objective != promotion["objective"] or item.split != "test"
                for item in examples
            ):
                raise ValueError("test evaluation accepts only held-out test examples")
            docs = tuple(sorted({
                f"{item.source}\x1f{item.document_id}" for item in examples
            }))
            forbidden = set(json.loads(promotion["training_documents_json"]))
            forbidden.update(json.loads(validation["evaluation_documents_json"]))
            if forbidden.intersection(docs):
                raise ValueError("train, validation and test documents must be disjoint")
            conn.execute(
                """
                INSERT INTO learning_test_evaluations(
                    promotion_id,metrics_json,evaluation_ids_json,
                    evaluation_documents_json,created_ns
                ) VALUES(?,?,?,?,?)
                """,
                (promotion_id, canonical_json(dict(metrics)), canonical_json(ids),
                 canonical_json(docs), time.time_ns()),
            )
            self._audit(
                conn, "frozen_test_evaluated", promotion_id,
                {"metrics": dict(metrics), "evaluation_ids": list(ids),
                 "evaluation_documents": list(docs)},
            )

    def audit_events(self, limit: int = 100) -> tuple[dict[str, Any], ...]:
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM learning_audit ORDER BY sequence DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple({
            "sequence": row["sequence"], "event_kind": row["event_kind"],
            "entity_id": row["entity_id"], "payload": json.loads(row["payload_json"]),
            "created_ns": row["created_ns"],
        } for row in rows)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            docs = self._conn.execute(
                "SELECT split,COUNT(*) AS count FROM learning_documents GROUP BY split"
            ).fetchall()
            examples = self._conn.execute(
                "SELECT split,COUNT(*) AS count FROM learning_experiences GROUP BY split"
            ).fetchall()
            promotions = self._conn.execute(
                "SELECT COUNT(*) AS count FROM learning_promotions"
            ).fetchone()
            runs = self._conn.execute(
                "SELECT status,COUNT(*) AS count FROM learning_runs GROUP BY status"
            ).fetchall()
        return {
            "schema": "WISE.LearningStore.v1",
            "schema_version": STORE_SCHEMA_VERSION,
            "documents_by_split": {row["split"]: row["count"] for row in docs},
            "experiences_by_split": {row["split"]: row["count"] for row in examples},
            "runs_by_status": {row["status"]: row["count"] for row in runs},
            "promoted_models": int(promotions["count"]),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "LearningStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
