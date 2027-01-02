"""Persistent calibration of WISE reasoning-engine resource estimates.

The model stores bounded aggregate observations per engine/schema/complexity
bucket in SQLite. It does not collect raw task content. Callers must provide
measured operation counts, peak memory bytes and latency; estimates are not
hard runtime enforcement and should retain safety margins.
"""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import Any

from .adaptive_reasoning_controller_v1 import CostEstimate, ExecutionDecision, task_complexity
from .semantic_ir import SemanticFrame


@dataclass(frozen=True)
class CostModelStats:
    sample_count: int
    mean_operations: float
    mean_memory_bytes: float
    mean_latency_ms: float
    latency_variance: float


class SQLiteEngineCostModel:
    schema = "WISE.SQLiteEngineCostModel.v1"

    def __init__(
        self,
        path: str,
        *,
        min_samples: int = 3,
        complexity_bucket_width: int = 1,
        safety_factor: float = 1.25,
    ) -> None:
        for name, value in (
            ("min_samples", min_samples),
            ("complexity_bucket_width", complexity_bucket_width),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(safety_factor, bool)
                or not isinstance(safety_factor, (int, float))
                or not math.isfinite(float(safety_factor))
                or safety_factor < 1.0):
            raise ValueError("safety_factor must be finite and at least 1")
        self.min_samples = min_samples
        self.complexity_bucket_width = complexity_bucket_width
        self.safety_factor = float(safety_factor)
        self._connection = sqlite3.connect(path, timeout=30.0)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS cost_model_meta ("
            "singleton INTEGER PRIMARY KEY CHECK(singleton = 1), "
            "schema TEXT NOT NULL)"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS engine_cost_stats ("
            "engine_name TEXT NOT NULL, task_schema TEXT NOT NULL, "
            "complexity_bucket INTEGER NOT NULL, sample_count INTEGER NOT NULL, "
            "mean_operations REAL NOT NULL, mean_memory_bytes REAL NOT NULL, "
            "mean_latency_ms REAL NOT NULL, latency_m2 REAL NOT NULL, "
            "PRIMARY KEY(engine_name, task_schema, complexity_bucket))"
        )
        row = self._connection.execute(
            "SELECT schema FROM cost_model_meta WHERE singleton = 1"
        ).fetchone()
        if row is None:
            self._connection.execute(
                "INSERT INTO cost_model_meta(singleton, schema) VALUES(1, ?)",
                (self.schema,),
            )
            self._connection.commit()
        elif row[0] != self.schema:
            self._connection.close()
            raise ValueError("cost-model database schema mismatch")

    def _key(self, engine_name: str, task_schema: str, complexity: int):
        if not isinstance(engine_name, str) or not engine_name.strip():
            raise ValueError("engine_name must be non-empty")
        if not isinstance(task_schema, str) or not task_schema.strip():
            raise ValueError("task_schema must be non-empty")
        if (isinstance(complexity, bool) or not isinstance(complexity, int)
                or complexity < 0):
            raise ValueError("complexity must be a non-negative integer")
        bucket = complexity // self.complexity_bucket_width
        return engine_name, task_schema, bucket

    def observe(
        self,
        engine_name: str,
        task_schema: str,
        complexity: int,
        *,
        operations: int,
        memory_bytes: int,
        latency_ms: float,
    ) -> CostModelStats:
        key = self._key(engine_name, task_schema, complexity)
        for name, value in (("operations", operations), ("memory_bytes", memory_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (isinstance(latency_ms, bool)
                or not isinstance(latency_ms, (int, float))
                or not math.isfinite(float(latency_ms)) or latency_ms < 0):
            raise ValueError("latency_ms must be finite and non-negative")

        with self._connection:
            row = self._connection.execute(
                "SELECT sample_count, mean_operations, mean_memory_bytes, "
                "mean_latency_ms, latency_m2 FROM engine_cost_stats "
                "WHERE engine_name=? AND task_schema=? AND complexity_bucket=?",
                key,
            ).fetchone()
            if row is None:
                count = 1
                mean_ops = float(operations)
                mean_memory = float(memory_bytes)
                mean_latency = float(latency_ms)
                m2 = 0.0
            else:
                old_count, old_ops, old_memory, old_latency, old_m2 = row
                count = old_count + 1
                mean_ops = old_ops + (operations - old_ops) / count
                mean_memory = old_memory + (memory_bytes - old_memory) / count
                delta = latency_ms - old_latency
                mean_latency = old_latency + delta / count
                m2 = old_m2 + delta * (latency_ms - mean_latency)
            self._connection.execute(
                "INSERT INTO engine_cost_stats VALUES(?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(engine_name, task_schema, complexity_bucket) "
                "DO UPDATE SET sample_count=excluded.sample_count, "
                "mean_operations=excluded.mean_operations, "
                "mean_memory_bytes=excluded.mean_memory_bytes, "
                "mean_latency_ms=excluded.mean_latency_ms, "
                "latency_m2=excluded.latency_m2",
                (*key, count, mean_ops, mean_memory, mean_latency, m2),
            )
        return CostModelStats(
            count, mean_ops, mean_memory, mean_latency,
            m2 / (count - 1) if count > 1 else 0.0,
        )

    def stats(self, engine_name: str, task_schema: str,
              complexity: int) -> CostModelStats | None:
        key = self._key(engine_name, task_schema, complexity)
        row = self._connection.execute(
            "SELECT sample_count, mean_operations, mean_memory_bytes, "
            "mean_latency_ms, latency_m2 FROM engine_cost_stats "
            "WHERE engine_name=? AND task_schema=? AND complexity_bucket=?",
            key,
        ).fetchone()
        if row is None:
            return None
        count, ops, memory, latency, m2 = row
        return CostModelStats(
            count, ops, memory, latency,
            m2 / (count - 1) if count > 1 else 0.0,
        )

    def estimate(
        self,
        engine_name: str,
        task_schema: str,
        complexity: int,
        fallback: CostEstimate,
    ) -> CostEstimate:
        if not isinstance(fallback, CostEstimate):
            raise TypeError("fallback must be a CostEstimate")
        stats = self.stats(engine_name, task_schema, complexity)
        if stats is None or stats.sample_count < self.min_samples:
            return fallback
        latency_upper = stats.mean_latency_ms + 2.0 * math.sqrt(
            max(0.0, stats.latency_variance)
        )
        return CostEstimate(
            operations=math.ceil(stats.mean_operations * self.safety_factor),
            memory_bytes=math.ceil(stats.mean_memory_bytes * self.safety_factor),
            latency_ms=latency_upper * self.safety_factor,
        )


    def observe_execution(
        self,
        frame: SemanticFrame,
        decision: ExecutionDecision,
        *,
        operations: int,
        memory_bytes: int,
    ) -> CostModelStats:
        """Record measured resource telemetry for a completed adapter execution."""
        if not isinstance(frame, SemanticFrame):
            raise TypeError("frame must be a SemanticFrame")
        if not isinstance(decision, ExecutionDecision):
            raise TypeError("decision must be an ExecutionDecision")
        if not decision.engine_name or decision.actual_latency_ms is None:
            raise ValueError("decision must contain a completed engine execution")
        return self.observe(
            decision.engine_name,
            frame.task_schema,
            task_complexity(frame),
            operations=operations,
            memory_bytes=memory_bytes,
            latency_ms=decision.actual_latency_ms,
        )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
