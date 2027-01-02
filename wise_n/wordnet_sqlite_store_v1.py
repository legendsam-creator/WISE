"""Disk-backed, streaming WordNet lexical graph for constrained WISE runtimes.

Unlike WordNetLexicalGraph, this store does not retain the complete lexical
inventory in Python dictionaries. It streams GWN-LMF XML into indexed SQLite
tables and fetches only requested senses, synsets and relations.
"""
from __future__ import annotations

import gzip
import sqlite3
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any

from .wordnet_semantics_v15 import (
    LexicalEntry, LexicalPronunciation, LexicalSense, WordNetRelation,
    WordNetSynset, WORDNET_LICENSE, WORDNET_RELEASE, _dc_identifier,
    _local_name, normalize_lemma,
)


class SQLiteWordNetLexicalStore:
    schema = "WISE.SQLiteWordNetLexicalStore.v1"

    def __init__(self, database_path: str):
        self.database_path = str(database_path)
        self._connection = sqlite3.connect(self.database_path, timeout=30.0)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-2048")
        self._connection.execute("PRAGMA mmap_size=67108864")
        row = self._connection.execute(
            "SELECT schema FROM wordnet_meta WHERE singleton=1"
        ).fetchone() if self._table_exists("wordnet_meta") else None
        if row is not None and row["schema"] != self.schema:
            self._connection.close()
            raise ValueError("WordNet SQLite schema mismatch")

    def _table_exists(self, name: str) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        return row is not None

    @classmethod
    def import_gwn_lmf(
        cls,
        source: str | Path,
        database_path: str,
        *,
        expected_version: str = WORDNET_RELEASE,
        expected_license: str | None = None,
    ) -> "SQLiteWordNetLexicalStore":
        """Stream a .xml or .xml.gz GWN-LMF export into a new SQLite database."""
        path = Path(source)
        opener = gzip.open if path.suffix.casefold() == ".gz" else open
        connection = sqlite3.connect(database_path, timeout=30.0)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-2048")
            connection.execute("PRAGMA mmap_size=67108864")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS wordnet_meta (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    schema TEXT NOT NULL,
                    version TEXT NOT NULL,
                    license TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lexical_entries (
                    entry_id TEXT PRIMARY KEY,
                    lemma TEXT NOT NULL,
                    normalized_lemma TEXT NOT NULL,
                    part_of_speech TEXT NOT NULL,
                    forms_json TEXT NOT NULL,
                    pronunciations_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lexical_senses (
                    sense_id TEXT PRIMARY KEY,
                    sense_key TEXT,
                    entry_id TEXT NOT NULL,
                    lemma TEXT NOT NULL,
                    normalized_lemma TEXT NOT NULL,
                    part_of_speech TEXT NOT NULL,
                    synset_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS wordnet_synsets (
                    synset_id TEXT PRIMARY KEY,
                    part_of_speech TEXT NOT NULL,
                    ili TEXT,
                    definitions_json TEXT NOT NULL,
                    examples_json TEXT NOT NULL,
                    member_entry_ids_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS wordnet_relations (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    level TEXT NOT NULL,
                    target_level TEXT,
                    PRIMARY KEY(source_id, target_id, relation, level)
                );
                CREATE INDEX IF NOT EXISTS idx_lexical_senses_lemma_pos
                    ON lexical_senses(normalized_lemma, part_of_speech, sense_id);
                CREATE INDEX IF NOT EXISTS idx_lexical_senses_synset
                    ON lexical_senses(synset_id, normalized_lemma);
                CREATE INDEX IF NOT EXISTS idx_wordnet_relations_source
                    ON wordnet_relations(level, source_id, relation, target_id);
                """
            )
            existing = connection.execute(
                "SELECT COUNT(*) FROM lexical_entries"
            ).fetchone()[0]
            if existing:
                raise ValueError("target WordNet database already contains lexical entries")

            metadata: dict[str, str] = {}
            with connection:
                with opener(path, "rb") as handle:
                    stack: list[ET.Element] = []
                    for event, element in ET.iterparse(handle, events=("start", "end")):
                        name = _local_name(element.tag)
                        if event == "start":
                            stack.append(element)
                            if name == "Lexicon" and not metadata:
                                metadata.update(element.attrib)
                            continue

                        if name == "LexicalEntry":
                            lemma_element = next(
                                (child for child in element if _local_name(child.tag) == "Lemma"),
                                None,
                            )
                            if lemma_element is not None:
                                entry_id = element.attrib.get("id", "")
                                lemma = lemma_element.attrib.get("writtenForm", "")
                                pos = lemma_element.attrib.get("partOfSpeech", "")
                                if entry_id and lemma and pos:
                                    forms = [
                                        child.attrib.get("writtenForm", "")
                                        for child in element
                                        if _local_name(child.tag) == "Form"
                                        and child.attrib.get("writtenForm")
                                    ]
                                    pronunciations = [
                                        {
                                            "value": (child.text or "").strip(),
                                            "variety": child.attrib.get("variety"),
                                            "notation": child.attrib.get("notation"),
                                            "phonemic": child.attrib.get("phonemic", "true").casefold() == "true",
                                            "audio": child.attrib.get("audio"),
                                        }
                                        for child in lemma_element
                                        if _local_name(child.tag) == "Pronunciation"
                                        and (child.text or "").strip()
                                    ]
                                    connection.execute(
                                        "INSERT INTO lexical_entries VALUES(?, ?, ?, ?, ?, ?)",
                                        (
                                            entry_id, lemma, normalize_lemma(lemma), pos,
                                            _json(forms), _json(pronunciations),
                                        ),
                                    )
                                    for child in element:
                                        if _local_name(child.tag) != "Sense":
                                            continue
                                        sense_id = child.attrib.get("id", "")
                                        synset_id = child.attrib.get("synset", "")
                                        if not sense_id or not synset_id:
                                            continue
                                        connection.execute(
                                            "INSERT INTO lexical_senses VALUES(?, ?, ?, ?, ?, ?, ?)",
                                            (
                                                sense_id, _dc_identifier(child.attrib),
                                                entry_id, lemma, normalize_lemma(lemma),
                                                pos, synset_id,
                                            ),
                                        )
                                        for relation in child:
                                            if _local_name(relation.tag) != "SenseRelation":
                                                continue
                                            target = relation.attrib.get("target", "")
                                            rel_type = relation.attrib.get("relType", "")
                                            if target and rel_type:
                                                connection.execute(
                                                    "INSERT INTO wordnet_relations VALUES(?, ?, ?, ?, ?)",
                                                    (
                                                        sense_id, target, rel_type, "sense",
                                                        "synset" if rel_type == "exemplifies" else "sense",
                                                    ),
                                                )

                        elif name == "Synset":
                            synset_id = element.attrib.get("id", "")
                            pos = element.attrib.get("partOfSpeech", "")
                            if synset_id:
                                definitions = [
                                    (child.text or "").strip()
                                    for child in element
                                    if _local_name(child.tag) == "Definition"
                                    and (child.text or "").strip()
                                ]
                                examples = [
                                    (child.text or "").strip()
                                    for child in element
                                    if _local_name(child.tag) == "Example"
                                    and (child.text or "").strip()
                                ]
                                members = element.attrib.get("members", "").split()
                                connection.execute(
                                    "INSERT INTO wordnet_synsets VALUES(?, ?, ?, ?, ?, ?)",
                                    (
                                        synset_id, pos, element.attrib.get("ili"),
                                        _json(definitions), _json(examples), _json(members),
                                    ),
                                )
                                for child in element:
                                    if _local_name(child.tag) != "SynsetRelation":
                                        continue
                                    target = child.attrib.get("target", "")
                                    rel_type = child.attrib.get("relType", "")
                                    if target and rel_type:
                                        connection.execute(
                                            "INSERT INTO wordnet_relations VALUES(?, ?, ?, ?, ?)",
                                            (synset_id, target, rel_type, "synset", "synset"),
                                        )

                        if len(stack) > 1 and name in {"LexicalEntry", "Synset"}:
                            parent = stack[-2]
                            try:
                                parent.remove(element)
                            except ValueError:
                                pass
                            element.clear()
                        elif name in {"Lexicon", "LexiconExtension"}:
                            element.clear()
                        if stack:
                            stack.pop()

                actual_version = metadata.get("version") or expected_version
                actual_license = metadata.get("license") or WORDNET_LICENSE
                if expected_version and actual_version != expected_version:
                    raise ValueError(
                        f"WordNet release mismatch: expected {expected_version!r}, "
                        f"found {actual_version!r}"
                    )
                if expected_license and actual_license != expected_license:
                    raise ValueError(
                        f"WordNet license mismatch: expected {expected_license!r}, "
                        f"found {actual_license!r}"
                    )
                connection.execute(
                    "INSERT INTO wordnet_meta VALUES(1, ?, ?, ?)",
                    (cls.schema, actual_version, actual_license),
                )
        except Exception:
            connection.rollback()
            connection.close()
            raise
        connection.close()
        return cls(database_path)

    @property
    def metadata(self) -> dict[str, str]:
        row = self._connection.execute(
            "SELECT version, license FROM wordnet_meta WHERE singleton=1"
        ).fetchone()
        if row is None:
            raise ValueError("WordNet database has not been imported")
        return {"version": row["version"], "license": row["license"]}

    def counts(self) -> dict[str, int]:
        return {
            table: self._connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "lexical_entries", "lexical_senses",
                "wordnet_synsets", "wordnet_relations",
            )
        }

    def senses_for(
        self, lemma: str, part_of_speech: str | None = None
    ) -> tuple[LexicalSense, ...]:
        key = normalize_lemma(lemma)
        if part_of_speech is None:
            rows = self._connection.execute(
                "SELECT * FROM lexical_senses WHERE normalized_lemma=? ORDER BY sense_id",
                (key,),
            )
        else:
            rows = self._connection.execute(
                "SELECT * FROM lexical_senses WHERE normalized_lemma=? "
                "AND part_of_speech=? ORDER BY sense_id",
                (key, part_of_speech),
            )
        return tuple(_sense(row) for row in rows)

    def sense_by_id(self, sense_id: str) -> LexicalSense | None:
        row = self._connection.execute(
            "SELECT * FROM lexical_senses WHERE sense_id=?", (sense_id,)
        ).fetchone()
        return _sense(row) if row is not None else None

    def synset_by_id(self, synset_id: str) -> WordNetSynset | None:
        row = self._connection.execute(
            "SELECT * FROM wordnet_synsets WHERE synset_id=?", (synset_id,)
        ).fetchone()
        if row is None:
            return None
        return WordNetSynset(
            row["synset_id"], row["part_of_speech"], row["ili"],
            tuple(_loads(row["definitions_json"])),
            tuple(_loads(row["examples_json"])),
            tuple(_loads(row["member_entry_ids_json"])),
        )

    def synonyms_for_sense(self, sense_id: str) -> tuple[str, ...]:
        sense = self.sense_by_id(sense_id)
        if sense is None:
            return ()
        rows = self._connection.execute(
            "SELECT DISTINCT lemma FROM lexical_senses WHERE synset_id=? ORDER BY lemma",
            (sense.synset_id,),
        )
        return tuple(row["lemma"] for row in rows)

    def relations_for_sense(
        self, sense_id: str, relation: str | None = None
    ) -> tuple[WordNetRelation, ...]:
        if self.sense_by_id(sense_id) is None:
            return ()
        if relation is None:
            rows = self._connection.execute(
                "SELECT * FROM wordnet_relations WHERE level='sense' "
                "AND source_id=? ORDER BY relation, target_id",
                (sense_id,),
            )
        else:
            rows = self._connection.execute(
                "SELECT * FROM wordnet_relations WHERE level='sense' "
                "AND source_id=? AND relation=? ORDER BY target_id",
                (sense_id, relation),
            )
        return tuple(_relation(row) for row in rows)

    def relations_for_synset(
        self, synset_id: str, relation: str | None = None
    ) -> tuple[WordNetRelation, ...]:
        if self.synset_by_id(synset_id) is None:
            return ()
        if relation is None:
            rows = self._connection.execute(
                "SELECT * FROM wordnet_relations WHERE level='synset' "
                "AND source_id=? ORDER BY relation, target_id",
                (synset_id,),
            )
        else:
            rows = self._connection.execute(
                "SELECT * FROM wordnet_relations WHERE level='synset' "
                "AND source_id=? AND relation=? ORDER BY target_id",
                (synset_id, relation),
            )
        return tuple(_relation(row) for row in rows)

    def related_synsets(
        self, sense_id: str, *, relation: str | None = None, max_hops: int = 1
    ) -> tuple[tuple[WordNetSynset, int], ...]:
        sense = self.sense_by_id(sense_id)
        if sense is None:
            return ()
        if isinstance(max_hops, bool) or not isinstance(max_hops, int) or not 1 <= max_hops <= 8:
            raise ValueError("max_hops must be between one and eight")
        visited = {sense.synset_id}
        queue = deque([(sense.synset_id, 0)])
        found = []
        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self.relations_for_synset(current, relation):
                target = self.synset_by_id(edge.target_id)
                if target is None or target.synset_id in visited:
                    continue
                visited.add(target.synset_id)
                found.append((target, depth + 1))
                queue.append((target.synset_id, depth + 1))
        return tuple(found)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _json(value: Any) -> str:
    import json
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _loads(value: str):
    import json
    return json.loads(value)


def _sense(row: sqlite3.Row) -> LexicalSense:
    return LexicalSense(
        row["sense_id"], row["sense_key"], row["entry_id"], row["lemma"],
        row["part_of_speech"], row["synset_id"],
    )


def _relation(row: sqlite3.Row) -> WordNetRelation:
    return WordNetRelation(
        row["source_id"], row["target_id"], row["relation"],
        row["level"], row["target_level"],
    )
