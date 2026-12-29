from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .lexical import GroundedToken

if TYPE_CHECKING:
    from .grounder import TinyLexicalGrounder


@dataclass(frozen=True)
class RelationConstraint:
    relation: str
    target_type: str
    target_attribute: str
    # A target may itself be a newly composed concept. Empty means an atomic target.
    target_constraints: tuple["RelationConstraint", ...] = ()


@dataclass(frozen=True)
class ConceptQuery:
    action: str
    base_type: str
    base_attribute: str
    constraints: tuple[RelationConstraint, ...]

    def to_task_ir(self) -> dict[str, Any]:
        def constraint_ir(c: RelationConstraint) -> dict[str, Any]:
            item: dict[str, Any] = {
                "relation": c.relation,
                "target_type": c.target_type,
                "target_attribute": c.target_attribute,
            }
            if c.target_constraints:
                item["target_where_all"] = [constraint_ir(nested) for nested in c.target_constraints]
            return item

        return {
            "schema": "WISE.ConceptQuery.v1",
            "action": self.action,
            "select": {"type": self.base_type, "attribute": self.base_attribute},
            "where_all": [constraint_ir(c) for c in self.constraints],
        }


class ParseError(ValueError):
    pass


ACTION_PATTERNS = (
    (re.compile(r"^(?:how many|count|number of|give the number of|total|what is the total of|what is total of)\b", re.I), "count"),
    (re.compile(r"^(?:list|show|find|identify|which|return)\b", re.I), "list"),
    (re.compile(r"^(?:does there exist|is there|check whether any|any|exists)\b", re.I), "exists"),
)


def _concepts(tokens: list[GroundedToken]) -> list[GroundedToken]:
    return sorted((t for t in tokens if t.label != "OTHER"), key=lambda t: t.start)


def parse_compositional_query(text: str, grounder: TinyLexicalGrounder, threshold: float = 0.55, concept_library=None) -> ConceptQuery:
    """Ground known primitive words and compose them into a typed query.

    Each relation opens a clause that ends at the next grounded relation. This
    clause-local pairing prevents a missing or ambiguous token from silently
    consuming concepts belonging to a later relation.
    """
    stripped = text.strip()
    action = None
    for pattern, candidate in ACTION_PATTERNS:
        if pattern.search(stripped):
            action = candidate
            break
    if action is None:
        raise ParseError("missing leading query action (count/list/exists)")

    ambiguous_checker = getattr(grounder, "ambiguous_tokens_in", None)
    if callable(ambiguous_checker):
        ambiguous = ambiguous_checker(stripped)
        if ambiguous:
            raise ParseError("ambiguous primitive word(s): " + ", ".join(sorted(set(ambiguous))))

    unsupported_checker = getattr(grounder, "unsupported_tokens_in", None)
    if callable(unsupported_checker):
        unsupported = unsupported_checker(stripped)
        if unsupported:
            raise ParseError("unsupported word(s): " + ", ".join(sorted(set(unsupported))))

    if concept_library is not None:
        resolved = concept_library.resolve_query(stripped, action)
        if resolved is not None:
            return resolved

    concepts = _concepts(grounder.ground(stripped, threshold))
    if not concepts:
        raise ParseError("no semantic primitives were understood")
    types = [t for t in concepts if t.label.startswith("type:")]
    attrs = [t for t in concepts if t.label.startswith("attr:")]
    rels = [t for t in concepts if t.label.startswith("rel:")]
    if not types:
        raise ParseError("no entity type was understood")
    if not attrs:
        raise ParseError("no attribute was understood")

    first_rel_start = rels[0].start if rels else len(stripped)
    base_types = [t for t in types if t.start < first_rel_start]
    base_attrs = [t for t in attrs if t.start < first_rel_start]
    if not base_types or not base_attrs:
        raise ParseError("base entity needs an attribute and entity type before its first relation")
    base_type_token = base_types[0]
    preceding_base_attrs = [t for t in base_attrs if t.start < base_type_token.start]
    if not preceding_base_attrs:
        raise ParseError("base entity attribute must precede its type")
    base_attr_token = preceding_base_attrs[-1]

    constraints: list[RelationConstraint] = []
    consumed_positions = {base_type_token.start, base_attr_token.start}
    for index, rel_token in enumerate(rels):
        consumed_positions.add(rel_token.start)
        clause_start = rel_token.end
        clause_end = rels[index + 1].start if index + 1 < len(rels) else len(stripped)
        clause_types = [t for t in types if clause_start <= t.start < clause_end]
        clause_attrs = [t for t in attrs if clause_start <= t.start < clause_end]
        if not clause_types or not clause_attrs:
            raise ParseError(f"relation {rel_token.token!r} lacks a target attribute or type in its clause")
        target_type_token = clause_types[0]
        preceding_target_attrs = [t for t in clause_attrs if t.start < target_type_token.start]
        if not preceding_target_attrs:
            raise ParseError(f"relation {rel_token.token!r} target attribute must precede its type")
        target_attr_token = preceding_target_attrs[0]
        consumed_positions.add(target_type_token.start)
        consumed_positions.add(target_attr_token.start)
        constraints.append(RelationConstraint(
            relation=rel_token.label.removeprefix("rel:"),
            target_type=target_type_token.label.removeprefix("type:"),
            target_attribute=target_attr_token.label.removeprefix("attr:"),
        ))

    if not constraints:
        raise ParseError("at least one relation constraint is required in v0.3")
    unattached = [token.token for token in concepts if token.start not in consumed_positions]
    if unattached:
        raise ParseError("unattached semantic primitive(s): " + ", ".join(unattached))
    return ConceptQuery(
        action=action,
        base_type=base_type_token.label.removeprefix("type:"),
        base_attribute=base_attr_token.label.removeprefix("attr:"),
        constraints=tuple(constraints),
    )
