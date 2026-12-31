from __future__ import annotations

import re
from dataclasses import replace

from .composition import ConceptQuery, ParseError, RelationConstraint
from .grounder import TinyLexicalGrounder

WORD_RE = re.compile(r"[a-z][a-z0-9_-]*", re.I)
DEFINE_RE = re.compile(r"^define\s+([a-z][a-z0-9_-]*)\s+as\s+(.+)$", re.I)


class ConceptLibrary:
    """Runtime library for newly defined concepts built from reusable primitives.

    Definitions are immutable, expanded structurally at definition time, and can
    reference only earlier concepts. That makes cycles impossible in v0.3.
    """

    def __init__(self) -> None:
        self._items: dict[str, ConceptQuery] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._items)

    def define_from_text(self, text: str, grounder: TinyLexicalGrounder, threshold: float = 0.55) -> str:
        match = DEFINE_RE.match(text.strip())
        if not match:
            raise ParseError("definition format: define NAME as ATTRIBUTE TYPE [RELATION TARGET ...]")
        name, body = match.group(1).lower(), match.group(2).strip()
        if name in self._items:
            raise ParseError(f"concept {name!r} is already defined")
        tokens = sorted(grounder.ground(body, threshold), key=lambda token: token.start)
        types = [t for t in tokens if t.label.startswith("type:")]
        attrs = [t for t in tokens if t.label.startswith("attr:")]
        rels = [t for t in tokens if t.label.startswith("rel:")]
        if not types or not attrs:
            raise ParseError("concept definition needs an attribute and entity type")
        first_rel = rels[0].start if rels else len(body)
        base_types = [t for t in types if t.start < first_rel]
        base_attrs = [t for t in attrs if t.start < first_rel]
        if not base_types or not base_attrs:
            raise ParseError("base attribute and type must appear before relation constraints")
        base_type = base_types[0]
        base_attr_options = [t for t in base_attrs if t.start < base_type.start]
        if not base_attr_options:
            raise ParseError("base attribute must precede base type")
        base_attr = base_attr_options[-1]

        constraints: list[RelationConstraint] = []
        for index, rel in enumerate(rels):
            start = rel.end
            end = rels[index + 1].start if index + 1 < len(rels) else len(body)
            clause_words = [m.group(0).lower() for m in WORD_RE.finditer(body, start, end)]
            clause_types = [t for t in types if start <= t.start < end]
            clause_attrs = [t for t in attrs if start <= t.start < end]
            if clause_types and clause_attrs:
                target_type = clause_types[0]
                target_attr_options = [t for t in clause_attrs if t.start < target_type.start]
                if not target_attr_options:
                    raise ParseError(f"target of {rel.token!r} requires attribute before type")
                target_attr = target_attr_options[0]
                nested: tuple[RelationConstraint, ...] = ()
                target_type_value = target_type.label.removeprefix("type:")
                target_attr_value = target_attr.label.removeprefix("attr:")
            else:
                target_name = next((word.rstrip("s") for word in clause_words if word.rstrip("s") in self._items), None)
                if target_name is None:
                    raise ParseError(f"relation {rel.token!r} target is neither a primitive entity nor a previously defined concept")
                target_def = self._items[target_name]
                target_type_value = target_def.base_type
                target_attr_value = target_def.base_attribute
                nested = target_def.constraints
            constraints.append(RelationConstraint(
                relation=rel.label.removeprefix("rel:"),
                target_type=target_type_value,
                target_attribute=target_attr_value,
                target_constraints=nested,
            ))

        self._items[name] = ConceptQuery(
            action="matches",
            base_type=base_type.label.removeprefix("type:"),
            base_attribute=base_attr.label.removeprefix("attr:"),
            constraints=tuple(constraints),
        )
        return name

    def resolve_query(self, text: str, action: str) -> ConceptQuery | None:
        """Resolve a direct query such as 'count flarns' to a stored concept.

        Do not silently ignore additional modifiers or constraints. Until those
        are supported by the parser, only a single named-concept argument is
        accepted (optionally preceded by a determiner).
        """
        remainder = text.strip()
        action_prefixes = (
            r"^(?:how many|count|number of|give the number of|total|what is the total of|what is total of)\s+",
            r"^(?:list|show|find|identify|which|return)\s+",
            r"^(?:does there exist|is there|check whether any|any|exists)\s+",
        )
        for prefix in action_prefixes:
            remainder, count = re.subn(prefix, "", remainder, count=1, flags=re.I)
            if count:
                break
        words = [m.group(0).lower() for m in WORD_RE.finditer(remainder)]
        if words and words[0] in {"the", "all", "every", "each"}:
            words = words[1:]
        if len(words) != 1:
            return None
        candidate = words[0].rstrip("s")
        definition = self._items.get(candidate)
        return replace(definition, action=action) if definition is not None else None

    def get(self, name: str) -> ConceptQuery:
        return self._items[name.lower()]
