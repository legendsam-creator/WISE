"""External grammar-composition evaluation on Universal Dependencies English-PUD.

The chart grammar is fitted only on MASC training documents. English-PUD is
loaded as a separate, pinned test corpus. Basic DEPREL arcs are manually
corrected; enhanced DEPS are reported as exploratory only because the PUD
README says those enhanced dependencies were automatically added and not
manually checked.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evaluate_grammar_chart_parser_v1 import load_archive
from wise_n.grammar_chart_parser_v1 import GrammarChartParser
from wise_n.grammar_composition_v1 import (
    build_grammar_attachment_forest,
    compose_grammar_meaning,
)
from wise_n.linguistic_transfer_v17 import (
    LINGUISTIC_TRANSFER_SCHEMA,
    LinguisticTransferAnalysis,
    TransferToken,
)
from wise_n.utterance_meaning_v1 import MeaningMention, PredicateNode, UtteranceMeaning

PUD_REPOSITORY = "UniversalDependencies/UD_English-PUD"
PUD_COMMIT = "a697bab43d4111073356de0df5802488bca3de7e"
PUD_FILE = "en_pud-ud-test.conllu"
PUD_GIT_BLOB_SHA = "828f827759e7a9f89a8c42bfe79402dd65db71c3"
PUD_LICENSE = "CC BY-SA 3.0"
CLAUSE_RELATIONS = frozenset({
    "ccomp", "xcomp", "csubj", "advcl", "advcl:relcl",
    "acl:relcl", "conj", "parataxis",
})
ATTACHMENT_RELATIONS = frozenset({
    *CLAUSE_RELATIONS, "advmod", "obl",
})
RELATIVE_WORDS = frozenset({
    "who", "whom", "whose", "which", "that", "where", "when",
})
RELATIVE_ARGUMENT_RELATIONS = frozenset({
    "nsubj", "nsubj:pass", "obj", "iobj", "obl", "nmod", "det",
})
ARGUMENT_RELATIONS = frozenset({"nsubj", "nsubj:pass", "obj", "iobj"})
PREDICATE_UPOS = frozenset({"VERB"})


@dataclass(frozen=True)
class PUDSentence:
    document_id: str
    sentence_id: str
    text: str
    tokens: tuple[str, ...]
    lemmas: tuple[str, ...]
    pos: tuple[str, ...]
    heads: tuple[int, ...]
    relations: tuple[str, ...]
    enhanced: tuple[tuple[int, int, str], ...]


def load_pud_conllu(path: Path) -> tuple[PUDSentence, ...]:
    """Parse the pinned PUD CoNLL-U test release without retaining raw text in reports."""
    output = []
    document_id = ""
    sentence_id = ""
    sentence_text = ""
    rows = []

    def flush():
        nonlocal rows, sentence_id, sentence_text
        if not rows:
            return
        tokens, lemmas, pos, heads, relations, enhanced = [], [], [], [], [], []
        for fields in rows:
            tokens.append(fields[1])
            lemmas.append(fields[2] if fields[2] != "_" else fields[1].casefold())
            pos.append(fields[3])
            head = int(fields[6])
            heads.append(-1 if head == 0 else head - 1)
            relations.append(fields[7])
            if fields[8] not in {"_", ""}:
                for arc in fields[8].split("|"):
                    head_text, separator, label = arc.partition(":")
                    if not separator or not head_text.isdigit():
                        continue
                    enhanced_head = int(head_text)
                    enhanced.append((
                        -1 if enhanced_head == 0 else enhanced_head - 1,
                        len(tokens) - 1,
                        label,
                    ))
        output.append(PUDSentence(
            document_id=document_id or sentence_id,
            sentence_id=sentence_id or f"{document_id}:{len(output)}",
            text=sentence_text,
            tokens=tuple(tokens),
            lemmas=tuple(lemmas),
            pos=tuple(pos),
            heads=tuple(heads),
            relations=tuple(relations),
            enhanced=tuple(enhanced),
        ))
        rows = []
        sentence_id = ""
        sentence_text = ""

    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.rstrip("\n")
            if not line:
                flush()
                continue
            if line.startswith("# newdoc id = "):
                flush()
                document_id = line[len("# newdoc id = "):].strip()
                continue
            if line.startswith("# sent_id = "):
                sentence_id = line[len("# sent_id = "):].strip()
                continue
            if line.startswith("# text = "):
                sentence_text = line[len("# text = "):]
                continue
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 10:
                continue
            # Multiword-token range IDs and empty-node decimal IDs are not
            # independent surface tokens in the base sentence.
            if not fields[0].isdigit():
                continue
            rows.append(fields)
    flush()
    if not output:
        raise RuntimeError("no PUD sentences could be parsed")
    return tuple(output)


def _offsets(sentence: PUDSentence) -> tuple[tuple[int, int], ...] | None:
    output = []
    cursor = 0
    for token in sentence.tokens:
        start = sentence.text.find(token, cursor)
        if start < 0:
            return None
        end = start + len(token)
        output.append((start, end))
        cursor = end
    return tuple(output)


def _meaning_for_alignment(sentence: PUDSentence, offsets) -> UtteranceMeaning:
    """Create token-level endpoint anchors from human PUD UPOS for isolated edge scoring.

    The chart parse never receives these POS labels. They are used only to map
    predicted grammar edges back to source token identities for the separate
    composition-candidate diagnostics.
    """
    mentions = []
    predicates = []
    for index, (surface, pos, lemma, span) in enumerate(zip(
        sentence.tokens, sentence.pos, sentence.lemmas, offsets
    )):
        start, end = span
        if (
            pos in {"NOUN", "PROPN", "PRON"}
            or (pos == "DET" and lemma.casefold() in {"which", "whose", "that"})
            or (pos == "ADV" and lemma.casefold() in {"where", "when"})
        ):
            mentions.append(MeaningMention(
                mention_id=f"pud-mention-{index}",
                surface=sentence.text[start:end],
                start=start,
                end=end,
                mention_type="entity",
                grounding_status="unresolved",
            ))
        if pos in PREDICATE_UPOS:
            mention_id = f"pud-predicate-mention-{index}"
            mentions.append(MeaningMention(
                mention_id=mention_id,
                surface=sentence.text[start:end],
                start=start,
                end=end,
                mention_type="predicate",
                grounding_status="not_required",
            ))
            predicates.append(PredicateNode(
                predicate_id=f"pud-predicate-{index}",
                lemma=lemma,
                mention_id=mention_id,
                status="unresolved",
            ))
    return UtteranceMeaning(
        utterance_id=f"pud-{sentence.sentence_id}",
        text=sentence.text,
        mentions=tuple(mentions),
        predicates=tuple(predicates),
    )


def _analysis_for_alignment(sentence: PUDSentence, offsets) -> LinguisticTransferAnalysis:
    tokens = tuple(
        TransferToken(
            index=index,
            surface=surface,
            lemma=lemma,
            upos=pos,
            start=span[0],
            end=span[1],
            morphology="gold_pud_upos_endpoint_alignment",
            lemma_confidence=1.0,
            pos_confidence=1.0,
        )
        for index, (surface, lemma, pos, span) in enumerate(zip(
            sentence.tokens, sentence.lemmas, sentence.pos, offsets
        ))
    )
    return LinguisticTransferAnalysis(
        schema=LINGUISTIC_TRANSFER_SCHEMA,
        text=sentence.text,
        tokens=tokens,
        arguments=(),
        features=(),
        morphology_coverage=1.0,
        pos_coverage=1.0,
        semantic_grounding_coverage=0.0,
    )


def _metrics(predicted: set, gold: set) -> dict:
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "predicted": len(predicted),
        "gold": len(gold),
        "correct": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _relative_ref_projection(sentence: PUDSentence) -> set[tuple[int, int, str]]:
    """Project possible ref edges from manual basic acl:relcl and pronoun syntax."""
    children = defaultdict(list)
    for dependent, head in enumerate(sentence.heads):
        if head >= 0:
            children[head].append(dependent)
    output = set()
    for clause_head, (antecedent, relation) in enumerate(zip(
        sentence.heads, sentence.relations
    )):
        if relation != "acl:relcl" or antecedent < 0:
            continue
        stack = list(children[clause_head])
        seen = set()
        descendants = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            descendants.add(current)
            stack.extend(children[current])
        relative = [
            index for index in descendants
            if sentence.lemmas[index].casefold() in RELATIVE_WORDS
            and sentence.relations[index] in RELATIVE_ARGUMENT_RELATIONS
        ]
        if len(relative) == 1:
            output.add((antecedent, relative[0], "ref"))
    return output


def _coordination_shared_projection(sentence: PUDSentence) -> set[tuple[int, int, str]]:
    """Build permissible shared-argument candidates from manual basic dependencies."""
    incoming = defaultdict(list)
    for child, (head, relation) in enumerate(zip(sentence.heads, sentence.relations)):
        if head >= 0:
            incoming[head].append((child, relation))
    output = set()
    for child, head in enumerate(sentence.heads):
        if head < 0 or sentence.relations[child] != "conj":
            continue
        child_relations = {
            relation for _dependent, relation in incoming.get(child, ())
        }
        for argument, relation in incoming.get(head, ()):
            if relation not in ARGUMENT_RELATIONS:
                continue
            if relation not in child_relations:
                output.add((child, argument, relation))
    return output


def _control_permissible_projection(sentence: PUDSentence) -> set[tuple[int, int, str]]:
    """Enumerate eligible matrix arguments for xcomp clauses lacking overt subjects.

    This is an acceptable-candidate set from manual basic dependencies, not a
    claim that PUD identifies one uniquely correct controller or raising link.
    """
    incoming = defaultdict(list)
    for child, (head, relation) in enumerate(zip(sentence.heads, sentence.relations)):
        if head >= 0:
            incoming[head].append((child, relation))
    output = set()
    for child, head in enumerate(sentence.heads):
        if head < 0 or sentence.relations[child] != "xcomp":
            continue
        child_has_subject = any(
            relation in {"nsubj", "nsubj:pass"}
            for _dependent, relation in incoming.get(child, ())
        )
        if child_has_subject:
            continue
        for argument, relation in incoming.get(head, ()):
            if relation in ARGUMENT_RELATIONS:
                output.add((child, argument, "nsubj:xsubj"))
    return output


def _candidate_relation_edges(composition, sentence: PUDSentence) -> tuple[set, set, set]:
    mention_to_index = {
        f"pud-mention-{index}": index
        for index, pos in enumerate(sentence.pos)
        if (
            pos in {"NOUN", "PROPN", "PRON"}
            or (pos == "DET" and sentence.lemmas[index].casefold() in {"which", "whose", "that"})
            or (pos == "ADV" and sentence.lemmas[index].casefold() in {"where", "when"})
        )
    }
    predicate_to_index = {
        f"pud-predicate-{index}": index
        for index, pos in enumerate(sentence.pos)
        if pos in PREDICATE_UPOS
    }
    control, shared, relative = set(), set(), set()
    for relation in composition.meaning.relations:
        if relation.relation_type == "control_or_raising_subject_candidate":
            source = mention_to_index.get(relation.source_id)
            target = predicate_to_index.get(relation.target_id)
            if source is not None and target is not None:
                control.add((target, source, "nsubj:xsubj"))
        elif relation.relation_type == "coordination_shared_argument_candidate":
            source = mention_to_index.get(relation.source_id)
            target = predicate_to_index.get(relation.target_id)
            if source is not None and target is not None:
                label = relation.label.split(":", 1)[0]
                shared.add((target, source, label))
        elif relation.relation_type == "relative_reference_candidate":
            source = mention_to_index.get(relation.source_id)
            target = mention_to_index.get(relation.target_id)
            if source is not None and target is not None:
                relative.add((source, target, "ref"))
    return control, shared, relative


def evaluate(parser: GrammarChartParser, sentences: Iterable[PUDSentence]) -> dict:
    totals = Counter()
    basic_by_family = defaultdict(lambda: {"predicted": set(), "gold": set()})
    basic_predicted = set()
    basic_gold = set()
    control_predicted = set()
    control_permissible = set()
    shared_predicted = set()
    shared_permissible = set()
    relative_predicted = set()
    relative_projected = set()
    relative_gold_explicit = set()
    control_enhanced_auto = set()
    relative_enhanced_auto = set()
    alignment_failures = []
    truncation = Counter()
    per_label = defaultdict(lambda: {"predicted": set(), "gold": set()})

    for sentence in sentences:
        totals["sentences"] += 1
        forest = parser.parse(sentence.tokens)
        truncation["complete"] += int(forest.complete)
        truncation["truncated"] += int(forest.truncated)
        truncation["top_k_pruned"] += int(forest.top_k_pruned)
        truncation["budget_exhausted"] += int(forest.budget_exhausted)

        attachments = build_grammar_attachment_forest(
            forest, _analysis_for_alignment(sentence, _offsets(sentence) or ())
        ) if _offsets(sentence) is not None else None
        if attachments is not None:
            for candidate in attachments.candidates:
                triple = (
                    sentence.sentence_id, candidate.governor_index,
                    candidate.dependent_index, candidate.relation,
                )
                if candidate.relation in ATTACHMENT_RELATIONS:
                    basic_predicted.add(triple)
                    per_label[candidate.relation]["predicted"].add(triple)
                    family = (
                        "embedded_predicates"
                        if candidate.relation in {"ccomp", "xcomp", "csubj"}
                        else "relative_clauses"
                        if candidate.relation == "acl:relcl"
                        else "adverbial_attachment"
                        if candidate.relation.startswith("adv")
                        or candidate.relation == "obl"
                        else "coordination"
                        if candidate.relation in {"conj", "parataxis"}
                        else "other"
                    )
                    basic_by_family[family]["predicted"].add(triple)

        gold_basic = {
            (sentence.sentence_id, head, child, relation)
            for child, (head, relation) in enumerate(zip(sentence.heads, sentence.relations))
            if head >= 0 and relation in ATTACHMENT_RELATIONS
        }
        basic_gold.update(gold_basic)
        for triple in gold_basic:
            per_label[triple[3]]["gold"].add(triple)
            relation = triple[3]
            family = (
                "embedded_predicates" if relation in {"ccomp", "xcomp", "csubj"}
                else "relative_clauses" if relation == "acl:relcl"
                else "adverbial_attachment" if relation.startswith("adv") or relation == "obl"
                else "coordination" if relation in {"conj", "parataxis"}
                else "other"
            )
            basic_by_family[family]["gold"].add(triple)

        # Enhanced DEPS fields are kept for a side-channel diagnostic only.
        # The PUD README says these arcs were automatically added and not
        # manually checked, so they are not used as human ground truth.
        for head, child, relation in sentence.enhanced:
            if relation == "nsubj:xsubj":
                control_enhanced_auto.add((sentence.sentence_id, head, child, relation))
            elif relation == "ref":
                relative_enhanced_auto.add((sentence.sentence_id, head, child, relation))

        offsets = _offsets(sentence)
        if offsets is None:
            alignment_failures.append(sentence.sentence_id)
            continue
        meaning = _meaning_for_alignment(sentence, offsets)
        analysis = _analysis_for_alignment(sentence, offsets)
        composition = compose_grammar_meaning(meaning, analysis, forest)
        control, shared, relative = _candidate_relation_edges(composition, sentence)
        control_predicted.update((sentence.sentence_id, *item) for item in control)
        shared_predicted.update((sentence.sentence_id, *item) for item in shared)
        relative_predicted.update((sentence.sentence_id, *item) for item in relative)
        control_permissible.update(
            (sentence.sentence_id, *item)
            for item in _control_permissible_projection(sentence)
        )
        shared_permissible.update(
            (sentence.sentence_id, *item)
            for item in _coordination_shared_projection(sentence)
        )
        relative_projected.update(
            (sentence.sentence_id, *item)
            for item in _relative_ref_projection(sentence)
        )

    def metrics_for_families():
        return {
            name: _metrics(values["predicted"], values["gold"])
            for name, values in sorted(basic_by_family.items())
        }

    return {
        "schema": "WISE.GrammarComposition.PUDExternalEvaluation.v1",
        "source": {
            "repository": PUD_REPOSITORY,
            "commit": PUD_COMMIT,
            "file": PUD_FILE,
            "git_blob_sha1": PUD_GIT_BLOB_SHA,
            "license": PUD_LICENSE,
            "sentences": totals["sentences"],
            "unique_documents": len({sentence.document_id for sentence in sentences}),
            "annotation": (
                "UPOS and basic DEPREL annotations are manually corrected. "
                "No PUD sentence is used for parser induction or tuning."
            ),
        },
        "training": {
            "grammar_source": "MASC-CONLL training documents only",
            "training_documents": len(parser.documents),
            "pud_documents_in_training": 0,
            "reserved_test_used_for_rule_selection": False,
        },
        "parser": parser.summary(),
        "parse_coverage": {
            "complete_parses": truncation["complete"],
            "complete_parse_rate": (
                truncation["complete"] / totals["sentences"] if totals["sentences"] else 0.0
            ),
            "truncated_sentences": truncation["truncated"],
            "top_k_pruned_sentences": truncation["top_k_pruned"],
            "global_budget_exhausted_sentences": truncation["budget_exhausted"],
            "source_alignment_failures": len(alignment_failures),
        },
        "human_annotated_basic_dependency_attachments": {
            "all_target_relations": _metrics(basic_predicted, basic_gold),
            "per_family": metrics_for_families(),
            "per_relation": {
                label: _metrics(value["predicted"], value["gold"])
                for label, value in sorted(per_label.items())
            },
        },
        "candidate_set_diagnostics_projected_from_human_basic_dependencies": {
            "control_and_raising": {
                "candidate_coverage": _metrics(control_predicted, control_permissible),
                "interpretation": (
                    "Permissible matrix subject/object/indirect-object candidates "
                    "for xcomp clauses without an overt child subject. This does "
                    "not adjudicate subject-control versus object-control versus raising."
                ),
            },
            "coordination_shared_arguments": {
                "candidate_coverage": _metrics(shared_predicted, shared_permissible),
                "interpretation": (
                    "Expected inherited argument alternatives projected from manual "
                    "basic conj and argument arcs; not a manually adjudicated enhanced graph."
                ),
            },
            "relative_reference": {
                "candidate_coverage": _metrics(relative_predicted, relative_projected),
                "interpretation": (
                    "ref links projected only where a manual acl:relcl arc and one "
                    "relative-form argument token identify a unique antecedent candidate."
                ),
            },
        },
        "enhanced_deps_exploratory_only": {
            "human_reviewed": False,
            "use_as_ground_truth": False,
            "automatic_nsubj_xsubj_arcs": len(control_enhanced_auto),
            "automatic_ref_arcs": len(relative_enhanced_auto),
            "warning": (
                "PUD README states enhanced dependencies were automatically added "
                "and not manually checked; these counts are not human-gold results."
            ),
        },
        "raw_text_or_token_rows_in_report": False,
    }


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--masc-archive", required=True)
    cli.add_argument("--pud-conllu", required=True)
    cli.add_argument("--report", required=True)
    args = cli.parse_args()

    masc_sentences, parse_failures = load_archive(Path(args.masc_archive))
    train = [row for row in masc_sentences if row.split == "train"]
    pud = load_pud_conllu(Path(args.pud_conllu))
    masc_train_documents = {row.document_id for row in train}
    pud_documents = {row.document_id for row in pud}
    overlap = masc_train_documents & pud_documents
    if overlap:
        raise RuntimeError("MASC and PUD document IDs overlap unexpectedly")

    parser = GrammarChartParser().fit(train)
    report = evaluate(parser, pud)
    report["source"]["parse_failures"] = parse_failures
    report["source"]["masc_pud_document_overlap"] = len(overlap)
    Path(args.report).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
