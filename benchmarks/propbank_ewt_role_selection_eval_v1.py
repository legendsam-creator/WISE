"""Document-disjoint PropBank EWT role-selection calibration and held-out evaluation."""
from __future__ import annotations
import argparse, hashlib, json, re, resource, time, zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from benchmarks.english_meaning_graph_eval_v1 import _gold_argument_head, _graph_predictions, _role_candidate_calibration_rows, _top_role_candidates
from benchmarks.human_authored_meaning_eval_v1 import GoldArgument, GoldPredicate, opaque_id, parse_argument_column, _dependency_root
from wise_n.english_meaning_graph_v2 import PredicateRoleFrameLearner, build_utterance_meaning_v2
from wise_n.linguistic_analysis_v15 import read_conllu
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer, _TOKEN_RE
from wise_n.role_selection_v1 import CalibratedPredicateRoleSelectorV1
from wise_n.predicate_sense_v1 import PredicateRolesetDisambiguatorV1
from wise_n.wordnet_semantics_v15 import WordNetLexicalGraph

PROP_BANK_COMMIT = "4abade0b53ce4a181e1d98b3518101c1a44d395a"
UD_COMMIT = "491be069d36e378f67c29f183699eea88308ea42"
PROP_BANK_REPO = "https://github.com/propbank/propbank-release"
UD_REPO = "https://github.com/UniversalDependencies/UD_English-EWT"
SCHEMA = "WISE.PropBankEWTDocumentIndependentRoleSelectionEvaluation.v1"
_MISSING = {"", "-", "_", "*"}

@dataclass(frozen=True)
class UDRecord:
    document_key: tuple[str, str]
    document_id: str
    sentence_index: int
    tokens: tuple[str, ...]
    xpos: tuple[str, ...]
    heads: tuple[int, ...]
    relations: tuple[str, ...]

@dataclass(frozen=True)
class PropBankEWTSentence:
    source: str
    document_id: str
    sentence_id: str
    tokens: tuple[str, ...]
    pos: tuple[str, ...]
    heads: tuple[int, ...]
    dependency_relations: tuple[str, ...]
    predicates: tuple[GoldPredicate, ...]
    split: str
    @property
    def text(self) -> str:
        return " ".join(self.tokens)

def _document_key_from_ud(value: str) -> tuple[str, str]:
    if "-" not in value:
        raise ValueError("UD document id has no genre prefix")
    return tuple(value.split("-", 1))

def _document_key_from_list(value: str) -> tuple[str, str]:
    parts = PurePosixPath(value.strip()).parts
    if len(parts) < 2:
        raise ValueError("invalid PropBank evaluation document path")
    filename = parts[-1]
    if filename.endswith(".conllu"):
        filename = filename[:-7]
    if filename.endswith(".xml"):
        filename = filename[:-4]
    return parts[0], filename

def _read_split_membership(archive: zipfile.ZipFile) -> dict[tuple[str, str], str]:
    membership = {}
    names = archive.namelist()
    for split in ("train", "dev", "test"):
        matches = [name for name in names if name.endswith(f"/docs/evaluation/ewt.{split}.txt")]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous official EWT {split} document list")
        for raw in archive.read(matches[0]).decode("utf-8").splitlines():
            value = raw.strip()
            if not value:
                continue
            key = _document_key_from_list(value)
            if key in membership:
                raise ValueError("PropBank official document splits overlap")
            membership[key] = split
    return membership

def _parse_ud_files(paths: dict[str, Path]) -> dict[tuple[tuple[str, str], int], UDRecord]:
    records = {}
    for path in paths.values():
        text = path.read_text(encoding="utf-8")
        current_doc = None
        sent_id = None
        rows = []
        def flush():
            nonlocal rows, sent_id
            if not rows:
                return
            if current_doc is None or sent_id is None or not sent_id.startswith(current_doc + "-"):
                raise ValueError("UD sentence is missing or has inconsistent document metadata")
            suffix = sent_id.rsplit("-", 1)[-1]
            if not suffix.isdigit() or int(suffix) < 1:
                raise ValueError("UD sentence id lacks a positive ordinal")
            key = _document_key_from_ud(current_doc)
            sentence_index = int(suffix) - 1
            tokens = tuple(row[1] for row in rows)
            xpos = tuple(row[4] for row in rows)
            heads = tuple(int(row[6]) - 1 if int(row[6]) > 0 else -1 for row in rows)
            relations = tuple(row[7] for row in rows)
            compound = (key, sentence_index)
            if compound in records:
                raise ValueError("duplicate UD EWT document/sentence identity")
            records[compound] = UDRecord(key, current_doc, sentence_index, tokens, xpos, heads, relations)
            rows = []
            sent_id = None
        for line in text.splitlines() + [""]:
            if line.startswith("# newdoc id = "):
                flush()
                current_doc = line.split("=", 1)[1].strip()
            elif line.startswith("# sent_id = "):
                sent_id = line.split("=", 1)[1].strip()
            elif not line.strip():
                flush()
            elif not line.startswith("#"):
                fields = line.split("\t")
                if len(fields) != 10:
                    raise ValueError("malformed UD EWT row")
                if fields[0].isdigit():
                    rows.append(fields)
        flush()
    return records

def _gold_skel_doc_key(name: str) -> tuple[str, str]:
    parts = PurePosixPath(name).parts
    try:
        index = parts.index("ewt")
    except ValueError as exc:
        raise ValueError("gold_skel file is outside data/google/ewt") from exc
    if len(parts) <= index + 2:
        raise ValueError("gold_skel path lacks genre or filename")
    filename = parts[-1]
    if not filename.endswith(".gold_skel"):
        raise ValueError("unexpected gold_skel filename")
    filename = filename[:-len(".gold_skel")]
    if filename.endswith(".xml"):
        filename = filename[:-4]
    return parts[index + 1], filename

def _parse_gold_skel_rows(rows, ud, *, document_id: str, sentence_index: int, split: str):
    if not rows:
        raise ValueError("empty PropBank gold skeleton sentence")
    rows.sort(key=lambda row: int(row[2]))
    if [int(row[2]) for row in rows] != list(range(len(rows))):
        raise ValueError("non-contiguous PropBank token indices")
    if len(rows) != len(ud.tokens):
        raise ValueError("token_count_mismatch")
    penn_pos = tuple(row[4] for row in rows)
    if penn_pos != ud.xpos:
        raise ValueError("penn_pos_mismatch")
    reconstructed = " ".join(ud.tokens)
    regex_tokens = tuple(match.group(0) for match in _TOKEN_RE.finditer(reconstructed))
    if regex_tokens != ud.tokens:
        raise ValueError("wise_tokenizer_mismatch")
    predicate_rows = [i for i, row in enumerate(rows) if len(row) >= 8 and row[7] not in _MISSING]
    required_columns = 8 + len(predicate_rows)
    if any(len(row) < required_columns for row in rows):
        raise ValueError("gold_skel_missing_argument_columns")
    predicates = []
    for ordinal, token_index in enumerate(predicate_rows):
        row = rows[token_index]
        lemma, roleset = row[6], row[7]
        if not lemma or not roleset or roleset in _MISSING:
            raise ValueError("invalid_predicate_lemma_or_roleset")
        tags = [current[8 + ordinal] for current in rows]
        spans = parse_argument_column(tags)
        verb_markers = [(start, end) for role, start, end, _ in spans if role == "V"]
        if verb_markers != [(token_index, token_index)]:
            raise ValueError("predicate_marker_alignment_mismatch")
        arguments = []
        for role, start, end, segment_index in spans:
            if role == "V" or role.startswith("LINK-"):
                continue
            if "ARG" not in role:
                raise ValueError("unrecognized_propbank_role_label")
            _head, dep_relation = _dependency_root(start, end, ud.heads, ud.relations)
            arguments.append(GoldArgument(role, start, end, segment_index, dep_relation))
        predicates.append(GoldPredicate(token_index, ud.tokens[token_index], lemma, roleset, tuple(arguments)))
    return PropBankEWTSentence(
        "PropBank-EWT", document_id,
        opaque_id("propbank-ewt-sentence", document_id, sentence_index),
        ud.tokens, penn_pos, ud.heads, ud.relations, tuple(predicates), split
    )

def load_propbank_ewt(archive_path: Path, ud_paths: dict[str, Path], *, include_test: bool = True):
    with zipfile.ZipFile(archive_path) as archive:
        membership = _read_split_membership(archive)
        required_splits = ("train", "dev", "test") if include_test else ("train", "dev")
        if set(ud_paths) != set(required_splits):
            raise ValueError(f"UD paths must contain exactly {required_splits}")
        ud_records = _parse_ud_files(ud_paths)
        split_docs = {s: {k for k, v in membership.items() if v == s} for s in ("train", "dev", "test")}
        overlap = {
            "train_dev": len(split_docs["train"] & split_docs["dev"]),
            "train_test": len(split_docs["train"] & split_docs["test"]),
            "dev_test": len(split_docs["dev"] & split_docs["test"]),
        }
        if any(overlap.values()):
            raise ValueError("official PropBank EWT document splits overlap")
        skeletons = [n for n in archive.namelist() if n.endswith(".gold_skel") and "/data/google/ewt/" in f"/{n}"]
        grouped = defaultdict(list)
        skeleton_doc_keys = set()
        diagnostics = Counter()
        rows_without_argument_columns = 0
        for name in skeletons:
            doc_key = _gold_skel_doc_key(name)
            if membership.get(doc_key) == "test" and not include_test:
                continue
            skeleton_doc_keys.add(doc_key)
            for raw in archive.read(name).decode("utf-8").splitlines():
                if not raw.strip():
                    continue
                fields = raw.split()
                if len(fields) < 8:
                    diagnostics["malformed_gold_skel_rows"] += 1
                    continue
                if len(fields) == 8:
                    rows_without_argument_columns += 1
                try:
                    sentence_index, token_index = int(fields[1]), int(fields[2])
                except ValueError:
                    diagnostics["malformed_gold_skel_rows"] += 1
                    continue
                if token_index < 0:
                    diagnostics["malformed_gold_skel_rows"] += 1
                    continue
                grouped[(doc_key, sentence_index)].append(fields)
        parsed = []
        aligned_documents = set()
        for (doc_key, sentence_index), rows in sorted(grouped.items()):
            split = membership.get(doc_key)
            if split is None:
                diagnostics["document_not_in_official_split_list"] += 1
                continue
            ud = ud_records.get((doc_key, sentence_index))
            if ud is None:
                diagnostics["ud_sentence_missing"] += 1
                continue
            document_id = opaque_id("propbank-ewt-document", *doc_key)
            try:
                sentence = _parse_gold_skel_rows(
                    rows, ud, document_id=document_id, sentence_index=sentence_index, split=split
                )
            except ValueError as exc:
                diagnostics[str(exc)] += 1
                continue
            parsed.append(sentence)
            aligned_documents.add(doc_key)
        report = {
            "official_document_counts": {s: sum(v == s for v in membership.values()) for s in ("train", "dev", "test")},
            "ud_document_counts": {
                s: len({r.document_key for r in ud_records.values() if membership.get(r.document_key) == s})
                for s in ("train", "dev", "test")
            },
            "gold_skeleton_files": len(skeletons),
            "gold_skeleton_documents": len(skeleton_doc_keys),
            "aligned_documents": {
                s: len({k for k in aligned_documents if membership.get(k) == s}) for s in ("train", "dev", "test")
            },
            "aligned_sentences": {s: sum(x.split == s for x in parsed) for s in ("train", "dev", "test")},
            "aligned_predicates": {
                s: sum(len(x.predicates) for x in parsed if x.split == s) for s in ("train", "dev", "test")
            },
            "alignment_exclusions_by_reason": dict(sorted(diagnostics.items())),
            "gold_skeleton_rows_without_argument_columns": rows_without_argument_columns,
            "ud_sentences_loaded": len(ud_records),
            "official_document_overlap": overlap,
            "raw_text_exported": False,
            "document_ids_exported": False,
        }
    required_splits = ("train", "dev", "test") if include_test else ("train", "dev")
    if not parsed or any(not any(x.split == split for x in parsed) for split in required_splits):
        raise RuntimeError("PropBank EWT has no aligned sentences in one or more required partitions")
    return tuple(parsed), report

def _gold_role_keys(sentence):
    from benchmarks.english_meaning_graph_eval_v1 import _gold_argument_head
    result = set()
    direct_ud_pairs = set()
    for predicate in sentence.predicates:
        for argument in predicate.arguments:
            head = _gold_argument_head(sentence, argument)
            if head is not None:
                result.add((predicate.token_index, head, predicate.roleset, argument.role))
    return result

def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * ((p * (1.0 - p) + z2 / (4.0 * total)) / total) ** 0.5
    return max(0.0, (center - margin) / denominator)


def _calibration_diagnostics(rows):
    eligible = [
        row for row, unique in _top_role_candidates(rows)
        if unique and row.match_level in {"exact", "exact_marker"}
    ]
    thresholds = sorted({row.support_documents for row in eligible})
    sweep = []
    for threshold in thresholds:
        selected = [row for row in eligible if row.support_documents >= threshold]
        by_document = defaultdict(list)
        for row in selected:
            by_document[row.document_id].append(row.is_correct)
        document_count = len(by_document)
        if len(selected) < 20 or document_count < 10:
            continue
        correct_documents = sum(all(values) for values in by_document.values())
        correct_rows = sum(row.is_correct for row in selected)
        lower = _wilson_lower_bound(correct_documents, document_count)
        sweep.append({
            "minimum_support_documents": threshold,
            "selected_examples": len(selected),
            "validation_documents": document_count,
            "correct_examples": correct_rows,
            "row_precision": correct_rows / len(selected),
            "documents_all_selected_correct": correct_documents,
            "document_precision_lower_bound": lower,
            "meets_95_percent_gate": lower >= 0.95,
        })
    best = max(
        sweep,
        key=lambda item: (item["document_precision_lower_bound"], item["selected_examples"]),
        default=None,
    )
    by_role = defaultdict(lambda: [0, 0, set()])
    for row in eligible:
        item = by_role[row.role]
        item[0] += 1
        item[1] += int(row.is_correct)
        item[2].add(row.document_id)
    role_breakdown = [
        {
            "role": role,
            "examples": values[0],
            "correct": values[1],
            "row_precision": values[1] / values[0],
            "documents": len(values[2]),
        }
        for role, values in sorted(by_role.items(), key=lambda item: (-item[1][0], item[0]))
    ]
    return {
        "eligible_top_exact_groups": len(eligible),
        "eligible_top_exact_documents": len({row.document_id for row in eligible}),
        "eligible_top_exact_correct": sum(row.is_correct for row in eligible),
        "eligible_top_exact_row_precision": (
            sum(row.is_correct for row in eligible) / len(eligible) if eligible else 0.0
        ),
        "sample_eligible_threshold_count": len(sweep),
        "best_sample_eligible_threshold": best,
        "precision_gate_met_at_any_threshold": any(
            item["meets_95_percent_gate"] for item in sweep
        ),
        "support_threshold_sweep": sweep,
        "by_propbank_role": role_breakdown,
    }



def _candidate_generation_diagnostics(sentence, meaning, rows):
    """Separate missing argument attachments from missing role-frame proposals."""
    predicted_attachments = _graph_predictions(sentence, meaning)[1]
    predicted_attachment_pairs = {
        (predicate_index, participant_index)
        for predicate_index, participant_index, _relation in predicted_attachments
    }
    gold_attachment_pairs = set()
    gold_attachment_relations = set()
    candidate_keys = set()
    for row in rows:
        try:
            _prefix, predicate_index, participant_index = row.group_id.rsplit(":", 2)
            candidate_keys.add((
                int(predicate_index), int(participant_index), row.roleset, row.role
            ))
        except (TypeError, ValueError):
            continue

    predicted_attachment_relations = set(predicted_attachments)
    totals = Counter()
    by_role = defaultdict(Counter)
    by_relation = defaultdict(Counter)
    for predicate in sentence.predicates:
        for argument in predicate.arguments:
            head = _gold_argument_head(sentence, argument)
            if head is None:
                totals["gold_arguments_without_unique_dependency_head"] += 1
                continue
            totals["gold_role_instances"] += 1
            gold_attachment_pairs.add((predicate.token_index, head))
            role = argument.role
            relation = str(argument.grammatical_relation or sentence.dependency_relations[head]).split(":", 1)[0]
            gold_attachment_relations.add((predicate.token_index, head, relation))
            attached = any(
                pred_index == predicate.token_index and participant_index == head
                for pred_index, participant_index, _relation in predicted_attachments
            )
            direct_ud = (
                0 <= head < len(sentence.heads)
                and sentence.heads[head] == predicate.token_index
            )
            totals["gold_roles_with_direct_ud_attachment"] += int(direct_ud)
            totals["direct_ud_attachment_found_by_analyzer"] += int(direct_ud and attached)
            totals["gold_roles_without_direct_ud_attachment"] += int(not direct_ud)
            totals["non_direct_ud_attachment_found_by_analyzer"] += int(not direct_ud and attached)
            proposed = (
                predicate.token_index, head, predicate.roleset, role
            ) in candidate_keys
            totals["gold_roles_with_discovered_attachment"] += int(attached)
            totals["gold_roles_with_exact_role_candidate"] += int(proposed)
            by_role[role]["gold"] += 1
            by_role[role]["attachment_found"] += int(attached)
            by_role[role]["exact_candidate_found"] += int(proposed)
            by_relation[relation]["gold"] += 1
            by_relation[relation]["attachment_found"] += int(attached)
            by_relation[relation]["relation_match_found"] += int(
                (predicate.token_index, head, relation) in predicted_attachment_relations
            )
            by_relation[relation]["exact_candidate_found"] += int(proposed)
            by_relation[relation]["gold_direct_ud_attachment"] += int(direct_ud)
            by_relation[relation]["direct_ud_attachment_found_by_analyzer"] += int(direct_ud and attached)

    for row in rows:
        by_role[row.role]["candidate_rows"] += 1
        by_role[row.role]["correct_candidate_rows"] += int(row.is_correct)
    gold_count = totals["gold_role_instances"]
    attached_count = totals["gold_roles_with_discovered_attachment"]
    candidate_count = totals["gold_roles_with_exact_role_candidate"]
    direct_ud_count = totals["gold_roles_with_direct_ud_attachment"]
    non_direct_ud_count = totals["gold_roles_without_direct_ud_attachment"]
    correct_attachment_pairs = gold_attachment_pairs & predicted_attachment_pairs
    correct_attachment_relations = gold_attachment_relations & predicted_attachment_relations
    return {
        "totals": dict(sorted(totals.items())),
        "predicted_attachment_pairs": len(predicted_attachment_pairs),
        "gold_attachment_pairs": len(gold_attachment_pairs),
        "correct_attachment_pairs": len(correct_attachment_pairs),
        "predicted_attachment_relations": len(predicted_attachment_relations),
        "gold_attachment_relations": len(gold_attachment_relations),
        "correct_attachment_relations": len(correct_attachment_relations),
        "attachment_relation_precision": (
            len(correct_attachment_relations) / len(predicted_attachment_relations)
            if predicted_attachment_relations else 0.0
        ),
        "attachment_relation_recall": (
            len(correct_attachment_relations) / len(gold_attachment_relations)
            if gold_attachment_relations else 0.0
        ),
        "attachment_precision": (
            len(correct_attachment_pairs) / len(predicted_attachment_pairs)
            if predicted_attachment_pairs else 0.0
        ),
        "attachment_pair_recall": (
            len(correct_attachment_pairs) / len(gold_attachment_pairs)
            if gold_attachment_pairs else 0.0
        ),
        "attachment_recall": attached_count / gold_count if gold_count else 0.0,
        "direct_ud_attachment_coverage": direct_ud_count / gold_count if gold_count else 0.0,
        "current_attachment_recall_given_direct_ud_attachment": (
            totals["direct_ud_attachment_found_by_analyzer"] / direct_ud_count
            if direct_ud_count else None
        ),
        "current_attachment_recall_without_direct_ud_attachment": (
            totals["non_direct_ud_attachment_found_by_analyzer"] / non_direct_ud_count
            if non_direct_ud_count else None
        ),
        "exact_role_candidate_recall": candidate_count / gold_count if gold_count else 0.0,
        "exact_role_candidate_recall_given_attachment": (
            candidate_count / attached_count if attached_count else 0.0
        ),
        "by_propbank_role": {
            key: dict(sorted(value.items()))
            for key, value in sorted(by_role.items())
        },
        "by_dependency_relation": {
            key: dict(sorted(value.items()))
            for key, value in sorted(by_relation.items())
        },
    }

# The analyzer's _arguments() generator already discards hypotheses below 0.42.
# Sweep at and above that floor; lower values cannot test the graph-level filter.
ARGUMENT_CONFIDENCE_THRESHOLD_SWEEP = (0.42, 0.50, 0.60, 0.70)
ARGUMENT_HYPOTHESIS_GENERATION_FLOOR = 0.42


def _argument_confidence_threshold_sweep(validation, analyzer, role_frames):
    """Measure attachment/role proposal trade-offs on development only."""
    results = []
    for threshold in ARGUMENT_CONFIDENCE_THRESHOLD_SWEEP:
        totals = Counter()
        predicted_pairs = gold_pairs = correct_pairs = 0
        predicted_relations = gold_relations = correct_relations = 0
        for sentence in validation:
            if not sentence.predicates:
                continue
            meaning = build_utterance_meaning_v2(
                sentence.text, analyzer, role_frames=role_frames,
                utterance_id=sentence.sentence_id,
                minimum_argument_confidence=threshold,
            )
            rows = _role_candidate_calibration_rows(sentence, meaning)
            stage = _candidate_generation_diagnostics(sentence, meaning, rows)
            totals.update(stage["totals"])
            predicted_pairs += stage["predicted_attachment_pairs"]
            gold_pairs += stage["gold_attachment_pairs"]
            correct_pairs += stage["correct_attachment_pairs"]
        results.append({
            "minimum_argument_confidence": threshold,
            "gold_role_instances": totals["gold_role_instances"],
            "gold_roles_with_discovered_attachment": totals[
                "gold_roles_with_discovered_attachment"
            ],
            "gold_roles_with_exact_role_candidate": totals[
                "gold_roles_with_exact_role_candidate"
            ],
            "attachment_pair_precision": (
                correct_pairs / predicted_pairs if predicted_pairs else 0.0
            ),
            "attachment_pair_recall": (
                correct_pairs / gold_pairs if gold_pairs else 0.0
            ),
            "exact_role_candidate_recall": (
                totals["gold_roles_with_exact_role_candidate"]
                / totals["gold_role_instances"]
                if totals["gold_role_instances"] else 0.0
            ),
            "predicted_attachment_pairs": predicted_pairs,
            "gold_attachment_pairs": gold_pairs,
            "correct_attachment_pairs": correct_pairs,
        })
    return {
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
        "thresholds_are_diagnostic_only": True,
        "argument_hypothesis_generation_floor": ARGUMENT_HYPOTHESIS_GENERATION_FLOOR,
        "thresholds": results,
    }


def _argument_candidate_expansion_sweep(validation, analyzer, role_frames):
    """Sweep per-relation candidate caps 1, 2, 3, 4, 6 and 8 on development only."""
    results = []
    for candidate_limit in (1, 2, 3, 4, 6, 8):
        totals = Counter()
        relation_totals = defaultdict(Counter)
        predicted_pairs = gold_pairs = correct_pairs = 0
        predicted_relations = gold_relations = correct_relations = 0
        for sentence in validation:
            if not sentence.predicates:
                continue
            meaning = build_utterance_meaning_v2(
                sentence.text, analyzer, role_frames=role_frames,
                utterance_id=sentence.sentence_id,
                max_argument_candidates_per_relation=candidate_limit,
            )
            rows = _role_candidate_calibration_rows(sentence, meaning)
            stage = _candidate_generation_diagnostics(sentence, meaning, rows)
            totals.update(stage["totals"])
            predicted_pairs += stage["predicted_attachment_pairs"]
            gold_pairs += stage["gold_attachment_pairs"]
            correct_pairs += stage["correct_attachment_pairs"]
            predicted_relations += stage["predicted_attachment_relations"]
            gold_relations += stage["gold_attachment_relations"]
            correct_relations += stage["correct_attachment_relations"]
            for relation, values in stage["by_dependency_relation"].items():
                relation_totals[relation].update(values)
        gold_count = totals["gold_role_instances"]
        attached = totals["gold_roles_with_discovered_attachment"]
        exact_candidates = totals["gold_roles_with_exact_role_candidate"]
        results.append({
            "mode": "single_best_candidate" if candidate_limit == 1 else "bounded_multi_candidate",
            "max_candidates_per_predicate_relation": candidate_limit,
            "gold_role_instances": gold_count,
            "gold_roles_with_discovered_attachment": attached,
            "gold_roles_with_exact_role_candidate": exact_candidates,
            "attachment_precision": correct_pairs / predicted_pairs if predicted_pairs else 0.0,
            "attachment_pair_recall": correct_pairs / gold_pairs if gold_pairs else 0.0,
            "attachment_relation_precision": (
                correct_relations / predicted_relations if predicted_relations else 0.0
            ),
            "attachment_relation_recall": (
                correct_relations / gold_relations if gold_relations else 0.0
            ),
            "exact_role_candidate_recall": exact_candidates / gold_count if gold_count else 0.0,
            "exact_role_candidate_recall_given_attachment": (
                exact_candidates / attached if attached else 0.0
            ),
            "predicted_attachment_pairs": predicted_pairs,
            "gold_attachment_pairs": gold_pairs,
            "correct_attachment_pairs": correct_pairs,
            "predicted_attachment_relations": predicted_relations,
            "gold_attachment_relations": gold_relations,
            "correct_attachment_relations": correct_relations,
            "by_dependency_relation": {
                key: dict(sorted(value.items()))
                for key, value in sorted(relation_totals.items())
            },
        })
    return {
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
        "thresholds_are_diagnostic_only": True,
        "candidate_generation_change_is_experimental": True,
        "results": results,
    }




def _indirect_object_candidate_experiment(validation, analyzer, role_frames):
    """Measure opt-in, UD-frame-supported iobj hypotheses on development only."""
    totals = Counter()
    relation_totals = defaultdict(Counter)
    predicted_pairs = gold_pairs = correct_pairs = 0
    predicted_relations = gold_relations = correct_relations = 0
    for sentence in validation:
        if not sentence.predicates:
            continue
        meaning = build_utterance_meaning_v2(
            sentence.text, analyzer, role_frames=role_frames,
            utterance_id=sentence.sentence_id,
            max_argument_candidates_per_relation=3,
            generate_indirect_object_candidates=True,
        )
        rows = _role_candidate_calibration_rows(sentence, meaning)
        stage = _candidate_generation_diagnostics(sentence, meaning, rows)
        totals.update(stage["totals"])
        predicted_pairs += stage["predicted_attachment_pairs"]
        gold_pairs += stage["gold_attachment_pairs"]
        correct_pairs += stage["correct_attachment_pairs"]
        predicted_relations += stage["predicted_attachment_relations"]
        gold_relations += stage["gold_attachment_relations"]
        correct_relations += stage["correct_attachment_relations"]
        for relation, values in stage["by_dependency_relation"].items():
            relation_totals[relation].update(values)
    gold_count = totals["gold_role_instances"]
    return {
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
        "candidate_limit": 3,
        "indirect_object_generation": "opt-in; requires at least two predicate-specific UD iobj observations",
        "gold_role_instances": gold_count,
        "predicted_attachment_pairs": predicted_pairs,
        "correct_attachment_pairs": correct_pairs,
        "attachment_precision": correct_pairs / predicted_pairs if predicted_pairs else 0.0,
        "attachment_pair_recall": correct_pairs / gold_pairs if gold_pairs else 0.0,
        "predicted_attachment_relations": predicted_relations,
        "correct_attachment_relations": correct_relations,
        "attachment_relation_precision": correct_relations / predicted_relations if predicted_relations else 0.0,
        "attachment_relation_recall": correct_relations / gold_relations if gold_relations else 0.0,
        "exact_role_candidate_recall": totals["gold_roles_with_exact_role_candidate"] / gold_count if gold_count else 0.0,
        "by_dependency_relation": {key: dict(sorted(value.items())) for key, value in sorted(relation_totals.items())},
    }



ROLE_CANDIDATE_LIMIT_SWEEP = (8, 16, 32)


def _role_candidate_limit_sweep(validation, analyzer, role_frames):
    """Measure candidate truncation on development only; never calibrates selection."""
    results = []
    original_limit = role_frames.max_candidates
    try:
        for limit in ROLE_CANDIDATE_LIMIT_SWEEP:
            role_frames.max_candidates = limit
            totals = Counter()
            candidate_rows = 0
            candidate_groups = set()
            predicted_pairs = gold_pairs = correct_pairs = 0
            for sentence in validation:
                if not sentence.predicates:
                    continue
                meaning = build_utterance_meaning_v2(
                    sentence.text, analyzer, role_frames=role_frames,
                    utterance_id=sentence.sentence_id,
                    max_role_candidates_per_argument=limit,
                )
                rows = _role_candidate_calibration_rows(sentence, meaning)
                candidate_rows += len(rows)
                candidate_groups.update(row.group_id for row in rows)
                stage = _candidate_generation_diagnostics(sentence, meaning, rows)
                totals.update(stage["totals"])
                predicted_pairs += stage["predicted_attachment_pairs"]
                gold_pairs += stage["gold_attachment_pairs"]
                correct_pairs += stage["correct_attachment_pairs"]
            gold_count = totals["gold_role_instances"]
            results.append({
                "max_role_candidates_per_argument": limit,
                "role_candidate_rows": candidate_rows,
                "candidate_groups": len(candidate_groups),
                "gold_role_instances": gold_count,
                "gold_roles_with_discovered_attachment": totals["gold_roles_with_discovered_attachment"],
                "gold_roles_with_exact_role_candidate": totals["gold_roles_with_exact_role_candidate"],
                "attachment_precision": correct_pairs / predicted_pairs if predicted_pairs else 0.0,
                "attachment_pair_recall": correct_pairs / gold_pairs if gold_pairs else 0.0,
                "exact_role_candidate_recall": (
                    totals["gold_roles_with_exact_role_candidate"] / gold_count
                    if gold_count else 0.0
                ),
            })
    finally:
        role_frames.max_candidates = original_limit
    return {
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
        "selection_or_calibration_performed": False,
        "limits": results,
    }


def _adverbial_candidate_experiment(validation, analyzer, role_frames):
    """Measure opt-in, UD-pattern-supported advmod candidates on development only."""
    totals = Counter()
    relation_totals = defaultdict(Counter)
    predicted_pairs = gold_pairs = correct_pairs = 0
    predicted_relations = gold_relations = correct_relations = 0
    candidate_rows = 0
    for sentence in validation:
        if not sentence.predicates:
            continue
        meaning = build_utterance_meaning_v2(
            sentence.text, analyzer, role_frames=role_frames,
            utterance_id=sentence.sentence_id,
            generate_adverbial_candidates=True,
        )
        rows = _role_candidate_calibration_rows(sentence, meaning)
        candidate_rows += len(rows)
        stage = _candidate_generation_diagnostics(sentence, meaning, rows)
        totals.update(stage["totals"])
        predicted_pairs += stage["predicted_attachment_pairs"]
        gold_pairs += stage["gold_attachment_pairs"]
        correct_pairs += stage["correct_attachment_pairs"]
        predicted_relations += stage["predicted_attachment_relations"]
        gold_relations += stage["gold_attachment_relations"]
        correct_relations += stage["correct_attachment_relations"]
        for relation, values in stage["by_dependency_relation"].items():
            relation_totals[relation].update(values)
    gold_count = totals["gold_role_instances"]
    attached = totals["gold_roles_with_discovered_attachment"]
    exact = totals["gold_roles_with_exact_role_candidate"]
    advmod = relation_totals.get("advmod", Counter())
    return {
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
        "selection_or_calibration_performed": False,
        "generation": "opt-in; ADV candidates require a learned VERB-to-ADV advmod pattern, unique nearest predicate, and confidence >= 0.42",
        "candidate_rows": candidate_rows,
        "gold_role_instances": gold_count,
        "gold_roles_with_discovered_attachment": attached,
        "gold_roles_with_exact_role_candidate": exact,
        "advmod_gold": advmod.get("gold", 0),
        "advmod_attachments_found": advmod.get("attachment_found", 0),
        "advmod_exact_candidates_found": advmod.get("exact_candidate_found", 0),
        "attachment_precision": correct_pairs / predicted_pairs if predicted_pairs else 0.0,
        "attachment_pair_recall": correct_pairs / gold_pairs if gold_pairs else 0.0,
        "exact_role_candidate_recall": exact / gold_count if gold_count else 0.0,
        "exact_role_candidate_recall_given_attachment": exact / attached if attached else 0.0,
        "predicted_attachment_pairs": predicted_pairs,
        "gold_attachment_pairs": gold_pairs,
        "correct_attachment_pairs": correct_pairs,
        "by_dependency_relation": {
            key: dict(sorted(value.items()))
            for key, value in sorted(relation_totals.items())
        },
    }




def _bare_xcomp_clause_experiment(validation, analyzer):
    """Compare opt-in markerless xcomp hypotheses with UD development arcs."""
    baseline_predicted = experimental_predicted = gold = 0
    baseline_correct = experimental_correct = 0
    added_predicted = added_correct = 0
    other_clause_diagnostics = defaultdict(
        lambda: {
            "gold": 0, "predicted": 0, "correct": 0,
            "by_marker": defaultdict(Counter),
            "by_source": defaultdict(Counter),
        }
    )
    frame_supported_clause_diagnostics = defaultdict(
        lambda: {
            "gold": 0, "predicted": 0, "correct": 0,
            "by_marker": defaultdict(Counter),
            "by_source": defaultdict(Counter),
        }
    )
    for sentence in validation:
        gold_by_relation = {
            relation: {
                (head, child)
                for child, (head, raw_relation) in enumerate(
                    zip(sentence.heads, sentence.dependency_relations)
                )
                if raw_relation.split(":", 1)[0] == relation and head >= 0
            }
            for relation in ("xcomp", "ccomp", "advcl")
        }
        gold_pairs = gold_by_relation["xcomp"]
        baseline = analyzer.analyze(sentence.text)
        experimental = analyzer.analyze(
            sentence.text, generate_bare_xcomp_candidates=True
        )
        frame_supported = analyzer.analyze(
            sentence.text, require_clause_frame_support=True
        )
        baseline_pairs = {
            (item.head_index, item.child_index)
            for item in baseline.arguments if item.relation == "xcomp"
        }
        experimental_pairs = {
            (item.head_index, item.child_index)
            for item in experimental.arguments if item.relation == "xcomp"
        }
        gold += len(gold_pairs)
        for relation in ("ccomp", "advcl"):
            diagnostic = other_clause_diagnostics[relation]
            relation_gold = gold_by_relation[relation]
            candidates = [
                item for item in baseline.arguments if item.relation == relation
            ]
            diagnostic["gold"] += len(relation_gold)
            diagnostic["predicted"] += len(candidates)
            for item in candidates:
                correct = (item.head_index, item.child_index) in relation_gold
                diagnostic["correct"] += int(correct)
                marker = item.marker or "<none>"
                diagnostic["by_marker"][marker]["predicted"] += 1
                diagnostic["by_marker"][marker]["correct"] += int(correct)
                diagnostic["by_source"][item.source]["predicted"] += 1
                diagnostic["by_source"][item.source]["correct"] += int(correct)
            gated = frame_supported_clause_diagnostics[relation]
            gated_candidates = [
                item for item in frame_supported.arguments if item.relation == relation
            ]
            gated["gold"] += len(relation_gold)
            gated["predicted"] += len(gated_candidates)
            for item in gated_candidates:
                correct = (item.head_index, item.child_index) in relation_gold
                gated["correct"] += int(correct)
                marker = item.marker or "<none>"
                gated["by_marker"][marker]["predicted"] += 1
                gated["by_marker"][marker]["correct"] += int(correct)
                gated["by_source"][item.source]["predicted"] += 1
                gated["by_source"][item.source]["correct"] += int(correct)
        baseline_predicted += len(baseline_pairs)
        experimental_predicted += len(experimental_pairs)
        baseline_correct += len(baseline_pairs & gold_pairs)
        experimental_correct += len(experimental_pairs & gold_pairs)
        added = experimental_pairs - baseline_pairs
        added_predicted += len(added)
        added_correct += len(added & gold_pairs)
    return {
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
        "selection_or_calibration_performed": False,
        "generation": "opt-in; adjacent VERB pairs or a single intervening nominal object, requiring infinitive morphology on the complement and at least two training xcomp observations for the governing predicate",
        "gold_xcomp_arcs": gold,
        "baseline": {
            "predicted": baseline_predicted,
            "correct": baseline_correct,
            "precision": baseline_correct / baseline_predicted if baseline_predicted else 0.0,
            "recall": baseline_correct / gold if gold else 0.0,
        },
        "with_markerless_xcomp": {
            "predicted": experimental_predicted,
            "correct": experimental_correct,
            "precision": experimental_correct / experimental_predicted if experimental_predicted else 0.0,
            "recall": experimental_correct / gold if gold else 0.0,
        },
        "new_candidates": {
            "predicted": added_predicted,
            "correct": added_correct,
            "precision": added_correct / added_predicted if added_predicted else 0.0,
        },
        "existing_clause_relations": {
            relation: {
                "gold": values["gold"],
                "predicted": values["predicted"],
                "correct": values["correct"],
                "precision": values["correct"] / values["predicted"] if values["predicted"] else 0.0,
                "recall": values["correct"] / values["gold"] if values["gold"] else 0.0,
                "by_marker": {
                    marker: dict(counts)
                    for marker, counts in sorted(values["by_marker"].items())
                },
                "by_source": {
                    source: dict(counts)
                    for source, counts in sorted(values["by_source"].items())
                },
            }
            for relation, values in sorted(other_clause_diagnostics.items())
        },
        "frame_supported_clause_relations": {
            relation: {
                "gold": values["gold"],
                "predicted": values["predicted"],
                "correct": values["correct"],
                "precision": values["correct"] / values["predicted"] if values["predicted"] else 0.0,
                "recall": values["correct"] / values["gold"] if values["gold"] else 0.0,
                "by_marker": {
                    marker: dict(counts)
                    for marker, counts in sorted(values["by_marker"].items())
                },
                "by_source": {
                    source: dict(counts)
                    for source, counts in sorted(values["by_source"].items())
                },
            }
            for relation, values in sorted(frame_supported_clause_diagnostics.items())
        },
    }


def _partition_development_documents(sentences):
    """Stable three-way document partition; the official test split is untouched."""
    documents = sorted({sentence.document_id for sentence in sentences})
    ordered = sorted(
        documents,
        key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest(),
    )
    partitions = [set(ordered[index::3]) for index in range(3)]
    if any(not partition for partition in partitions):
        raise ValueError("development partition requires at least three documents")
    if any(partitions[i] & partitions[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("development document partition overlaps")
    return tuple(
        tuple(sentence for sentence in sentences if sentence.document_id in partition)
        for partition in partitions
    )


def _selected_roleset_map(sentence, model):
    """Map PropBank token indices to only independently calibrated rolesets."""
    tokenized = tuple(_TOKEN_RE.findall(sentence.text))
    if tuple(value.casefold() for value in tokenized) != tuple(
        value.casefold() for value in sentence.tokens
    ):
        raise ValueError("PropBank predicate tokens do not align with WISE tokenizer")
    selected = {}
    for predicate in sentence.predicates:
        roleset = model.selected_roleset(sentence, predicate)
        if roleset is not None:
            selected[predicate.token_index] = roleset
    return selected


def _collect_role_rows(sentences, analyzer, role_frames, sense_model=None, use_gold_rolesets=False):
    rows = []
    prediction_stats = Counter()
    for sentence in sentences:
        if not sentence.predicates:
            continue
        predicate_rolesets = (
            {predicate.token_index: predicate.roleset for predicate in sentence.predicates}
            if use_gold_rolesets else (
                _selected_roleset_map(sentence, sense_model)
                if sense_model is not None else None
            )
        )
        if sense_model is not None:
            for predicate in sentence.predicates:
                prediction = sense_model.predict(sentence, predicate)
                prediction_stats["predicates"] += 1
                prediction_stats["raw_top1_correct"] += int(
                    prediction.roleset == predicate.roleset
                )
                selected = predicate_rolesets.get(predicate.token_index)
                if selected is not None:
                    prediction_stats["selected"] += 1
                    prediction_stats["selected_correct"] += int(
                        selected == predicate.roleset
                    )
        meaning = build_utterance_meaning_v2(
            sentence.text, analyzer, role_frames=role_frames,
            utterance_id=sentence.sentence_id,
            predicate_rolesets=predicate_rolesets,
        )
        rows.extend(_role_candidate_calibration_rows(sentence, meaning))
    return rows, prediction_stats


def _evaluate_role_rows(sentences, analyzer, role_frames, selector, sense_model=None, use_gold_rolesets=False):
    totals = Counter()
    by_relation = defaultdict(Counter)
    abstentions = Counter()
    for sentence in sentences:
        if not sentence.predicates:
            continue
        predicate_rolesets = (
            {predicate.token_index: predicate.roleset for predicate in sentence.predicates}
            if use_gold_rolesets else (
                _selected_roleset_map(sentence, sense_model)
                if sense_model is not None else None
            )
        )
        meaning = build_utterance_meaning_v2(
            sentence.text, analyzer, role_frames=role_frames,
            utterance_id=sentence.sentence_id,
            predicate_rolesets=predicate_rolesets,
        )
        rows = _role_candidate_calibration_rows(sentence, meaning)
        stage = _candidate_generation_diagnostics(sentence, meaning, rows)
        totals.update(stage["totals"])
        for relation, values in stage["by_dependency_relation"].items():
            by_relation[relation].update(values)
        totals["candidate_rows"] += len(rows)
        for row, unique_top in _top_role_candidates(rows):
            relation = next(
                (item for item in meaning.relations if item.relation_id == row.candidate_id),
                None,
            )
            decision = selector.decide(
                candidate_id=row.candidate_id,
                support_documents=row.support_documents,
                match_level=row.match_level,
                uniquely_top_ranked=unique_top,
                evidence_linked=bool(relation and relation.evidence_ids),
            )
            if decision.selected:
                totals["selected_roles"] += 1
                totals["correct_selected_roles"] += int(row.is_correct)
            else:
                abstentions[decision.status] += 1
    gold = totals["gold_role_instances"]
    candidate_correct = totals["gold_roles_with_exact_role_candidate"]
    selected = totals["selected_roles"]
    precision = totals["correct_selected_roles"] / selected if selected else None
    return {
        "documents": len({sentence.document_id for sentence in sentences}),
        "gold_role_instances": gold,
        "candidate_rows": totals["candidate_rows"],
        "candidate_coverage_of_gold_roles": candidate_correct / gold if gold else 0.0,
        "selected_roles": selected,
        "correct_selected_roles": totals["correct_selected_roles"],
        "precision": precision,
        "selective_risk": 1.0 - precision if precision is not None else None,
        "abstentions_by_reason": dict(sorted(abstentions.items())),
        "by_dependency_relation": {
            key: dict(sorted(value.items())) for key, value in sorted(by_relation.items())
        },
    }


def _predicate_sense_conditioning_experiment(train, validation, analyzer, role_frames):
    """Train, calibrate and evaluate roleset-conditioned candidates without test data."""
    sense_calibration, role_calibration, development_evaluation = (
        _partition_development_documents(validation)
    )
    sense_model = PredicateRolesetDisambiguatorV1().fit_gold_sentences(train)
    sense_model.calibrate(
        sense_calibration, target_precision=0.95, confidence_z=1.96,
        minimum_examples=20, minimum_documents=10,
    )

    baseline_calibration_rows, _ = _collect_role_rows(
        role_calibration, analyzer, role_frames
    )
    conditioned_calibration_rows, _ = _collect_role_rows(
        role_calibration, analyzer, role_frames, sense_model
    )
    baseline_selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.95, confidence_z=1.96,
        minimum_calibration_examples=20, minimum_calibration_documents=10,
    ).fit(baseline_calibration_rows)
    conditioned_selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.95, confidence_z=1.96,
        minimum_calibration_examples=20, minimum_calibration_documents=10,
    ).fit(conditioned_calibration_rows)
    oracle_calibration_rows, _ = _collect_role_rows(
        role_calibration, analyzer, role_frames, use_gold_rolesets=True
    )
    oracle_selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.95, confidence_z=1.96,
        minimum_calibration_examples=20, minimum_calibration_documents=10,
    ).fit(oracle_calibration_rows)

    baseline = _evaluate_role_rows(
        development_evaluation, analyzer, role_frames, baseline_selector
    )
    conditioned = _evaluate_role_rows(
        development_evaluation, analyzer, role_frames,
        conditioned_selector, sense_model,
    )
    oracle = _evaluate_role_rows(
        development_evaluation, analyzer, role_frames, oracle_selector,
        use_gold_rolesets=True,
    )
    _sense_rows, sense_stats = _collect_role_rows(
        development_evaluation, analyzer, role_frames, sense_model
    )
    predicate_total = sense_stats["predicates"]
    selected_total = sense_stats["selected"]
    conditioned["predicate_roleset_prediction"] = {
        "predicates": predicate_total,
        "raw_top1_accuracy": (
            sense_stats["raw_top1_correct"] / predicate_total if predicate_total else None
        ),
        "calibrated_coverage": selected_total / predicate_total if predicate_total else 0.0,
        "calibrated_precision": (
            sense_stats["selected_correct"] / selected_total if selected_total else None
        ),
        "selected_predicates": selected_total,
    }
    return {
        "schema": "WISE.PredicateSenseConditionedRoleExperiment.v1",
        "split_policy": (
            "PropBank EWT train documents fit models; official development documents "
            "partitioned by stable SHA-256 ordering into separate sense calibration, "
            "role calibration and development evaluation groups; official test not loaded"
        ),
        "development_partition_documents": {
            "sense_calibration": len({x.document_id for x in sense_calibration}),
            "role_calibration": len({x.document_id for x in role_calibration}),
            "evaluation": len({x.document_id for x in development_evaluation}),
        },
        "predicate_sense_model": sense_model.summary(),
        "baseline_generic_role_candidates": {
            **baseline,
            "selector_calibration": baseline_selector.summary(),
        },
        "predicate_sense_conditioned_role_candidates": {
            **conditioned,
            "selector_calibration": conditioned_selector.summary(),
        },
        "oracle_gold_roleset_upper_bound_not_deployable": {
            **oracle,
            "selector_calibration": oracle_selector.summary(),
            "warning": "Uses gold predicate rolesets on development evaluation; diagnostic ceiling only, never a deployable prediction.",
        },
        "test_split_loaded": False,
        "runtime_semantic_roles_promoted": False,
        "executable": False,
    }


def evaluate(sentences, analyzer, *, include_test: bool = True, extended_diagnostics: bool = False, use_marker_conditioned_role_frames: bool = False, predicate_sense_experiment: bool = False, run_adverbial_attachment_experiment: bool = False, run_bare_xcomp_attachment_experiment: bool = False):
    train = tuple(x for x in sentences if x.split == "train")
    validation = tuple(x for x in sentences if x.split == "dev")
    test = tuple(x for x in sentences if x.split == "test") if include_test else ()
    if predicate_sense_experiment and include_test:
        raise ValueError("predicate-sense experiment is development-only; do not load the test split")
    if not isinstance(run_adverbial_attachment_experiment, bool):
        raise TypeError("run_adverbial_attachment_experiment must be a boolean")
    if not isinstance(run_bare_xcomp_attachment_experiment, bool):
        raise TypeError("run_bare_xcomp_attachment_experiment must be a boolean")
    if run_bare_xcomp_attachment_experiment and include_test:
        raise ValueError("bare-xcomp experiment is development-only; do not load the test split")
    train_docs = {x.document_id for x in train}
    validation_docs = {x.document_id for x in validation}
    test_docs = {x.document_id for x in test}
    if train_docs & validation_docs or train_docs & test_docs or validation_docs & test_docs:
        raise ValueError("document leakage across PropBank EWT partitions")
    stage_timings = {}
    stage_started = time.perf_counter()
    role_frames = PredicateRoleFrameLearner(min_support_documents=2, max_candidates=8).fit_gold_sentences(train)
    stage_timings["role_frame_training_seconds"] = round(time.perf_counter() - stage_started, 3)
    predicate_sense_report = (
        _predicate_sense_conditioning_experiment(train, validation, analyzer, role_frames)
        if predicate_sense_experiment else None
    )
    bare_xcomp_attachment_experiment = (
        _bare_xcomp_clause_experiment(validation, analyzer)
        if run_bare_xcomp_attachment_experiment else None
    )
    stage_started = time.perf_counter()
    validation_rows = []
    validation_stage_totals = Counter()
    validation_stage_roles = defaultdict(Counter)
    validation_stage_relations = defaultdict(Counter)
    for sentence in validation:
        if sentence.predicates:
            meaning = build_utterance_meaning_v2(
                sentence.text, analyzer, role_frames=role_frames,
                utterance_id=sentence.sentence_id,
                use_marker_conditioned_role_frames=use_marker_conditioned_role_frames,
            )
            rows = _role_candidate_calibration_rows(sentence, meaning)
            validation_rows.extend(rows)
            stage = _candidate_generation_diagnostics(sentence, meaning, rows)
            validation_stage_totals.update(stage["totals"])
            for role, values in stage["by_propbank_role"].items():
                validation_stage_roles[role].update(values)
            for relation, values in stage["by_dependency_relation"].items():
                validation_stage_relations[relation].update(values)
    gold_stage_count = validation_stage_totals["gold_role_instances"]
    attached_stage_count = validation_stage_totals["gold_roles_with_discovered_attachment"]
    candidate_stage_count = validation_stage_totals["gold_roles_with_exact_role_candidate"]
    direct_ud_count = validation_stage_totals["gold_roles_with_direct_ud_attachment"]
    non_direct_ud_count = validation_stage_totals["gold_roles_without_direct_ud_attachment"]
    direct_ud_found = validation_stage_totals["direct_ud_attachment_found_by_analyzer"]
    non_direct_ud_found = validation_stage_totals["non_direct_ud_attachment_found_by_analyzer"]
    development_candidate_generation = {
        "totals": dict(sorted(validation_stage_totals.items())),
        "attachment_recall": (
            attached_stage_count / gold_stage_count if gold_stage_count else 0.0
        ),
        "direct_ud_attachment_coverage": (
            direct_ud_count / gold_stage_count if gold_stage_count else 0.0
        ),
        "current_attachment_recall_given_direct_ud_attachment": (
            direct_ud_found / direct_ud_count if direct_ud_count else None
        ),
        "current_attachment_recall_without_direct_ud_attachment": (
            non_direct_ud_found / non_direct_ud_count if non_direct_ud_count else None
        ),
        "exact_role_candidate_recall": (
            candidate_stage_count / gold_stage_count if gold_stage_count else 0.0
        ),
        "exact_role_candidate_recall_given_attachment": (
            candidate_stage_count / attached_stage_count if attached_stage_count else 0.0
        ),
        "by_propbank_role": {
            key: dict(sorted(value.items()))
            for key, value in sorted(validation_stage_roles.items())
        },
        "by_dependency_relation": {
            key: {
                **dict(sorted(value.items())),
                "direct_ud_attachment_recall": (
                    value["direct_ud_attachment_found_by_analyzer"] / value["gold_direct_ud_attachment"]
                    if value["gold_direct_ud_attachment"] else None
                ),
            }
            for key, value in sorted(validation_stage_relations.items())
        },
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
    }
    stage_timings["baseline_validation_seconds"] = round(time.perf_counter() - stage_started, 3)
    stage_started = time.perf_counter()
    if extended_diagnostics:
        argument_confidence_threshold_sweep = _argument_confidence_threshold_sweep(
            validation, analyzer, role_frames
        )
        argument_candidate_expansion_sweep = _argument_candidate_expansion_sweep(
            validation, analyzer, role_frames
        )
        indirect_object_candidate_experiment = _indirect_object_candidate_experiment(
            validation, analyzer, role_frames
        )
        role_candidate_limit_sweep = _role_candidate_limit_sweep(
            validation, analyzer, role_frames
        )
        adverbial_candidate_experiment = _adverbial_candidate_experiment(
            validation, analyzer, role_frames
        )
    else:
        skipped = {
            "status": "not_run",
            "reason": "Pass --extended-diagnostics to run repeated development-only experiments",
            "test_split_used_for_diagnostics": False,
        }
        argument_confidence_threshold_sweep = skipped
        argument_candidate_expansion_sweep = skipped
        indirect_object_candidate_experiment = skipped
        role_candidate_limit_sweep = skipped
        adverbial_candidate_experiment = (
            _adverbial_candidate_experiment(validation, analyzer, role_frames)
            if run_adverbial_attachment_experiment else skipped
        )
    stage_timings["extended_diagnostics_seconds"] = round(time.perf_counter() - stage_started, 3)
    stage_started = time.perf_counter()
    selector = CalibratedPredicateRoleSelectorV1(
        target_precision=0.95, confidence_z=1.96,
        minimum_calibration_examples=20, minimum_calibration_documents=10,
    ).fit(validation_rows)
    calibration_diagnostics = _calibration_diagnostics(validation_rows)
    stage_timings["calibration_seconds"] = round(time.perf_counter() - stage_started, 3)
    if calibration_diagnostics["precision_gate_met_at_any_threshold"] != selector.calibrated:
        raise RuntimeError("selector and diagnostic threshold sweep disagree")
    candidate_groups = candidate_rows = gold_roles = selected = selected_correct = 0
    candidate_correct = set()
    abstentions = Counter()
    selected_documents = set()
    selected_doc_correctness = defaultdict(list)
    for sentence in test:
        if not sentence.predicates:
            continue
        meaning = build_utterance_meaning_v2(
                sentence.text, analyzer, role_frames=role_frames,
                utterance_id=sentence.sentence_id,
            )
        rows = _role_candidate_calibration_rows(sentence, meaning)
        candidate_rows += len(rows)
        gold = _gold_role_keys(sentence)
        gold_roles += len(gold)
        candidate_keys = set()
        for row in rows:
            try:
                _prefix, pred_idx, part_idx = row.group_id.rsplit(":", 2)
                candidate_keys.add((int(pred_idx), int(part_idx), row.roleset, row.role))
            except (TypeError, ValueError):
                continue
        candidate_correct.update(gold & candidate_keys)
        for row, unique_top in _top_role_candidates(rows):
            candidate_groups += 1
            relation = next((r for r in meaning.relations if r.relation_id == row.candidate_id), None)
            decision = selector.decide(
                candidate_id=row.candidate_id,
                support_documents=row.support_documents,
                match_level=row.match_level,
                uniquely_top_ranked=unique_top,
                evidence_linked=bool(relation and relation.evidence_ids),
            )
            if decision.selected:
                selected += 1
                correct = bool(row.is_correct)
                selected_correct += int(correct)
                selected_documents.add(sentence.document_id)
                selected_doc_correctness[sentence.document_id].append(correct)
            else:
                abstentions[decision.status] += 1
    precision = selected_correct / selected if selected else None
    compact_role_model = role_frames.to_compact_dict()
    compact_frames = compact_role_model["frames"]
    marker_frame_count = len(compact_role_model.get("marker_frames", ()))
    marker_rows = [row for row in validation_rows if row.match_level == "exact_marker"]
    marker_top_rows = [
        row for row, unique in _top_role_candidates(validation_rows)
        if unique and row.match_level == "exact_marker"
    ]
    marker_conditioned_candidate_generation = {
        "candidate_rows": len(marker_rows),
        "candidate_groups": len({row.group_id for row in marker_rows}),
        "uniquely_ranked_top_groups": len(marker_top_rows),
        "correct_top_groups": sum(row.is_correct for row in marker_top_rows),
        "top_precision": (
            sum(row.is_correct for row in marker_top_rows) / len(marker_top_rows)
            if marker_top_rows else None
        ),
        "split": "official PropBank EWT development",
        "test_split_used_for_diagnostics": False,
    }
    return {
        "schema": SCHEMA,
        "source": {
            "name": "PropBank English Web Treebank unified annotations",
            "repository": PROP_BANK_REPO,
            "pinned_commit": PROP_BANK_COMMIT,
            "annotation": "human-authored predicate-specific PropBank rolesets and argument spans",
            "split_policy": "official PropBank EWT train/dev/test document lists; no document overlap",
            "surface_alignment": "UD EWT surface tokens substituted only after exact token-count, Penn-XPOS and WISE-tokenizer agreement",
            "license": "CC BY-SA 4.0; attribution and share-alike terms apply",
            "ud_repository": UD_REPO,
            "ud_pinned_commit": UD_COMMIT,
            "ud_license": "CC BY-SA 4.0",
        },
        "training": {
            "documents": len(train_docs), "sentences": len(train),
            "role_frame_examples": role_frames.training_examples,
            "role_frame_frames": len(compact_frames),
            "marker_conditioned_role_frames": marker_frame_count,
            "test_documents_used_for_training": 0,
            "validation_documents_used_for_training": 0,
        },
        "development_candidate_generation": development_candidate_generation,
        "marker_conditioned_candidate_generation": marker_conditioned_candidate_generation,
        "argument_confidence_threshold_sweep": argument_confidence_threshold_sweep,
        "argument_candidate_expansion_sweep": argument_candidate_expansion_sweep,
        "indirect_object_candidate_experiment": indirect_object_candidate_experiment,
        "role_candidate_limit_sweep": role_candidate_limit_sweep,
        "adverbial_candidate_experiment": adverbial_candidate_experiment,
        "bare_xcomp_clause_attachment_experiment": bare_xcomp_attachment_experiment,
        "calibration": {
            **selector.summary(),
            "candidate_rows": len(validation_rows),
            "candidate_groups": len({r.group_id for r in validation_rows}),
            "documents_with_candidate_rows": len({r.document_id for r in validation_rows}),
            **calibration_diagnostics,
            "split": "official PropBank EWT development",
            "test_split_used_for_calibration": False,
        },
        "test": ({
            "documents": len(test_docs), "sentences": len(test),
            "gold_role_instances": gold_roles, "candidate_rows": candidate_rows,
            "top_candidate_groups": candidate_groups,
            "candidate_coverage_of_gold_roles": len(candidate_correct) / gold_roles if gold_roles else 0.0,
            "selected_roles": selected, "correct_selected_roles": selected_correct,
            "precision": precision,
            "selective_risk": 1.0 - precision if precision is not None else None,
            "coverage_of_gold_roles": selected_correct / gold_roles if gold_roles else 0.0,
            "abstentions_by_reason": dict(sorted(abstentions.items())),
            "documents_with_selected_roles": len(selected_documents),
            "selected_document_all_correct_fraction": (
                sum(all(v) for v in selected_doc_correctness.values()) / len(selected_doc_correctness)
                if selected_doc_correctness else None
            ),
            "test_labels_used_for_selection_or_calibration": False,
        } if include_test else None),
        "evaluation_mode": "full_locked_test" if include_test else "development_only_test_not_loaded",
        "role_candidate_mode": "marker_conditioned" if use_marker_conditioned_role_frames else "generic_predicate_relation",
        "predicate_sense_conditioning_experiment": predicate_sense_report,
        "adverbial_attachment_experiment_enabled": run_adverbial_attachment_experiment,
        "research_profile": {
            "extended_diagnostics_enabled": extended_diagnostics,
            "stage_seconds": stage_timings,
        },
        "contract": {
            "target_precision": 0.95,
            "minimum_calibration_examples": 20,
            "minimum_independent_calibration_documents": 10,
            "confidence_bound_unit": "independent source documents",
            "generic_arg_to_thematic_role_mapping": False,
            "backoff_candidates_selectable": False,
            "ties_selectable": False,
            "runtime_semantic_roles_promoted": False,
            "executable": False,
            "raw_text_exported": False,
            "document_ids_exported": False,
        },
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--propbank-archive", type=Path, required=True)
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--ud-dev", type=Path, required=True)
    parser.add_argument("--ud-test", type=Path)
    parser.add_argument("--development-only", action="store_true", help="Do not load, inspect, or evaluate held-out test documents")
    parser.add_argument("--extended-diagnostics", action="store_true", help="Run repeated development-only threshold and candidate-generation experiments")
    parser.add_argument("--marker-conditioned-role-frames", action="store_true", help="Use preposition-specific role frames; experimental and not enabled by default")
    parser.add_argument("--predicate-sense-experiment", action="store_true", help="Run train/dev-only calibrated PropBank roleset-conditioned role experiment; requires --development-only")
    parser.add_argument("--adverbial-attachment-experiment", action="store_true", help="Run one development-only ADV attachment experiment")
    parser.add_argument("--bare-xcomp-attachment-experiment", action="store_true", help="Run development-only markerless xcomp attachment comparison")
    parser.add_argument("--wordnet", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if not args.development_only and args.ud_test is None:
        parser.error("--ud-test is required unless --development-only is set")
    ud_paths = {"train": args.ud_train, "dev": args.ud_dev}
    if not args.development_only:
        ud_paths["test"] = args.ud_test
    sentences, alignment = load_propbank_ewt(ud_paths=ud_paths, archive_path=args.propbank_archive, include_test=not args.development_only)
    ud_train = read_conllu(args.ud_train)
    if not ud_train:
        raise ValueError("pinned UD EWT train split is empty")
    graph = WordNetLexicalGraph.from_gwn_lmf(args.wordnet, expected_version="2026")
    integrity = graph.integrity_report()
    if integrity["senses_missing_synset"] or integrity["synset_relations_missing_target"]:
        raise ValueError("Open English WordNet failed graph integrity validation")
    analyzer = EnglishLinguisticTransfer(graph=graph).fit(ud_train)
    report = {
        **evaluate(
            sentences, analyzer,
            include_test=not args.development_only,
            extended_diagnostics=args.extended_diagnostics,
            use_marker_conditioned_role_frames=args.marker_conditioned_role_frames,
            predicate_sense_experiment=args.predicate_sense_experiment,
            run_adverbial_attachment_experiment=args.adverbial_attachment_experiment,
            run_bare_xcomp_attachment_experiment=args.bare_xcomp_attachment_experiment,
        ),
        "alignment": alignment,
        "runtime": {
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
