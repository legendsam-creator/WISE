from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.system_v10 import WISENContextual


def training_rows():
    rows = []
    aliases = {
        "attr:blue": ["blue", "cobalt", "azure", "cerulean"],
        "attr:red": ["red", "crimson", "scarlet"],
        "attr:green": ["green", "jade", "emerald"],
        "attr:silver": ["silver", "metallic", "chrome"],
        "type:stone": ["stone", "rock", "boulder", "pebble"],
        "type:tree": ["tree", "oak", "cedar"],
        "type:device": ["device", "machine"],
        "type:guardian": ["guardian", "sentinel"],
        "type:tower": ["tower", "spire"],
        "rel:connected_to": ["connected", "touching", "linked", "joined"],
        "rel:protected_by": ["protected", "guarded", "shielding", "shielded"],
        "rel:adjacent_to": ["adjacent", "beside", "near"],
    }
    for label, words in aliases.items():
        for word in words:
            rows.extend([(word, label, "known example of " + word)] * 2)
    rows.extend([
        ("glimmerstone", "type:stone", "The glimmerstone was a hard mineral rock."),
        ("glimmerstone", "type:stone", "A glimmerstone is a small stone found outdoors."),
        ("ceruleaf", "attr:blue", "The ceruleaf colour looked blue in daylight."),
        ("ceruleaf", "attr:blue", "A ceruleaf object has a blue surface."),
        ("snarled", "rel:connected_to", "The cable snarled around the post and joined it."),
        ("snarled", "rel:connected_to", "The branches snarled together and became connected."),
    ])
    return rows


CASES = [
    ("Count the cobalt boulders touching crimson oaks.",
     ("count", "stone", "blue", (("connected_to", "tree", "red"),))),
    ("How many blue stones are linked to red trees?",
     ("count", "stone", "blue", (("connected_to", "tree", "red"),))),
    ("Find every scarlet oak adjacent to a jade machine.",
     ("list", "tree", "red", (("adjacent_to", "device", "green"),))),
    ("Show me blue pebbles that are joined with red cedars.",
     ("list", "stone", "blue", (("connected_to", "tree", "red"),))),
    ("Are there silver sentinels shielding green towers?",
     ("exists", "guardian", "silver", (("protected_by", "tower", "green"),))),
    ("List green devices beside silver guardians.",
     ("list", "device", "green", (("adjacent_to", "guardian", "silver"),))),
    ("Count the ceruleaf glimmerstones snarled to a scarlet oak.",
     ("count", "stone", "blue", (("connected_to", "tree", "red"),))),
    ("How many cobalt stones are there?",
     ("count", "stone", "blue", ())),
]


def signature(query):
    return (
        query.action, query.base_type, query.base_attribute,
        tuple((c.relation, c.target_type, c.target_attribute) for c in query.constraints),
    )


def main() -> None:
    lexicon = ContextualLexicon(training_rows(), min_support=2)
    system = WISENContextual(lexicon)
    successes = []
    failures = []
    for sentence, expected in CASES:
        try:
            actual = signature(system.interpret(sentence))
            (successes if actual == expected else failures).append({
                "instruction": sentence, "actual": actual, "expected": expected,
            })
        except Exception as exc:
            failures.append({"instruction": sentence, "error": f"{type(exc).__name__}: {exc}"})

    ambiguity_examples = [
        ("bank", "type:riverbank", "The river bank flooded after heavy rain."),
        ("bank", "type:riverbank", "Water from the stream eroded the bank."),
        ("bank", "type:financial_institution", "She deposited money at the bank."),
        ("bank", "type:financial_institution", "The bank approved a loan for her account."),
    ]
    ambiguity_model = ContextualLexicon(ambiguity_examples, min_support=2)
    ambiguity_checks = [
        ("The bank beside the river was muddy.", "type:riverbank"),
        ("She deposited cash at the bank.", "type:financial_institution"),
    ]
    ambiguity_correct = sum(
        ambiguity_model.resolve("bank", sentence).label == expected
        for sentence, expected in ambiguity_checks
    )
    unclear = ambiguity_model.resolve("bank", "I walked to the bank.")
    unknown_refused = False
    ambiguous_refused = False
    try:
        system.interpret("Count the cobalt stones connected to a crimson tree via quantum")
    except ValueError:
        unknown_refused = True
    try:
        ambiguity_model.resolve("bank", "I walked to the bank.")
        ambiguous_refused = unclear.label is None
    except ValueError:
        ambiguous_refused = True

    report = {
        "name": "WISE-N v1.0 contextual grounding research gate",
        "training": {
            "explicit_word_context_examples": lexicon.example_count,
            "learned_vocabulary": lexicon.vocabulary_size,
            "new_words_added_after_v0_9": ["glimmerstone", "ceruleaf", "snarled"],
            "trainable_neural_parameters": lexicon.trainable_neural_parameter_count,\n            "stored_count_values": lexicon.stored_count_values,
            "numpy_loaded": "numpy" in sys.modules,
        },
        "human_written_instruction_evaluation": {
            "examples": len(CASES),
            "exact_taskir": len(successes),
            "accuracy": len(successes) / len(CASES),
            "instructions": [item[0] for item in CASES],
            "failures": failures,
            "note": "Authored natural-language paraphrases, not independently collected or annotated corpus data.",
        },
        "contextual_ambiguity": {
            "two_senses_tested": 2,
            "correct_contextual_resolutions": ambiguity_correct,
            "unresolved_low_evidence_abstained": ambiguous_refused,
        },
        "uncertainty": {
            "unknown_content_word_refused": unknown_refused,
            "ambiguous_no_context_refused": ambiguous_refused,
        },
        "resource": {
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "hardware": "hosted Linux x86-64 process; not physical Raspberry Pi",
        },
        "limitations": [
            "The grammar is still a bounded shallow semantic parser, not unrestricted natural-language comprehension.",
            "Lexical learning is supervised from small explicit examples; it does not yet induce word meanings from raw unlabelled text.",
            "Context disambiguation is a sparse bag-of-context Naive Bayes model, not deep discourse reasoning.",
            "The evaluation instructions are authored by the project, not independently collected or annotated.",
            "No physical Raspberry Pi whole-device memory test was performed.",
        ],
    }
    if failures:
        raise AssertionError(f"human-written instruction failures: {failures}")
    if ambiguity_correct != len(ambiguity_checks):
        raise AssertionError("contextual ambiguity resolution failed")
    if not unknown_refused or not ambiguous_refused or report["training"]["numpy_loaded"]:
        raise AssertionError("uncertainty or no-neural-dependency check failed")
    output = Path("results/contextual_grounding_v10_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
