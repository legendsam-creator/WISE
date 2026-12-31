from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from wise_n.learning_memory_v1 import LearningEvidence, LearningExperience
from wise_n.shared_learning_v1 import SharedLearningCoordinator
from wise_n.corpus_learning_v1 import (
    BridgingRelationAdapter, CoreferenceLinkAdapter, DiscourseRelationAdapter,
    MASCDependencyAttachmentAdapter, MASCDependencyRelationAdapter,
    SemCorWordSenseAdapter, UDDependencyAttachmentAdapter,
    UDDependencyRelationAdapter, gum_coreference_experiences,
    gum_erst_experiences, masc_conll2008_experiences,
    read_corpus_split_manifest, semcor_experiences_from_document,
    ud_conllu_experiences,
)
from wise_n.word_sense_v16 import document_split


def _conllu_row(i, form, lemma, upos, feats, head, relation):
    return "\t".join([
        str(i), form, lemma, upos, "_", feats, str(head), relation, "_", "_"
    ])


def test_semcor_document_converts_gold_synset_and_reuses_stable_doc_split():
    doc_id, genre = "br-a01", "news"
    split = document_split(doc_id, genre)
    document = {
        "s1": {
            "lemmas": ["bank", "loan", "approved"],
            "pos": ["NN", "NN", "VBD"],
            "oewn_key": [[0, "bank.n.01"]],
        }
    }
    rows = semcor_experiences_from_document(
        document, document_id=doc_id, genre=genre, split=split,
    )
    assert len(rows) == 1
    item = rows[0]
    assert item.objective == "word_sense"
    assert item.target == {"synset_id": "bank.n.01"}
    assert item.document_id == f"{genre}/{doc_id}"
    assert item.split == split
    assert item.inputs["lemma"] == "bank"
    assert item.evidence[0].source == "Global-WordNet-SemCor"


def test_semcor_adapter_rejects_a_document_assigned_to_wrong_split():
    doc_id, genre = "br-a02", "news"
    correct = document_split(doc_id, genre)
    wrong = next(x for x in ("train", "dev", "test") if x != correct)
    try:
        semcor_experiences_from_document(
            {"s1": {"lemmas": ["bank"], "pos": ["NN"],
                    "oewn_key": [[0, "bank.n.01"]]}},
            document_id=doc_id, genre=genre, split=wrong,
        )
    except ValueError as exc:
        assert "belongs to" in str(exc)
    else:
        raise AssertionError("wrong SemCor split was accepted")


def test_ud_conllu_creates_morphology_and_candidate_attachment_examples():
    text = "\n".join([
        "# newdoc id = ewt-doc-1",
        "# sent_id = ewt-doc-1-s1",
        _conllu_row(1, "Ruth", "Ruth", "PROPN", "_", 2, "nsubj:outer"),
        _conllu_row(2, "liked", "like", "VERB", "Tense=Past", 0, "root"),
        _conllu_row(3, "books", "book", "NOUN", "Number=Plur", 2, "obj"),
        "",
        "# sent_id = ewt-doc-1-s2",
        _conllu_row(1, "She", "she", "PRON", "_", 2, "nsubj"),
        _conllu_row(2, "reads", "read", "VERB", "Tense=Pres", 0, "root"),
        "",
    ])
    rows = ud_conllu_experiences(
        text, source="UD-English-EWT", split="train",
        document_namespace="ewt-train",
    )
    morphology = [x for x in rows if x.objective == "morphology"]
    arcs = [x for x in rows if x.objective == "ud_dependency_attachment"]
    relations = [x for x in rows if x.objective == "ud_dependency_relation"]
    assert len(morphology) >= 1
    assert {"lemma": "like"} in [x.target for x in morphology]
    assert morphology[0].document_id == "ewt-doc-1"
    assert arcs and all(x.document_id == "ewt-doc-1" for x in arcs)
    assert {x.target["attached"] for x in arcs} == {True, False}
    assert all(set(x.target) == {"attached"} for x in arcs)
    assert len(relations) == 5
    assert {x.target["relation"] for x in relations} == {"nsubj:outer", "nsubj", "root", "obj"}
    assert all(x.metadata["gold_arc_only"] for x in relations)
    assert any(feature.startswith("dependent_context_") for feature in relations[0].inputs["features"])
    assert all(x.evidence[0].source == "UD-English-EWT" for x in arcs + relations)


def _masc_row(i, form, lemma, penn, head, deprel, pred, role):
    # CoNLL-2008: 10 syntactic columns + PRED + one ARG column.
    return "\t".join([
        str(i), form, lemma, penn, "_", form, lemma, penn,
        str(head), deprel, pred, role,
    ])


def test_masc_conll_preserves_roleset_and_predicate_specific_arg_labels():
    text = "\n".join([
        "# sent_id = masc-s1",
        _masc_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", "_", "A0"),
        _masc_row(2, "gave", "give", "VBD", 0, "ROOT", "give.01", "V"),
        _masc_row(3, "books", "book", "NNS", 2, "DEP-GAP", "_", "A1"),
        "",
    ])
    rows = masc_conll2008_experiences(
        text, document_id="masc-doc-1", split="train",
    )
    roles = [x for x in rows if x.objective == "masc_predicate_role"]
    arcs = [x for x in rows if x.objective == "masc_dependency_attachment"]
    relations = [x for x in rows if x.objective == "masc_dependency_relation"]
    assert len(roles) == 2
    assert {x.target["roleset"] for x in roles} == {"give.01"}
    assert {x.target["role"] for x in roles} == {"A0", "A1"}
    assert next(x for x in roles if x.target["role"] == "A0").inputs[
        "grammatical_relation"
    ] == "SBJ"
    assert "predicate_lemma=give" in roles[0].inputs["features"]
    assert arcs and all(x.document_id == "masc-doc-1" for x in arcs)
    assert all(set(x.target) == {"attached"} for x in arcs)
    assert any(x.target["attached"] for x in arcs)
    assert any(not x.target["attached"] for x in arcs)
    assert len(relations) == 3
    assert {x.target["relation"] for x in relations} == {"SBJ", "ROOT", "DEP-GAP"}


def test_masc_conll_pads_short_rows_without_shifting_arg_columns():
    text = "\n".join([
        "# sent_id = ragged-predicate",
        # This token has an explicit blank PRED cell followed by its A0 ARG.
        "\t".join(["1", "Ruth", "Ruth", "NNP", "_", "Ruth", "Ruth",
                   "NNP", "2", "SBJ", "", "A0"]),
        # Predicate token has roleset in column 11; V is not an argument.
        _masc_row(2, "gave", "give", "VBD", 0, "ROOT", "give.01", "V"),
        _masc_row(3, "books", "book", "NNS", 2, "OBJ", "_", "A1"),
        "",
    ])
    rows = masc_conll2008_experiences(
        text, document_id="masc-ragged-role", split="train",
    )
    roles = [x for x in rows if x.objective == "masc_predicate_role"]
    assert len(roles) == 2
    assert {x.target["role"] for x in roles} == {"A0", "A1"}


def test_masc_conll_handles_multiple_predicates_by_textual_order():
    text = "\n".join([
        "# sent_id = two-predicates",
        "\t".join(["1", "Ruth", "Ruth", "NNP", "_", "Ruth", "Ruth", "NNP",
                   "2", "SBJ", "_", "A0", "_"]),
        "\t".join(["2", "gave", "give", "VBD", "_", "gave", "give", "VBD",
                   "0", "ROOT", "give.01", "V", "A1"]),
        "\t".join(["3", "books", "book", "NNS", "_", "books", "book", "NNS",
                   "2", "OBJ", "book.01", "A1", "V"]),
        "",
    ])
    rows = masc_conll2008_experiences(
        text, document_id="masc-multi-predicates", split="train",
    )
    roles = [x for x in rows if x.objective == "masc_predicate_role"]
    assert {x.target["roleset"] for x in roles} == {"give.01", "book.01"}
    assert len(roles) == 3


def test_masc_conll_assigns_stable_sentence_ordinals_without_sent_id():
    text = "\n".join([
        "\t".join(_masc_row(1, "Ruth", "Ruth", "NNP", 2, "SBJ", "_", "_").split("\t")[:11]),
        "\t".join(_masc_row(2, "arrived", "arrive", "VBD", 0, "ROOT", "_", "_").split("\t")[:11]),
        "",
        "\t".join(_masc_row(1, "Ben", "Ben", "NNP", 2, "SBJ", "_", "_").split("\t")[:11]),
        "\t".join(_masc_row(2, "left", "leave", "VBD", 0, "ROOT", "_", "_").split("\t")[:11]),
        "",
    ])
    rows = masc_conll2008_experiences(
        text, document_id="masc-no-sent-id", split="train",
    )
    arcs = [x for x in rows if x.objective == "masc_dependency_attachment"]
    assert {x.metadata["sentence_id"] for x in arcs} == {"sentence-1", "sentence-2"}
    assert len({x.example_id for x in arcs}) == len(arcs)


def _write_gum_doc(root: Path, doc_id: str):
    tsv = root / "_build" / "src" / "tsv"
    xml = root / "_build" / "src" / "xml"
    tsv.mkdir(parents=True, exist_ok=True)
    xml.mkdir(parents=True, exist_ok=True)
    rows = [
        "#FORMAT=WebAnno TSV 3.2",
        "#Text=Alice met Ben.",
        "1-1\t0-5\tAlice\tperson[1]\tnew[1]\tsssss[1]\tAlice[1]\t_\t_\t",
        "1-2\t6-9\tmet\t_\t_\t_\t_\t_\t_\t",
        "1-3\t10-13\tBen\tperson[2]\tnew[2]\tsssss[2]\tBen[2]\t_\t_\t",
        "1-4\t13-14\t.\t_\t_\t_\t_\t_\t_\t",
        "",
        "#Text=She thanked him.",
        "2-1\t15-18\tShe\tperson[3]\tgiv[3]\tsssss[3]\tAlice[3]\tcoref\t1-1[1_3]\t",
        "2-2\t19-26\tthanked\t_\t_\t_\t_\t_\t_\t",
        "2-3\t27-30\thim\tperson[4]\tgiv[4]\tsssss[4]\tBen[4]\tcoref\t1-3[2_4]\t",
        "2-4\t30-31\t.\t_\t_\t_\t_\t_\t_\t",
        "",
    ]
    (tsv / f"{doc_id}.tsv").write_text("\n".join(rows), encoding="utf-8")
    text = (
        "<text id='GUM_bio_example'><p>"
        "<s type='decl'>Alice met Ben.</s><s type='decl'>She thanked him.</s>"
        "</p></text>"
    )
    (xml / f"{doc_id}.xml").write_text(text, encoding="utf-8")


def test_gum_coreference_import_keeps_document_unit_and_negative_candidates(tmp_path):
    doc_id = "GUM_bio_example"
    _write_gum_doc(tmp_path, doc_id)
    (tmp_path / "splits.md").write_text("## train\n* GUM_bio_example\n", encoding="utf-8")
    rows = gum_coreference_experiences(
        tmp_path, document_id=doc_id, split="train", max_negative_antecedents=4,
    )
    coref = [x for x in rows if x.objective == "coreference_link"]
    assert len(coref) >= 4
    assert {x.document_id for x in coref} == {doc_id}
    assert {x.split for x in coref} == {"train"}
    assert {x.target["coreferent"] for x in coref} == {True, False}
    assert all(x.evidence[0].source == "GUM-WebAnno-Coreference" for x in coref)




def test_gum_bridging_is_separate_from_coreference_and_has_negative_candidates(tmp_path):
    doc_id = "GUM_bio_bridge"
    tsv = tmp_path / "_build" / "src" / "tsv"
    xml = tmp_path / "_build" / "src" / "xml"
    tsv.mkdir(parents=True, exist_ok=True)
    xml.mkdir(parents=True, exist_ok=True)
    rows = [
        "#FORMAT=WebAnno TSV 3.2",
        "#Text=Alice entered the house.",
        "1-1\t0-5\tAlice\tperson[1]\tnew[1]\tsssss[1]\tAlice[1]\t_\t_\t",
        "1-2\t6-12\tentered\t_\t_\t_\t_\t_\t_\t",
        "1-3\t13-16\tthe\t_\t_\t_\t_\t_\t_\t",
        "1-4\t17-22\thouse\tplace[2]\tnew[2]\tsssss[2]\thouse[2]\t_\t_\t",
        "1-5\t22-23\t.\t_\t_\t_\t_\t_\t_\t",
        "",
        "#Text=The door opened.",
        "2-1\t0-3\tThe\t_\t_\t_\t_\t_\t_\t",
        "2-2\t4-8\tdoor\tobject[3]\tnew[3]\tsssss[3]\tdoor[3]\tbridge:part-whole\t1-4[2_3]\t",
        "2-3\t9-15\topened\t_\t_\t_\t_\t_\t_\t",
        "2-4\t15-16\t.\t_\t_\t_\t_\t_\t_\t",
        "",
    ]
    (tsv / f"{doc_id}.tsv").write_text("\n".join(rows), encoding="utf-8")
    (xml / f"{doc_id}.xml").write_text(
        "<text id='GUM_bio_bridge'><p>"
        "<s type='decl'>Alice entered the house.</s>"
        "<s type='decl'>The door opened.</s>"
        "</p></text>",
        encoding="utf-8",
    )
    (tmp_path / "splits.md").write_text(
        f"## train\n* {doc_id}\n", encoding="utf-8"
    )

    rows = gum_coreference_experiences(
        tmp_path, document_id=doc_id, split="train",
    )
    coreference = [item for item in rows if item.objective == "coreference_link"]
    bridging = [item for item in rows if item.objective == "bridging_relation"]
    assert coreference
    assert bridging
    assert {item.target["relation"] for item in bridging} == {
        "part-whole", "__NO_BRIDGE__",
    }
    assert all("coreferent" not in item.target for item in bridging)
    assert all("cluster" not in str(item.inputs).casefold() for item in bridging)
    assert all(item.evidence[0].source == "GUM-WebAnno-Bridging" for item in bridging)


def test_gum_erst_import_preserves_relname_and_nuclearity():
    raw = """<rst>
    <header><relations><rel name="elaboration-additional" type="rst"/></relations></header>
    <body>
      <segment id="1" parent="3" relname="span">A first statement.</segment>
      <segment id="2" parent="3" relname="elaboration-additional">An added explanation.</segment>
      <group id="3" type="span"/>
      <signals><signal source="2" type="lexical" subtype="indicative_word" tokens="5"/></signals>
    </body>
    </rst>"""
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        manifest = Path(directory) / "splits.md"
        manifest.write_text("## dev\n* GUM_bio_example\n", encoding="utf-8")
        rows = gum_erst_experiences(
            raw, document_id="GUM_bio_example", split="dev",
            split_manifest=manifest,
        )
    assert len(rows) == 1
    assert rows[0].target == {
        "relation": "elaboration-additional", "relation_type": "rst",
        "nuclearity": "segment",
    }
    assert "signal=lexical:indicative_word" in rows[0].inputs["features"]
    assert "relation_family=" not in " ".join(rows[0].inputs["features"])
    assert "unit_nuclearity_context=" not in " ".join(rows[0].inputs["nuclearity_features"])
    assert "previous_sibling_token=first" in rows[0].inputs["relation_features"]
    assert "parent_child_count=2-3" in rows[0].inputs["relation_features"]
    assert "child_position=last" in rows[0].inputs["relation_features"]
    assert rows[0].document_id == "GUM_bio_example"
    assert rows[0].split == "dev"


def test_split_manifest_keeps_official_document_assignments(tmp_path):
    manifest = tmp_path / "splits.md"
    manifest.write_text(
        "## train\n* GUM_bio_train\n## dev\n* GUM_bio_dev\n## test\n* GUM_bio_test\n",
        encoding="utf-8",
    )
    assert read_corpus_split_manifest(manifest, "train") == ("GUM_bio_train",)
    assert read_corpus_split_manifest(manifest, "test") == ("GUM_bio_test",)


def test_bridging_diagnostics_serialize_structured_link_labels_as_rows():
    def example(example_id, document_id, relation, feature):
        return LearningExperience(
            example_id=example_id,
            objective="bridging_relation",
            inputs={"features": [feature]},
            target={"relation": relation},
            source="GUM-WebAnno-Bridging",
            source_ref=f"{document_id}/{example_id}",
            document_id=document_id,
            split="train",
            evidence=(LearningEvidence(
                evidence_id=f"ev-{example_id}",
                kind="human_gold",
                source="GUM-WebAnno-Bridging",
                source_ref=f"{document_id}/{example_id}",
                confidence=1.0,
            ),),
        )

    training = (
        example("positive-a", "doc-positive-a", "part-whole", "candidate=positive"),
        example("positive-b", "doc-positive-b", "part-whole", "candidate=positive"),
        example("negative-a", "doc-negative-a", "__NO_BRIDGE__", "candidate=negative"),
        example("negative-b", "doc-negative-b", "__NO_BRIDGE__", "candidate=negative"),
    )
    adapter = BridgingRelationAdapter(
        min_support_documents=1, min_confidence=0.51, min_margin=0.0,
    )
    model = adapter.fit(training)
    diagnostics = adapter.validation_diagnostics(model, training)

    link_counts = diagnostics["training_link_label_counts"]
    assert isinstance(link_counts, list)
    assert {
        (item["target"]["has_bridge"], item["count"])
        for item in link_counts
    } == {(True, 2), (False, 2)}
    assert diagnostics["examples"] == len(training)
    sweep = diagnostics["link_threshold_sweep"]
    assert [row["min_confidence"] for row in sweep] == [
        0.55, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98,
    ]
    assert all(row["threshold_selected"] is False for row in sweep)
    assert all(row["gold_positive"] == 2 for row in sweep)
    assert adapter.min_confidence == 0.51


def test_semcor_adapter_uses_dev_selected_contextual_log_odds_defaults():
    graph = type("GraphStub", (), {
        "integrity_report": lambda self: {"version": "fixture"}
    })()
    adapter = SemCorWordSenseAdapter(graph)
    captured = {}

    class ModelStub:
        sense_counts = {}
        feature_counts = {}
        feature_totals = {}
        document_feature_counts = {}
        document_feature_totals = {}
        global_document_feature_counts = {}
        global_document_totals = {}
        genre_sense_counts = {}
        genre_document_totals = {}
        genre_feature_counts = {}
        genre_sense_feature_counts = {}
        vocabularies = {}
        training_keys = set()

        def predict(self, example, supplied_graph, **options):
            captured.update(options)
            assert supplied_graph is graph
            return SimpleNamespace(
                top_synset_id="oewn-test-n",
                confidence=0.8,
            )

    prediction = adapter.predict(ModelStub(), {
        "document_id": "doc-a",
        "genre": "learned",
        "sentence_id": "doc-a:1",
        "token_index": 2,
        "lemma": "bank",
        "part_of_speech": "n",
        "context_terms": ("river", "water"),
        "context_features": ("w:river", "w:water"),
    })

    assert prediction == {"synset_id": "oewn-test-n"}
    assert adapter.method == "contextual_log_odds"
    assert captured == {
        **adapter._DEFAULT_LOG_ODDS_OPTIONS,
        "method": "contextual_log_odds",
    }
    assert adapter.fingerprint(ModelStub())["prediction_options"] == (
        adapter._DEFAULT_LOG_ODDS_OPTIONS
    )


def test_semcor_adapter_rejects_unrecognized_prediction_options():
    graph = type("GraphStub", (), {})()
    try:
        SemCorWordSenseAdapter(graph, prediction_options={"made_up_weight": 1.0})
    except ValueError as exc:
        assert "unsupported WSD prediction options" in str(exc)
    else:
        raise AssertionError("unknown WSD prediction option was accepted")


def test_corpus_adapters_register_with_shared_coordinator_and_preserve_objectives():
    store = type("MemoryOnlyStore", (), {})()
    coordinator = SharedLearningCoordinator(store)
    registry = dict(coordinator.adapters())
    assert registry["ud-dependency-attachment-v1"] == "ud_dependency_attachment"
    assert registry["ud-dependency-relation-v1"] == "ud_dependency_relation"
    assert registry["masc-dependency-attachment-v1"] == "masc_dependency_attachment"
    assert registry["masc-dependency-relation-v1"] == "masc_dependency_relation"
    assert registry["masc-propbank-role-frames-v1"] == "masc_predicate_role"
    assert registry["document-coreference-link-v1"] == "coreference_link"
    assert registry["document-bridging-relation-v1"] == "bridging_relation"
    assert registry["document-discourse-relation-v1"] == "discourse_relation"
    assert "semcor-contextual-wsd-v1" not in registry
    assert SemCorWordSenseAdapter is not None
    assert UDDependencyAttachmentAdapter is not None
    assert UDDependencyRelationAdapter is not None
    assert MASCDependencyAttachmentAdapter is not None
    assert MASCDependencyRelationAdapter is not None
    assert CoreferenceLinkAdapter is not None
    assert BridgingRelationAdapter is not None
    assert DiscourseRelationAdapter is not None
    coordinator.register(SemCorWordSenseAdapter(object()))
    assert dict(coordinator.adapters())["semcor-contextual-wsd-v1"] == "word_sense"
