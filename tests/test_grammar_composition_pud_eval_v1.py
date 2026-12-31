from benchmarks.evaluate_grammar_composition_pud_v1 import (
    PUDSentence,
    _control_permissible_projection,
    _coordination_shared_projection,
    _relative_ref_projection,
    _is_attachment_relation,
    _attachment_family,
    load_pud_conllu,
)


def test_generic_acl_is_scored_separately_from_relative_clauses():
    assert _is_attachment_relation("acl")
    assert _is_attachment_relation("acl:part")
    assert _attachment_family("acl") == "adnominal_clauses"
    assert _attachment_family("acl:part") == "adnominal_clauses"
    assert _attachment_family("acl:relcl") == "relative_clauses"


def test_manual_basic_dependencies_project_relative_ref_candidate():
    sentence = PUDSentence(
        "pud-doc", "pud-relative", "The pilot who arrived waved.",
        ("The", "pilot", "who", "arrived", "waved", "."),
        ("the", "pilot", "who", "arrive", "wave", "."),
        ("DET", "NOUN", "PRON", "VERB", "VERB", "PUNCT"),
        (1, 4, 3, 1, -1, 4),
        ("det", "nsubj", "nsubj", "acl:relcl", "root", "punct"),
        (),
    )
    assert _relative_ref_projection(sentence) == {(1, 2, "ref")}


def test_manual_basic_dependencies_define_permissible_control_candidates():
    sentence = PUDSentence(
        "pud-doc", "pud-control", "The team persuaded researchers to leave.",
        ("The", "team", "persuaded", "researchers", "to", "leave", "."),
        ("the", "team", "persuade", "researcher", "to", "leave", "."),
        ("DET", "NOUN", "VERB", "NOUN", "PART", "VERB", "PUNCT"),
        (1, 2, -1, 2, 5, 2, 2),
        ("det", "nsubj", "root", "obj", "mark", "xcomp", "punct"),
        (),
    )
    assert _control_permissible_projection(sentence) == {
        (5, 1, "nsubj:xsubj"),
        (5, 3, "nsubj:xsubj"),
    }


def test_manual_basic_dependencies_project_coordination_shared_arguments():
    sentence = PUDSentence(
        "pud-doc", "pud-conj", "Researchers tested and published results.",
        ("Researchers", "tested", "and", "published", "results", "."),
        ("researcher", "test", "and", "publish", "result", "."),
        ("NOUN", "VERB", "CCONJ", "VERB", "NOUN", "PUNCT"),
        (1, -1, 3, 1, 3, 1),
        ("nsubj", "root", "cc", "conj", "obj", "punct"),
        (),
    )
    assert _coordination_shared_projection(sentence) == {(3, 0, "nsubj")}


def test_pud_loader_reads_doc_sentences_and_enhanced_graph(tmp_path):
    path = tmp_path / "tiny-pud.conllu"
    path.write_text(
        "# newdoc id = doc-1\n"
        "# sent_id = doc-1.1\n"
        "# text = She plans to leave.\n"
        "1\tShe\tshe\tPRON\tPRP\t_\t2\tnsubj\t2:nsubj\t_\n"
        "2\tplans\tplan\tVERB\tVBZ\t_\t0\troot\t0:root\t_\n"
        "3\tto\tto\tPART\tTO\t_\t4\tmark\t4:mark\t_\n"
        "4\tleave\tleave\tVERB\tVB\t_\t2\txcomp\t2:xcomp|2:nsubj:xsubj\t_\n"
        "5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_\n"
        "\n",
        encoding="utf-8",
    )
    rows = load_pud_conllu(path)
    assert len(rows) == 1
    assert rows[0].document_id == "doc-1"
    assert rows[0].sentence_id == "doc-1.1"
    assert rows[0].tokens == ("She", "plans", "to", "leave", ".")
    assert (1, 3, "nsubj:xsubj") in rows[0].enhanced
