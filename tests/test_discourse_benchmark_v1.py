from __future__ import annotations

from benchmarks.discourse_benchmark_v1 import (
    GoldMention,
    _entity_antecedents,
    _entity_events,
    _gold_clause_edges,
    parse_gum_conllu,
)


def test_entity_annotation_brackets_preserve_nested_open_close_order():
    events = _entity_events("(1-person-new-sssss-cf1-1-coref(2-object-new-nnnnn-cf2-1-sgl)2)1)")
    assert events == [
        ("open", "1", "person-new-sssss-cf1-1-coref"),
        ("open", "2", "object-new-nnnnn-cf2-1-sgl"),
        ("close_top", "", ""),
        ("close_id", "2", ""),
        ("close_id", "1", ""),
    ]


def test_gum_reader_extracts_document_mentions_quotes_sentence_type_and_clause_edges():
    raw = """# newdoc id = DOC_A
# sent_id = DOC_A-1
# s_type = decl
# text = Alice said "go".
1\tAlice\tAlice\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t2:nsubj\tEntity=(1-person-new-sssss-cf1-1-coref)
2\tsaid\tsay\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t0:root\t_
3\t"\t"\tPUNCT\t``\t_\t4\tpunct\t4:punct\tXML=<quote>
4\tgo\tgo\tVERB\tVB\tVerbForm=Inf\t2\tccomp\t2:ccomp\t_
5\t"\t"\tPUNCT\t''\t_\t4\tpunct\t4:punct\tXML=</quote>
6\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_

# sent_id = DOC_A-2
# s_type = q
# text = Did she leave?
1\tDid\tdo\tAUX\tVBD\tTense=Past|VerbForm=Fin\t3\taux\t3:aux\t_
2\tshe\tshe\tPRON\tPRP\tCase=Nom|Number=Sing|Person=3|PronType=Prs\t3\tnsubj\t3:nsubj\tEntity=(1-person-giv:act-sssss-cf1-1-ana)
3\tleave\tleave\tVERB\tVB\tVerbForm=Inf\t0\troot\t0:root\t_
4\t?\t?\tPUNCT\t.\t_\t3\tpunct\t3:punct\t_

# sent_id = DOC_A-3
# s_type = decl
# text = If it rains, we stay.
1\tIf\tif\tSCONJ\tIN\t_\t3\tmark\t3:mark\t_
2\tit\tit\tPRON\tPRP\tCase=Nom|Number=Sing|Person=3|PronType=Prs\t3\tnsubj\t3:nsubj\tEntity=(3-event-new-nnnnn-cf3-1-sgl)
3\trains\train\tVERB\tVBZ\tTense=Pres|VerbForm=Fin\t6\tadvcl\t6:advcl\t_
4\t,\t,\tPUNCT\t,\t_\t3\tpunct\t3:punct\t_
5\twe\twe\tPRON\tPRP\tCase=Nom|Number=Plur|Person=1|PronType=Prs\t6\tnsubj\t6:nsubj\t_
6\tstay\tstay\tVERB\tVBP\tTense=Pres|VerbForm=Fin\t0\troot\t0:root\t_
7\t.\t.\tPUNCT\t.\t_\t6\tpunct\t6:punct\t_
"""
    documents = parse_gum_conllu(raw)

    assert len(documents) == 1
    document = documents[0]
    assert document.document_id == "DOC_A"
    assert len(document.sentences) == 3
    assert [sentence.s_type for sentence in document.sentences] == ["decl", "q", "decl"]

    alice = next(item for item in document.mentions if item.entity_id == "1" and item.sentence_id == "DOC_A-1")
    she = next(item for item in document.mentions if item.entity_id == "1" and item.sentence_id == "DOC_A-2")
    assert alice.surface == "Alice"
    assert she.surface == "she"
    assert she.link_type == "ana"
    assert alice.link_type == "coref"

    first_sentence = document.sentences[0]
    assert [(item.kind, item.token_id) for item in first_sentence.quote_boundaries] == [
        ("open", 3), ("close", 5)
    ]

    edges = _gold_clause_edges(document.sentences[2])
    assert any(
        edge.head_token == 6 and edge.child_token == 3 and edge.relation == "advcl"
        for edge in edges
    )


def test_gum_reader_reports_unaligned_text_offsets_instead_of_inventing_spans():
    raw = """# newdoc id = DOC_B
# sent_id = DOC_B-1
# s_type = decl
# text = A word.
1\tA\t_\tDET\tDT\t_\t2\tdet\t2:det\t_
2\tword\tword\tNOUN\tNN\t_\t0\troot\t0:root\tEntity=(1-object-new-nnnnn-cf1-1-sgl)
3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_
"""
    doc = parse_gum_conllu(raw)[0]
    mention = doc.mentions[0]
    assert mention.surface == "word"
    assert mention.start_char == 2
    assert mention.end_char == 6



def test_prior_antecedent_order_uses_document_position_not_sentence_local_token_id():
    antecedent = GoldMention(
        mention_id="m-antecedent",
        entity_id="entity-1",
        entity_type="person",
        link_type="coref",
        sentence_id="DOC-1",
        sentence_index=0,
        start_token=12,
        end_token=12,
        start_char=0,
        end_char=5,
        surface="Alice",
    )
    anaphor = GoldMention(
        mention_id="m-anaphor",
        entity_id="entity-1",
        entity_type="person",
        link_type="ana",
        sentence_id="DOC-2",
        sentence_index=1,
        start_token=2,
        end_token=2,
        start_char=4,
        end_char=7,
        surface="she",
    )

    assert _entity_antecedents(anaphor, [antecedent, anaphor]) == {"m-antecedent"}
