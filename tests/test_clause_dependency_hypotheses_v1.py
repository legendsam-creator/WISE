from wise_n.linguistic_transfer_v17 import (
    EnglishLinguisticTransfer,
    TransferToken,
)


def _tokens(text, specs):
    result = []
    cursor = 0
    for index, (surface, upos, lemma) in enumerate(specs):
        start = text.index(surface, cursor)
        end = start + len(surface)
        cursor = end
        result.append(TransferToken(
            index=index,
            surface=surface,
            lemma=lemma,
            upos=upos,
            start=start,
            end=end,
            morphology="unspecified",
            lemma_confidence=0.95,
            pos_confidence=0.95,
        ))
    return tuple(result)


def _clause_edges(text, specs):
    tokens = _tokens(text, specs)
    return tuple(
        item for item in EnglishLinguisticTransfer()._arguments(tokens)
        if item.relation in {"ccomp", "advcl", "csubj", "xcomp", "conj", "acl:relcl", "parataxis"}
    )


def test_generates_complement_clause_from_that_marker():
    text = "Researchers said that results improved."
    edges = _clause_edges(text, [
        ("Researchers", "PROPN", "researcher"),
        ("said", "VERB", "say"),
        ("that", "SCONJ", "that"),
        ("results", "NOUN", "result"),
        ("improved", "VERB", "improve"),
        (".", "PUNCT", "."),
    ])

    assert [(e.head_index, e.child_index, e.relation, e.marker) for e in edges] == [
        (1, 4, "ccomp", "that")
    ]


def test_generates_causal_adverbial_clause_from_because():
    text = "Researchers left because roads flooded."
    edges = _clause_edges(text, [
        ("Researchers", "PROPN", "researcher"),
        ("left", "VERB", "leave"),
        ("because", "SCONJ", "because"),
        ("roads", "NOUN", "road"),
        ("flooded", "VERB", "flood"),
        (".", "PUNCT", "."),
    ])

    assert [(e.head_index, e.child_index, e.relation, e.marker) for e in edges] == [
        (1, 4, "advcl", "because")
    ]


def test_initial_conditional_clause_points_to_matrix_predicate():
    text = "If roads flood, researchers leave."
    edges = _clause_edges(text, [
        ("If", "SCONJ", "if"),
        ("roads", "NOUN", "road"),
        ("flood", "VERB", "flood"),
        (",", "PUNCT", ","),
        ("researchers", "NOUN", "researcher"),
        ("leave", "VERB", "leave"),
        (".", "PUNCT", "."),
    ])

    assert [(e.head_index, e.child_index, e.relation, e.marker) for e in edges] == [
        (5, 2, "advcl", "if")
    ]


def test_initial_that_clause_is_marked_as_subject_clause():
    text = "That researchers left surprised observers."
    edges = _clause_edges(text, [
        ("That", "SCONJ", "that"),
        ("researchers", "NOUN", "researcher"),
        ("left", "VERB", "leave"),
        ("surprised", "VERB", "surprise"),
        ("observers", "NOUN", "observer"),
        (".", "PUNCT", "."),
    ])

    assert [(e.head_index, e.child_index, e.relation, e.marker) for e in edges] == [
        (3, 2, "csubj", "that")
    ]


def test_relative_clause_attaches_to_immediately_preceding_antecedent():
    text = "The pilot who arrived waved."
    edges = _clause_edges(text, [
        ("The", "DET", "the"),
        ("pilot", "NOUN", "pilot"),
        ("who", "PRON", "who"),
        ("arrived", "VERB", "arrive"),
        ("waved", "VERB", "wave"),
        (".", "PUNCT", "."),
    ])

    assert [(e.head_index, e.child_index, e.relation, e.marker) for e in edges] == [
        (1, 3, "acl:relcl", "who")
    ]


def test_infinitive_and_coordination_are_distinct_clause_relations():
    infinitive = _clause_edges("Researchers planned to evaluate data.", [
        ("Researchers", "NOUN", "researcher"),
        ("planned", "VERB", "plan"),
        ("to", "ADP", "to"),
        ("evaluate", "VERB", "evaluate"),
        ("data", "NOUN", "data"),
        (".", "PUNCT", "."),
    ])
    coordination = _clause_edges("Researchers tested and published results.", [
        ("Researchers", "NOUN", "researcher"),
        ("tested", "VERB", "test"),
        ("and", "CCONJ", "and"),
        ("published", "VERB", "publish"),
        ("results", "NOUN", "result"),
        (".", "PUNCT", "."),
    ])

    assert [(e.head_index, e.child_index, e.relation) for e in infinitive] == [
        (1, 3, "xcomp")
    ]
    assert [(e.head_index, e.child_index, e.relation) for e in coordination] == [
        (1, 3, "conj")
    ]


def test_ambiguous_that_after_noun_with_overt_subject_is_not_forced():
    text = "The claim that researchers left surprised me."
    edges = _clause_edges(text, [
        ("The", "DET", "the"),
        ("claim", "NOUN", "claim"),
        ("that", "SCONJ", "that"),
        ("researchers", "NOUN", "researcher"),
        ("left", "VERB", "leave"),
        ("surprised", "VERB", "surprise"),
        ("me", "PRON", "I"),
        (".", "PUNCT", "."),
    ])

    assert edges == ()



def test_relative_clause_does_not_attach_to_preposition_object_as_antecedent():
    text = "The pilot from Nairobi who arrived waved."
    edges = _clause_edges(text, [
        ("The", "DET", "the"),
        ("pilot", "NOUN", "pilot"),
        ("from", "ADP", "from"),
        ("Nairobi", "PROPN", "Nairobi"),
        ("who", "PRON", "who"),
        ("arrived", "VERB", "arrive"),
        ("waved", "VERB", "wave"),
        (".", "PUNCT", "."),
    ])

    assert edges == ()
