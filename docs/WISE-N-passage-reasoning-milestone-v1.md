# WISE passage reasoning milestone v1

## Scope

This milestone adds a conservative question-answering layer over the shared
`DocumentMeaning` graph. It is not a general-purpose reading-comprehension
model and does not claim broad English competence.

## Contract

`PassageQuestionReasonerV1.answer(document, question)` returns a structured
`WISE.PassageAnswer.v1` result. An answer is emitted only when:
- the question predicate matches a predicate in a selected event;
- the predicate sense is resolved;
- the event is selected and asserted;
- the target semantic role is explicit;
- the answer mention has an exact source span;
- every referenced evidence ID exists in the source utterance.

The result includes the answer, exact source quote, document offsets and
supporting evidence IDs. More than one supported answer yields `ambiguous`.
Missing evidence, unresolved event readings, unresolved pronouns, and
unsupported causal/manner questions yield explicit abstention statuses.

Cross-sentence coreference candidates are not silently selected. A question
containing a pronoun is conservatively rejected until document-level
coreference resolution has its own validation gate.

## Supported first slice

- Who did a selected agent action?
- Who received or participated in an action?
- What participant filled a supported theme/patient/content role?

## Deliberate abstentions

- Why/how questions requiring causal or manner inference.
- Where/when without an explicit, validated location/time role.
- Unresolved pronouns and candidate-only cross-sentence references.
- Multiple competing answers.
- Unresolved predicates, non-asserted events, or missing evidence.

## Tests and evaluation

Synthetic tests exercise exact-span extraction, role-directed answers,
ambiguous/unsupported reasoning and abstention. These are contract tests, not
a human-authored generalization benchmark. A separate adjudicated passage QA
set is still required to measure exact answer accuracy, evidence precision,
coverage, selective risk, and abstention calibration across English genres.

No answer authorizes execution. No external facts are added to passage answers.
