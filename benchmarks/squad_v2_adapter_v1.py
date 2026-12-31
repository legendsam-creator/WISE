"""Convert the official SQuAD 2.0 development JSON into WISE QA JSONL.

The official dev split is treated as validation, never as a final hidden test.
Plausible answers for unanswerable questions are intentionally ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wise_n.sentence_segmentation_v1 import segment_sentences

SOURCE = "Stanford SQuAD 2.0 crowdworker-authored questions over Wikipedia"
LICENSE = "CC BY-SA 4.0"
SCHEMA = "WISE.SQuAD2Adapter.v1"


def _question_type(question: str) -> str:
    first = question.strip().casefold().split(maxsplit=1)
    if not first:
        return "other"
    token = first[0].strip("¿?!.:,;")
    return token if token in {"who", "what", "when", "where", "why", "how"} else "other"


def convert(payload: dict) -> tuple[dict, ...]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("expected the official SQuAD JSON object with a data array")
    records = []
    seen_questions: set[str] = set()
    for article in payload["data"]:
        title = str(article.get("title", "")).strip()
        if not title:
            raise ValueError("SQuAD article is missing its title")
        for paragraph_index, paragraph in enumerate(article.get("paragraphs", [])):
            context = paragraph.get("context")
            qas = paragraph.get("qas")
            if not isinstance(context, str) or not context:
                raise ValueError(f"{title}: paragraph context is missing")
            if not isinstance(qas, list) or not qas:
                raise ValueError(f"{title}: paragraph has no questions")
            paragraph_key = hashlib.sha256(
                f"{title}\0{paragraph_index}\0{context}".encode("utf-8")
            ).hexdigest()[:20]
            sentence_spans = segment_sentences(context)
            if not sentence_spans:
                raise ValueError(f"{title}: paragraph has no segmentable sentences")
            questions = []
            for qa in qas:
                question_id = str(qa.get("id", "")).strip()
                question_text = str(qa.get("question", "")).strip()
                if not question_id or question_id in seen_questions:
                    raise ValueError("SQuAD question IDs must be present and unique")
                seen_questions.add(question_id)
                if not question_text:
                    raise ValueError(f"{question_id}: question text is missing")
                impossible = qa.get("is_impossible")
                if not isinstance(impossible, bool):
                    raise ValueError(f"{question_id}: is_impossible must be boolean")
                answers = qa.get("answers", [])
                if not isinstance(answers, list):
                    raise ValueError(f"{question_id}: answers must be a list")
                spans = []
                for answer in answers:
                    answer_text = answer.get("text")
                    answer_start = answer.get("answer_start")
                    if not isinstance(answer_text, str) or not answer_text:
                        raise ValueError(f"{question_id}: answer text is missing")
                    if isinstance(answer_start, bool) or not isinstance(answer_start, int):
                        raise ValueError(f"{question_id}: answer_start must be an integer")
                    answer_end = answer_start + len(answer_text)
                    if answer_start < 0 or answer_end > len(context):
                        raise ValueError(f"{question_id}: answer span is outside its context")
                    if context[answer_start:answer_end] != answer_text:
                        raise ValueError(f"{question_id}: answer offset does not match source text")
                    span = [answer_start, answer_end]
                    if span not in spans:
                        spans.append(span)
                if impossible and spans:
                    raise ValueError(f"{question_id}: unanswerable item has answer spans")
                if not impossible and not spans:
                    raise ValueError(f"{question_id}: answerable item has no answer spans")
                questions.append({
                    "question_id": question_id,
                    "text": question_text,
                    "question_type": _question_type(question_text),
                    "answerable": not impossible,
                    "gold_answer_spans": spans,
                })
            records.append({
                "document_id": f"squad2-dev-{paragraph_key}",
                "source": SOURCE,
                "source_license": LICENSE,
                "authorship": "human",
                "annotator_provenance": (
                    "SQuAD 2.0 crowdworkers; individual annotator IDs are not published"
                ),
                "annotation_status": "adjudicated",
                "genre": "Wikipedia encyclopedic prose",
                "split": "validation",
                "source_text": context,
                "utterances": [
                    {
                        "text": sentence.text,
                        "source_start": sentence.start,
                        "source_end": sentence.end,
                    }
                    for sentence in sentence_spans
                ],
                "paragraph_breaks": [],
                "questions": questions,
                "source_article": title,
            })
    if not records:
        raise ValueError("SQuAD input contains no paragraph records")
    return tuple(records)


def convert_file(source: Path, destination: Path) -> dict:
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = convert(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "schema": SCHEMA,
        "source_split": "SQuAD 2.0 dev",
        "wise_split": "validation",
        "documents": len(records),
        "questions": sum(len(record["questions"]) for record in records),
        "answerable": sum(
            question["answerable"] for record in records for question in record["questions"]
        ),
        "unanswerable": sum(
            not question["answerable"] for record in records for question in record["questions"]
        ),
        "raw_text_exported_to_summary": False,
        "source_license": LICENSE,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True,
                        help="Official dev-v2.0.json file")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert_file(args.input, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
