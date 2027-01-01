# PropBank EWT Predicate-Role Selection Evaluation v1

## Status

**No-go for semantic-role selection.** The calibrated selector remains fail-closed and is not integrated as a runtime semantic-role promotion mechanism. The evaluation demonstrates that the current predicate-role candidate generator and ranking model do not meet the pre-registered 95% precision requirement.

Evaluation commit: `0924e445b46657fe9c608b448dbd9562732f0808`.

GitHub Actions:
- PropBank role-selection evaluation: run `53013289480` — success.
- Full repository regression and rulebook evaluation: run `53013289444` — success.

## Data and split integrity

The benchmark uses human-authored, predicate-specific PropBank EWT rolesets and argument spans from PropBank release commit `4abade0b53ce4a181e1d98b3518101c1a44d395a`, aligned to UD English EWT commit `491be069d36e378f67c29f183699eea88308ea42`. Both sources are licensed CC BY-SA 4.0; attribution and share-alike terms apply.

The official PropBank document partitions contain 540 train, 318 development and 316 test documents. After strict sentence alignment, the benchmark used:
- Training: 535 documents, 7,904 sentences and 22,606 predicates.
- Development: 275 documents, 1,323 sentences and 3,051 predicates.
- Test: 286 documents, 1,352 sentences and 2,795 predicates.

The official split lists have zero document overlap. The benchmark verifies token count, Penn XPOS sequence and exact compatibility with the WISE tokenizer before substituting UD surface tokens. It rejects mismatches rather than approximating them. No test documents were used for training or calibration. No raw text or document identifiers are exported.

Alignment exclusions include 4,067 WISE-tokenizer mismatches, 1,296 Penn POS mismatches, 494 predicate-marker alignment mismatches, 30 token-count mismatches, 112 unrecognized PropBank role labels and one missing UD sentence. A further 11,316 eight-field gold-skeleton rows are valid rows without predicate argument columns; they are reported separately and are not counted as malformed.

## Calibration contract

The selector:
- uses development documents only for calibration;
- requires at least 20 candidate examples and 10 independent validation documents;
- calibrates the Wilson lower confidence bound over independent source documents, counting a document as successful only when all selected candidates in that document are correct;
- considers only uniquely top-ranked, exact-match candidates;
- does not select backoff candidates or tied candidates;
- targets a 95% lower confidence bound;
- never maps PropBank ARG labels to generic thematic roles.

Candidate labels are used to evaluate parser-discovered candidates; gold spans do not generate candidates. The test partition is evaluated once with the frozen calibration policy.

## Results

Development calibration:
- 4,489 candidate rows across 1,892 groups.
- 1,708 eligible top exact-match groups across 214 documents.
- 722 correct candidate rows; row precision 42.27%.
- Only 25 of 214 documents had every selected candidate correct.
- Document-level Wilson lower bound: 8.04%.
- None of the 60 sample-eligible support thresholds met the 95% gate.
- The best sample-eligible threshold required support from 222 documents and retained 60 examples across 46 documents. Row precision was 60%, but the document-level lower bound was only 40.18%.

The development role-label breakdown also shows substantial errors: ARG0 row precision 50.52% (343/679), ARG1 46.15% (324/702), ARG2 21.67% (26/120), ARGM-LOC 8.06% (5/62) and ARGM-TMP 4.17% (2/48). Smaller role categories have limited sample sizes and should not be treated as reliable estimates.

Held-out test:
- 5,199 gold role instances.
- 4,363 generated candidate rows.
- Candidate coverage of gold role instances: 14.58%.
- 1,824 top candidate groups.
- Zero roles selected because calibration failed closed.
- Test precision and selective risk are undefined because there were no selected roles; they are not zero.

## Interpretation and next work

The immediate blockers are upstream of the abstention policy:
1. Candidate generation misses most gold role instances.
2. Candidate attachment and ranking are inaccurate even among eligible exact-match candidates.
3. Strict token/POS/predicate alignment excludes a substantial fraction of source material and needs separate diagnosis.

Do not lower the 95% precision target, reduce the independent-document gate, tune on test, map ARG labels to generic agent/patient/recipient roles, or promote these candidates into runtime semantic roles. The next experiments should isolate candidate-recall and attachment errors on development data, with held-out test reserved for a later frozen evaluation. Preserve evidence links and ambiguity throughout.
