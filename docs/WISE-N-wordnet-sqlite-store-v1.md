# WISE Disk-Backed WordNet Store v1

## Purpose

The in-memory `WordNetLexicalGraph` is convenient for research, but loading all
lexical entries, senses, synsets and relations into Python dictionaries is not
a good default for a 2 GiB deployment. This module streams GWN-LMF XML into
indexed SQLite tables and retrieves only the requested records.

## Implementation

- Streaming XML and gzip XML import; one lexical-entry or synset subtree is
  processed and cleared at a time.
- Indexed lemma/POS, synset and relation lookups.
- Query methods for senses, synonyms, synsets, typed relations and bounded
  related-synset traversal.
- Returned `LexicalSense` records can feed `encode_lexical_sense_slot` directly,
  so only selected sense records need to enter the vector-symbolic working set.
- SQLite cache and mmap settings keep the application-side working set small.
- Metadata records the WordNet release and license.
- Raw task text is never stored; this is a lexical resource store.

## Limitations

This is an indexed lexical store, not a complete replacement for every
`WordNetLexicalGraph` method. It does not perform word-sense disambiguation,
contextual ranking, semantic reasoning or neural inference. The importer
requires a compatible GWN-LMF export and sufficient disk space. SQLite page
cache and OS page cache still consume memory and must be measured on target
hardware.

## Validation

The tests cover plain and gzip XML import, lemma/POS queries, synonym identity,
typed relation traversal, release mismatch rollback and database reuse
protection. Production promotion additionally requires import testing against
the full licensed OEWN release, result equivalence checks against the
in-memory graph, index/storage measurements and ARM64 peak-RSS profiling.
