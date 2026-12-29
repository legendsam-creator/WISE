# WISE-N v0.6 — bounded relational logic and compositional transfer

## Research question

Can WISE infer reusable multi-hop relational concepts from separate labeled examples, represent negated path conditions, and combine independently learned components with AND, OR and NOT when it receives zero labeled examples of the final Boolean composition?

## Architecture

- PathStep describes one typed edge traversal.
- PathPattern describes a bounded sequence of typed traversals (up to three hops in this experiment).
- SignedPathPredicate expresses whether a path exists or does not exist.
- RelationalConceptInducer mines path signatures observed in the examples and builds a bounded conjunction that covers all positive examples and excludes the negative examples.
- LogicExpression provides explicit Boolean AND, OR and NOT composition.
- RelationalConceptLibrary stores independently induced concepts and composes them without joint labels.
- PathDecisionTree is a matched baseline that learns each component from the same component examples and path vocabulary, then uses the same Boolean composition.

The learner is not given the generator's path definitions. It only receives labeled relational graphs. The test expression is (alpha OR beta) AND NOT blocker; alpha, beta and blocker are each trained independently. The combined expression receives zero training examples. The component path sequences are present in their respective component training sets; the novel part is the final Boolean combination, not an unseen primitive relation sequence.

## Benchmark

Five independent seeds. For each seed:
- three component tasks, each with 72 positive and 72 negative graph examples;
- alpha is a three-hop typed path, beta is a two-hop typed path, and blocker is a separate two-hop typed path;
- a held-out environment with new IDs, varied distractor counts and all eight combinations of component truth values;
- 512 held-out examples per seed;
- exact rule recovery, accuracy, balanced accuracy, induction wall time, candidate vocabulary size and peak process RSS.

The path-tree baseline receives the same independently labeled component datasets and the same path vocabulary. Both learners compose component predictions with the same Boolean operator structure. No combined-label examples are supplied to either method.

## Limits

This is bounded symbolic relational induction over a fixed ontology, not a general language model or frontier intelligence. It searches paths observed in the training graphs and has a maximum depth of three in this run. It does not discover novel primitive relation meanings, learn arbitrary Boolean programs, support unbounded recursion, or establish that a model fits within a physical Raspberry Pi memory budget. The tree baseline is one matched learner, not a broad benchmark against all inductive-logic or Bayesian program-learning systems.

## Reproduction

python -m pip install -r requirements.txt
python -m pytest -q
python -m benchmarks.relational_logic_v06_benchmark
