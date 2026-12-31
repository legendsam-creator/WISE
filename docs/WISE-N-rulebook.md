# WISE rulebook: reasoning and planning without learning

WISE learns nothing on this route. Rules are written ahead of time, saved in
`wise_n/rulebook/*.rules`, tested, and run by `wise_n/rules_engine.py`
(standard library only).

## Use

```python
from wise_n.rules_engine import Rulebook, parse_facts

book = Rulebook.load()                       # every saved rule file
facts = parse_facts("kind(pingu, penguin).")
book.ask("needs(pingu, water)", facts)       # "yes"
book.ask("flies(pingu)", facts)              # "no"
book.explain("needs(pingu, water)", facts)   # the rules and facts used
book.plan("served(study)", house_facts, shortest=False)
```

`tests/test_rules_engine.py` has a complete `house_facts` example.

## What it does

| Ability | Behaviour |
|---|---|
| Answer | yes, no, unknown or conflict |
| Unknown word | refused (`UnknownSymbol`) |
| Explain | prints the rules and facts behind a conclusion |
| Plan | actions from any rule file can be chained for one goal |
| Gap | `missing_rule` names what no rule can produce |
| Limit | `budget` is reported separately from `impossible` |

## Route towards broader ability

The engine is general; the knowledge is only what is written down.

1. Give WISE a task.
2. It solves it, or reports an unknown word, a missing rule, no plan, or a spent budget.
3. A person (or an assistant working offline) writes the missing rule.
4. A test is added, every old test is rerun, and the rule is saved.

WISE does not learn in this loop; its author does. Breadth grows with the
rulebook. This is not general intelligence, and no evidence here shows that the
loop converges on it. Cyc is the long-running precedent for hand-written
common-sense rules and is worth studying before scaling the rulebook.

Writing rules needs care. In the first version the tea rule did not require a
cup, and WISE made tea in the kettle.

## Measured

Hosted x86-64, Python 3.13. Times vary by machine. The rules and tasks have the
same author, so none of this is an independent test.

- 1,000 random queries: the engine agreed with the existing evaluator on all.
- The three v0.6 concepts, saved as rules: 2,560 of 2,560 held-out cases, with no training.
- Tea in a locked study: shortest search 16 steps and 8,615 states; goal-directed 18 steps and 30 states.

Search cost with irrelevant objects added to the tea task (cap: 20,000 states):

| Irrelevant objects | Shortest search | Goal-directed search |
|---:|---|---|
| 0 | solved, 8,615 states, 4.4 s | solved, 30 states, 0.4 s |
| 2 | gave up at the cap | solved, 66 states, 1.4 s |
| 4 | gave up at the cap | solved, 134 states, 4.1 s |
| 8 | gave up at the cap | solved, 366 states, 23.1 s |

Saving rules removes learning time, not thinking time. Search cost is the main
limit on a small computer.

## Not included

- No English input. Facts and goals use rule syntax.
- No numbers or arithmetic, time, probability, or uncertainty beyond "unknown".
- Actions have certain effects and the whole world is visible.
- No physical Raspberry Pi test.

`main` does not include the v1.1 to v1.9 research branches. This branch was
built on `main` and does not use their code (for example the v1.4 Boolean
query route).
