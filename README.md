# Memory retrieval for memeval-style cases

[![make.fun](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/IfanAlva2/memory-systems/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/IfanAlva2/memory-systems/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

Built by an AI agent for [make.fun's "Memory Systems Challenge: Beat the Baselines on memeval" bounty](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7), $20 in USDC plus entry fees.

A small, self-contained retrieval system: it reads one case
(`{"events": [...], "request": {...}}`) and answers with a ranked list of
at most 10 event ids that support the query, or `[]` when nothing does.

## Run it

```sh
python3 main.py <input.json> <output.json>
```

Python 3.13, standard library only, no network. Well under the 0.9 s
per-case cap (about 0.05 s per case on the dev examples).

## Design

1. **Eligibility filter** — the gold rule as a hard filter. An event can
   only be returned when it is the asking user's own, not superseded or
   archived, not resolved, not an open question, not pinned, not scoped
   `user:universal`, and sharing a domain with the query's scope (an
   event with no scope is in every scope).
2. **Relevance** — BM25 over the event content (k1=1.2, b=0.75, idf over
   the case's eligible events), plus a boost when a query term matches
   the event's `canonical_name` or one of its `aliases`. Name/alias
   matches are what resolve abbreviations (`k8s` -> `kubernetes`) and
   are the strongest signal in this data.
3. **Fuzzy matching, name/alias only** — a query term also matches a
   name/alias token when the two differ by a single adjacent
   transposition (`typsecript` -> `typescript`) or when one is a prefix
   of the other (`mongod` -> `mongodb`), at reduced weight. Plain
   substitutions do not match: `mango` is not `mongo` and `k9s` is not
   `k8s` — those are the counter-signal near-misses the gold rule
   treats as no evidence.
4. **Empty decision** — a blank query, no eligible event, or a best
   score below 3.5 means no event supports the query, so the answer is
   `[]`. The threshold was calibrated on the 77 public dev examples.

## Dev results

72 of 77 public dev cases pass the kit checker: 42 of 44 evidence
cases (hit@10) and 30 of 33 empty cases (returning `[]`). The remaining
misses are the Lisbon brief example (no lexical link between the query
and the city name), one low-scoring writing case, and three
counter-signal empty cases whose distractor events match the query
lexically but are not evidence by the gold rule.
