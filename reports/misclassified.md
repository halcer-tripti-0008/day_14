# Misclassified tickets (Task C error analysis)

Source: out-of-fold predictions (5-fold CV, seed 42) - every ticket below
was classified by a model that never saw it, so these are in-distribution
errors, not artefacts of one lucky split.

- out-of-fold accuracy: 0.996
- out-of-fold macro-F1: 0.993
- errors: 1 of 283 tickets

Sorted by model confidence: the top rows are the ones worth reading first,
because a confident mistake usually means label noise or genuinely
ambiguous text rather than a weak feature.

| # | true | predicted | confidence | text |
|---|------|-----------|-----------:|------|
| 231 | delivery | account | 0.444 | Please change the delivery address for order 18220 before it ships. I also need to update the address on my account. |

## Confusion buckets

- `delivery -> account`: 1