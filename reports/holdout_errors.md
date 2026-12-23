# Misclassified tickets on the random hold-out

- hold-out rows: 71
- errors: 1

Sorted by model confidence: the top rows are the ones worth reading first,
because a confident mistake usually means label noise or genuinely
ambiguous text rather than a weak feature.

| # | true | predicted | confidence | text |
|---|------|-----------|-----------:|------|
| 2 | technical | billing | 0.464 | The invoice download button in the app does nothing. This is blocking my work. |

## Confusion buckets

- `technical -> billing`: 1