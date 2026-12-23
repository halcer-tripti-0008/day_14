# Ambiguous stress set (tfidf_nb)

Hand-written tickets that could defensibly be routed to two queues. The set is
never used for training or hyper-parameter selection; it exists to show the
ceiling of a bag-of-words model and to make label ambiguity concrete.

- rows: 12
- accuracy: 0.833
- macro-F1: 0.812

```
class       precision   recall       f1  support
------------------------------------------------
account         1.000    1.000    1.000        3
billing         0.600    1.000    0.750        3
delivery        1.000    0.333    0.500        3
technical       1.000    1.000    1.000        3
------------------------------------------------
accuracy                          0.833       12
macro avg       0.900    0.833    0.812       12
weighted avg     0.900    0.833    0.812       12
```

## Misclassified stress tickets

Sorted by model confidence: the top rows are the ones worth reading first,
because a confident mistake usually means label noise or genuinely
ambiguous text rather than a weak feature.

| # | true | predicted | confidence | text |
|---|------|-----------|-----------:|------|
| 9 | delivery | billing | 0.836 | Order 48121 was charged twice and the parcel never arrived. |
| 10 | delivery | billing | 0.760 | The package for my subscription renewal is late again. |

## Confusion buckets

- `delivery -> billing`: 2