# Feature vector inspection

vocabulary size: 329
document frequency of the 10 most common terms: [('please', 56), ('invoice', 50), ('also', 42), ('page', 31), ('thank', 30), ('case', 29), ('help', 28), ('asap', 28), ('team', 28), ('hi', 28)]

## ticket 0 (label: billing)
text: I need a copy of the invoice for my subscriptions renewal in March.
tokens: ['need', 'copy', 'invoice', 'subscription', 'renewal', 'march']
non-zero features: 6 / 329
top weighted features:
  march                  0.5823
  copy                   0.4170
  renewal                0.4170
  subscription           0.3624
  need                   0.3458
  invoice                0.2496

## ticket 1 (label: technical)
text: The dashboard takes more than 21 seconds to load every morning. Please help asap.
tokens: ['dashboard', 'take', '21', 'second', 'load', 'every', 'morning', 'please', 'help', 'asap']
non-zero features: 10 / 329
top weighted features:
  21                     0.4185
  dashboard              0.3405
  take                   0.3405
  second                 0.3405
  load                   0.3405
  every                  0.3311
  morning                0.3227
  help                   0.2381

## ticket 2 (label: billing)
text: I  was charged for a plan I cancelled last week, please reverse the transaction.
tokens: ['charged', 'plan', 'cancelled', 'last', 'week', 'please', 'reverse', 'transaction']
non-zero features: 8 / 329
top weighted features:
  reverse                0.4188
  transaction            0.4188
  week                   0.3877
  cancelled              0.3641
  plan                   0.3510
  charged                0.3155
  last                   0.3035
  please                 0.2268
