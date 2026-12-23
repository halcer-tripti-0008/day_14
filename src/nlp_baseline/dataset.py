"""Deterministic synthetic ticket corpus for the Day 14 project.

No real ticket export was provided with the brief, so the corpus is generated
from templates with a fixed seed.  Two properties matter for the assignment:

* **Reproducible** - the same seed always yields byte-identical rows, which is
  what makes the reported baseline reproducible (acceptance criterion 4).
* **Realistically dirty** - the raw file deliberately contains empty
  descriptions, very short descriptions, exact duplicates, a missing label and
  two pairs of identical text with *different* labels, so Task A (the audit)
  and the error analysis in Task C have something real to find.

Class proportions are deliberately imbalanced (billing is the majority queue),
because that is what makes the metric choice interesting.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .preprocessing import Preprocessor

CLASSES: Sequence[str] = ("account", "billing", "delivery", "technical")

#: majority -> minority.  Chosen to mimic a real support queue.
DEFAULT_CLASS_SIZES: Dict[str, int] = {
    "billing": 120,
    "technical": 90,
    "account": 45,
    "delivery": 30,
}

TEMPLATES: Dict[str, List[str]] = {
    "billing": [
        "I was charged twice for order {order} in {month}. Please refund the duplicate charge.",
        "My invoice for {month} shows {amount} dollars but my plan costs {amount2} dollars.",
        "The payment for order {order} failed but the money was still deducted from my card.",
        "I need a copy of the invoice for my subscription renewal in {month}.",
        "Why did my monthly bill increase from {amount} to {amount2} dollars?",
        "Please update the credit card on file for the billing profile of account {account}.",
        "The coupon code {code} was not applied to my last invoice.",
        "I want to switch my billing cycle from monthly to annual.",
        "I was charged for a plan I cancelled last week, please reverse the transaction.",
        "Where can I download receipts for the last three months?",
    ],
    "technical": [
        "The app crashes when I upload a file larger than {size} MB.",
        "The login page returns error 500 after I enter my password.",
        "Sync between the desktop and mobile app stopped working since the last update.",
        "The dashboard takes more than {num} seconds to load every morning.",
        "Exporting the report to CSV produces an empty file.",
        "The API returns 401 unauthorized even with a valid token.",
        "Push notifications are not delivered to my phone anymore.",
        "Audio is distorted during video calls on version {version}.",
        "The browser shows a blank white screen after sign in.",
        "Search results are missing items that still exist in my library.",
    ],
    "account": [
        "I cannot reset my password, the reset email never arrives.",
        "Please change the email address linked to my profile.",
        "I want to enable two factor authentication on my account.",
        "Remove a teammate from our workspace and transfer ownership to me.",
        "My account was locked after too many failed login attempts.",
        "How do I merge two accounts that use different email addresses?",
        "Please update my display name and profile picture.",
        "I need to add a new admin user to the organization.",
        "The verification link in the signup email has expired.",
        "Delete my account and all personal data associated with it.",
    ],
    "delivery": [
        "My parcel for order {order} has not arrived after {num} days.",
        "The tracking page says delivered but nothing was received.",
        "The package arrived damaged, the box was crushed.",
        "Please change the delivery address for order {order} before it ships.",
        "The shipment is stuck at the sorting facility for a week.",
        "I received the wrong item in my delivery.",
        "Please schedule a redelivery for Saturday morning.",
        "The courier left the package at the wrong door.",
        "Order {order} was marked as returned but I never sent it back.",
        "The estimated delivery date keeps changing every day.",
    ],
}

#: Templates that intentionally straddle two queues.  They are the source of
#: most irreducible errors in the error analysis, exactly like real tickets.
AMBIGUOUS_TEMPLATES: Dict[str, List[str]] = {
    "billing": [
        "I cancelled my subscription but the delivery fee was still charged on my invoice.",
        "The refund for the returned parcel never arrived on my card.",
        "The delivery fee on my invoice does not match the shipping confirmation.",
        "I paid for express delivery but was billed for standard shipping.",
    ],
    "technical": [
        "I cannot open the billing portal, the page keeps loading forever.",
        "The payment page shows an error when I try to update my card.",
        "Your payment gateway times out whenever I check out.",
        "The invoice download button in the app does nothing.",
    ],
    "account": [
        "I cannot access the account that holds all my invoices.",
        "The login email for my account no longer exists.",
        "My billing account and my workspace account are not linked.",
        "I need to change the owner of the subscription to another user.",
    ],
    "delivery": [
        "The order was charged twice and the parcel never arrived, I want a refund.",
        "The package for my subscription renewal is late again.",
        "The courier says the address on the invoice is incomplete.",
        "My subscription box was charged but never shipped.",
    ],
}

#: Short second-issue clauses.  About a fifth of tickets get one appended, which
#: mirrors reality: a ticket is filed in the queue of its *primary* intent while
#: the body also mentions a second problem from another queue.  This is what
#: makes the corpus hard enough for the error analysis to be worth doing.
SECONDARY_ISSUES: Dict[str, List[str]] = {
    "billing": [
        "The invoice PDF also fails to download from the app.",
        "The payment page also returns an error when I retry.",
        "I also cannot log in to check the invoice.",
    ],
    "technical": [
        "The app also charged me twice for the export.",
        "I also need the invoice for the failed upload.",
        "My account was also locked while I was testing this.",
    ],
    "account": [
        "The reset email also mentions a billing problem.",
        "I also need the invoice attached to the new login.",
        "The verification page also crashes on my phone.",
    ],
    "delivery": [
        "The courier also lost the invoice for the parcel.",
        "The tracking page also shows a payment error.",
        "I also need to update the address on my account.",
    ],
}

#: A fixed, hand-written stress set of genuinely ambiguous tickets.
#:
#: The random hold-out measures generalisation; this set measures the ceiling.
#: Every ticket below could defensibly be routed to two queues, so it exists to
#: make the error analysis concrete and to document the model's real limits.
#: It is never used for training or for hyper-parameter selection.
AMBIGUOUS_STRESS_SET: List[Dict[str, str]] = [
    {
        "ticket_id": "S001",
        "description": "The parcel was returned last week but the refund is still not on my invoice.",
        "label": "billing",
    },
    {
        "ticket_id": "S002",
        "description": "I was charged a delivery fee for a package that never arrived.",
        "label": "billing",
    },
    {
        "ticket_id": "S003",
        "description": "My subscription renewed but the payment receipt shows a different amount.",
        "label": "billing",
    },
    {
        "ticket_id": "S004",
        "description": "The payment page crashes when I try to update my card details.",
        "label": "technical",
    },
    {
        "ticket_id": "S005",
        "description": "I cannot open the billing portal, it keeps loading forever.",
        "label": "technical",
    },
    {
        "ticket_id": "S006",
        "description": "The login screen returns error 500 for my account.",
        "label": "technical",
    },
    {
        "ticket_id": "S007",
        "description": "I cannot access the account that holds all my invoices.",
        "label": "account",
    },
    {
        "ticket_id": "S008",
        "description": "The email linked to my billing profile no longer exists.",
        "label": "account",
    },
    {
        "ticket_id": "S009",
        "description": "Please merge my two logins, one is locked after failed attempts.",
        "label": "account",
    },
    {
        "ticket_id": "S010",
        "description": "Order 48121 was charged twice and the parcel never arrived.",
        "label": "delivery",
    },
    {
        "ticket_id": "S011",
        "description": "The package for my subscription renewal is late again.",
        "label": "delivery",
    },
    {
        "ticket_id": "S012",
        "description": "I returned the item but the courier never picked it up.",
        "label": "delivery",
    },
]

PREFIXES = ["", "", "", "", "", "Hi team, ", "Urgent: "]
SUFFIXES = ["", "", "", "", "", " Thanks.", " Please help asap.", " This is blocking my work."]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "September", "October", "November"]
CODES = ["SAVE10", "WELCOME5", "BLACKFRIDAY", "LOYAL20", "TRIAL30"]
VERSIONS = ["4.1.0", "4.2.1", "5.0.0", "3.9.7"]

#: Morphological variants used to make the corpus look like real free text.
#: Without this the templates would always use one word form, and stemming /
#: lemmatization would have nothing to do (the preprocessing comparison would
#: be a meaningless tie).
WORD_FORMS: Dict[str, List[str]] = {
    "invoice": ["invoice", "invoices", "invoiced"],
    "charge": ["charge", "charged", "charges", "charging"],
    "crash": ["crash", "crashes", "crashed", "crashing"],
    "package": ["package", "packages"],
    "parcel": ["parcel", "parcels"],
    "payment": ["payment", "payments"],
    "refund": ["refund", "refunds", "refunded"],
    "reset": ["reset", "resets", "resetting"],
    "error": ["error", "errors"],
    "upload": ["upload", "uploads", "uploaded", "uploading"],
    "subscription": ["subscription", "subscriptions"],
    "delivery": ["delivery", "deliveries"],
    "notification": ["notification", "notifications"],
    "attempt": ["attempt", "attempts"],
}


def _slots(rng: random.Random) -> Dict[str, object]:
    amount = rng.randint(9, 99)
    return {
        "order": f"{rng.randint(10000, 99999)}",
        "month": rng.choice(MONTHS),
        "amount": amount,
        "amount2": amount + rng.choice([5, 10, 15, 20]),
        "size": rng.choice([10, 25, 50, 100, 250]),
        "num": rng.randint(2, 30),
        "code": rng.choice(CODES),
        "version": rng.choice(VERSIONS),
        "account": f"ACC-{rng.randint(1000, 9999)}",
    }


def _decorate(text: str, rng: random.Random) -> str:
    """Add the kind of cosmetic noise real tickets have (case, spacing, tails)."""
    decorated = f"{rng.choice(PREFIXES)}{text}{rng.choice(SUFFIXES)}"
    if rng.random() < 0.15:
        decorated = decorated.replace(" ", "  ", 1)
    if rng.random() < 0.10:
        words = decorated.split(" ")
        position = rng.randrange(len(words))
        words[position] = words[position].upper()
        decorated = " ".join(words)
    return decorated


def _vary_word_forms(text: str, rng: random.Random) -> str:
    """Swap one content word for a morphological variant ("invoice" -> "invoiced")."""
    present = [stem for stem in WORD_FORMS if stem in text.lower()]
    if not present:
        return text
    stem = rng.choice(present)
    form = rng.choice(WORD_FORMS[stem])
    return text.replace(stem, form, 1)


def _generate_class_rows(label: str, count: int, rng: random.Random, seen: set) -> List[Dict[str, str]]:
    """Generate ``count`` unique tickets for one label.

    Uniqueness is checked on *normalized* tokens (the same key the audit uses),
    so the only duplicates in the corpus are the ones injected on purpose.
    Templates without placeholders are repeated with a case reference appended.
    """
    preprocessor = Preprocessor()
    rows: List[Dict[str, str]] = []
    # ambiguous templates are repeated twice, so roughly 20% of each queue is
    # deliberately confusable with a neighbouring queue
    templates = TEMPLATES[label] * 3 + AMBIGUOUS_TEMPLATES[label] * 2
    position = 0
    attempts = 0

    while len(rows) < count:
        attempts += 1
        if attempts > 20000:  # pragma: no cover - safety valve
            raise RuntimeError("could not generate unique tickets")
        template = templates[position % len(templates)]
        position += 1
        text = template.format(**_slots(rng))
        if rng.random() < 0.22:
            text = f"{text} {rng.choice(SECONDARY_ISSUES[label])}"
        if rng.random() < 0.45:
            text = _vary_word_forms(text, rng)
        text = _decorate(text, rng)
        key = " ".join(preprocessor.transform_document(text))
        if key in seen:
            text = f"{text.rstrip('.')} Case C-{rng.randint(10000, 99999)}."
            key = " ".join(preprocessor.transform_document(text))
            if key in seen:
                continue
        seen.add(key)
        rows.append({"description": text, "label": label})
    return rows


def _indices_of(rows: Sequence[Dict[str, str]], label: str) -> List[int]:
    return [index for index, row in enumerate(rows) if row["label"] == label]


def build_raw_dataset(
    seed: int = 7,
    class_sizes: Optional[Dict[str, int]] = None,
) -> List[Dict[str, str]]:
    """Build the raw (dirty) ticket table as a list of dicts."""
    sizes = dict(class_sizes or DEFAULT_CLASS_SIZES)
    rng = random.Random(seed)
    seen: set = set()
    rows: List[Dict[str, str]] = []
    for label in CLASSES:
        rows.extend(_generate_class_rows(label, sizes.get(label, 30), rng, seen))

    # ------------------------------------------------- deterministic dirt
    # Everything below is injected on purpose so Task A has real defects to
    # find; the counts are asserted in tests/test_audit.py.
    dirty: List[Dict[str, str]] = []

    # 1) empty descriptions: blank, spaces only, whitespace characters only
    for blank in ("", "   ", "\t\n"):
        dirty.append({"description": blank, "label": "billing"})

    # 2) a row with no label at all (imported from the old helpdesk)
    dirty.append(
        {"description": "Ticket imported from the legacy system without a queue.", "label": ""}
    )

    # 3) very short descriptions - not enough signal to classify
    dirty.append({"description": "help", "label": "technical"})
    dirty.append({"description": "broken", "label": "delivery"})
    dirty.append({"description": "refund", "label": "billing"})

    # 4) exact duplicates of existing tickets (double-submitted tickets)
    for label, offset in (("billing", 1), ("technical", 4), ("account", 0)):
        dirty.append(dict(rows[_indices_of(rows, label)[offset]]))

    # 5) near-duplicates: identical content, only formatting differs
    delivery_index = _indices_of(rows, "delivery")[2]
    dirty.append(
        {
            "description": "  " + rows[delivery_index]["description"].upper() + "  !!  ",
            "label": "delivery",
        }
    )
    technical_index = _indices_of(rows, "technical")[6]
    dirty.append(
        {
            "description": rows[technical_index]["description"].replace(" ", "   ", 2),
            "label": "technical",
        }
    )

    # 6) the same text with two different labels -> irreducible label noise
    for label, offset, other_label in (
        ("billing", 3, "delivery"),
        ("technical", 8, "account"),
    ):
        source = rows[_indices_of(rows, label)[offset]]
        dirty.append({"description": source["description"], "label": other_label})

    rows.extend(dirty)
    rng.shuffle(rows)

    return [
        {
            "ticket_id": f"T{index:04d}",
            "description": row["description"],
            "label": row["label"],
        }
        for index, row in enumerate(rows)
    ]


def write_csv(rows: Sequence[Dict[str, str]], path: Path) -> Path:
    """Write rows to CSV with a stable column order (utf-8, no BOM)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ticket_id", "description", "label"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "ticket_id": row.get("ticket_id", ""),
                    "description": row.get("description", ""),
                    "label": row.get("label", ""),
                }
            )
    return path


def read_csv(path: Path) -> List[Dict[str, str]]:
    """Read a ticket CSV back into a list of dicts (all values as strings)."""
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [
            {key: (value if value is not None else "") for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def load_or_create_dataset(
    path: Path,
    seed: int = 7,
    class_sizes: Optional[Dict[str, int]] = None,
) -> List[Dict[str, str]]:
    """Read the CSV if it exists, otherwise generate it once and write it."""
    path = Path(path)
    if path.exists():
        return read_csv(path)
    rows = build_raw_dataset(seed=seed, class_sizes=class_sizes)
    write_csv(rows, path)
    return rows


def texts_and_labels(rows: Sequence[Dict[str, str]]):
    """Split rows into parallel ``(texts, labels)`` lists."""
    texts = [row.get("description", "") for row in rows]
    labels = [row.get("label", "") for row in rows]
    return texts, labels


def load_stress_set() -> List[Dict[str, str]]:
    """Copy of the fixed ambiguous stress set (never used for training)."""
    return [dict(row) for row in AMBIGUOUS_STRESS_SET]
