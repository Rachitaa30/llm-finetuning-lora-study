"""Financial customer complaint dataset (CFPB-style 6-class taxonomy) + CSV loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS: list[str] = [
    "fraud_unauthorized",
    "billing_dispute",
    "account_access",
    "credit_reporting",
    "loan_servicing",
    "wire_transfer_delay",
]

LABEL_DESCRIPTIONS: dict[str, str] = {
    "fraud_unauthorized": "Unauthorized transaction, stolen card, identity theft, account takeover, or phishing scam.",
    "billing_dispute": "Double charge, incorrect statement fee, subscription renewal dispute, or missing merchant refund.",
    "account_access": "Locked account, password reset failure, 2FA login error, frozen wallet, or verification hold.",
    "credit_reporting": "Wrong credit score entry, inaccurate bureau report, outdated delinquency, or identity mix-up on file.",
    "loan_servicing": "Mortgage payment misapplied, escrow shortage, APR error, forbearance request, or payoff quote issue.",
    "wire_transfer_delay": "Delayed international wire, missing ACH deposit, stuck SWIFT transfer, or FX settlement hold.",
}

# Realistic templates with deliberate overlapping financial jargon so naive zero-shot
# keyword prompting makes realistic mistakes on subtle phrasing.
_TEMPLATES: dict[str, list[str]] = {
    "fraud_unauthorized": [
        "Someone used my {product} in {city} while I still had it in my wallet for {amount}. I never approved this.",
        "I noticed {amount} drained after a suspicious text message pretending to be my bank's alert desk.",
        "Unknown login changed my recovery phone and pushed through {amount} before the system flagged anything.",
        "There is a {amount} purchase from an unfamiliar electronics store I have never visited; please reverse it immediately.",
        "My monthly statement shows three rapid {amount} withdrawals at {time} that I did not authorize.",
        "After a data breach notification, a brand new {product} opened under my name racked up {amount}.",
        "A stranger tricked me into approving a spoofed security prompt and moved {amount} out of my checking balance.",
        "My card was compromised overseas and I am being billed {amount} even though my passport shows I was home.",
    ],
    "billing_dispute": [
        "I canceled the annual service two weeks before renewal but was still charged {amount} on my statement.",
        "The merchant issued a partial credit of half the order instead of the full {amount} for the returned item.",
        "My invoice reflects a duplicate {amount} line item from {merchant} posted on the exact same date.",
        "I was promised a fee waiver by support last month, yet another {amount} maintenance charge appeared.",
        "After returning defective equipment in original packaging, {merchant} still has not posted my {amount} refund.",
        "The checkout page showed a discounted rate, but my {product} statement billed the higher {amount} total.",
        "My autopay pulled {amount} twice this cycle and caused a confusing negative balance on my account.",
        "Support closed my chargeback claim for {amount} without reviewing the signed cancellation email I uploaded.",
    ],
    "account_access": [
        "Every time I enter my correct passcode and SMS code, the mobile app loops back and locks my {product}.",
        "I cannot sign in after updating my phone number because the two-factor verification prompt never arrives.",
        "My profile was placed under routine review three days ago and I still cannot view balances or download statements.",
        "The web portal says my credentials are expired, yet clicking reset sends me to a broken error page.",
        "Travel notice was active before my trip to {city}, but my login was suspended the moment I checked my balance.",
        "Upload portal rejected my driver's license photo five times during identity confirmation and froze access.",
        "Biometric sign-in stopped working after the latest update and customer chat disconnected before unlocking me.",
        "I am completely locked out of my online dashboard right before bills are due and need manual restoration.",
    ],
    "credit_reporting": [
        "My bureau file still lists a {amount} balance that was paid in full and settled more than four months ago.",
        "An outdated late payment mark from two years ago is dragging down my score even though it was paid on time.",
        "Equifax and Experian are showing conflicting open dates for the same {product} account.",
        "I filed a formal dispute thirty days ago regarding an inaccurate delinquency notice, and nothing was updated.",
        "A hard inquiry appeared on my profile from a lender I never applied with, lowering my eligibility.",
        "My closed account keeps reporting as active with a revolving utilization ratio that is totally wrong.",
        "Someone else's medical collection line item got merged onto my credit history with a similar surname.",
        "The lender promised to correct the incorrect 60-day past due flag, yet the monthly bureau feed still shows it.",
    ],
    "loan_servicing": [
        "My extra {amount} principal payment was applied toward next month's interest instead of reducing the balance.",
        "Annual escrow recalculation jumped my monthly installment by {amount} without explaining the tax discrepancy.",
        "I submitted income documents for a hardship deferral plan twice, yet automated notices keep threatening default.",
        "The payoff quote I received last week expired early and added unexpected {amount} servicing charges.",
        "During the transfer between servicers, my {amount} check was misposted and triggered an unfair late fee.",
        "Variable rate adjustment kicked in above the capped margin written inside my original promissory note.",
        "Private mortgage insurance should have dropped off after hitting 20% equity, but billing continues monthly.",
        "Refinance closing took longer than agreed, and my old servicer drafted another {amount} installment.",
    ],
    "wire_transfer_delay": [
        "I initiated an international transfer of {amount} to {city} five business days ago and the recipient has nothing.",
        "My outgoing SWIFT instruction shows completed on the dashboard, yet the correspondent bank cannot locate the funds.",
        "Direct deposit payroll of {amount} has been stuck in pending clearing well past the usual morning cutoff.",
        "An urgent closing transfer for {amount} got held in compliance screening with zero ETA or reference number.",
        "Currency conversion finalized at a worse rate after the transfer sat queued for forty-eight hours.",
        "Incoming settlement from my overseas client vanished between intermediary banks for {amount}.",
        "The ACH pull already left my external checking account four days ago, but the receiving balance is still zero.",
        "Please trace transfer confirmation number sent to {city}; the beneficiary is charging late penalties daily.",
    ],
}

_PRODUCTS = ["debit card", "credit card", "checking account", "savings profile", "digital wallet", "reward card"]
_CITIES = ["London", "Mumbai", "Toronto", "Frankfurt", "Singapore", "Austin", "Chicago", "Dublin"]
_MERCHANTS = ["Northwind Retail", "CloudBox Pro", "Metro Fitness", "Apex Electronics", "Skyline Air", "FreshMart"]
_AMOUNTS = ["$84", "$215", "$490", "$1,120", "$2,450", "$3,800", "$640", "$159", "$5,200", "$78"]
_TIMES = ["2:14 AM", "3:40 AM", "11:55 PM", "4:08 AM", "1:22 AM"]

# Ambiguity snippets intentionally mixed across classes to simulate messy real-world complaints
_NOISE_SUFFIXES = [
    "",
    " I already waited on hold for an hour and got no help.",
    " Please resolve this billing and account issue as soon as possible.",
    " I uploaded my receipt and statement screenshot twice.",
    " Nobody replied to my escalation ticket from last Tuesday.",
    " I am filing this complaint after support refused to fix my balance.",
    " My credit and checking history should not suffer for a bank mistake.",
    " I want written confirmation once the funds and access are restored.",
]


@dataclass
class ComplaintDataset:
    train_texts: list[str]
    train_labels: list[int]
    val_texts: list[str]
    val_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    label_names: list[str]
    source: str


def generate_complaints_dataset(n_samples: int = 1200, seed: int = 42) -> ComplaintDataset:
    """Create a balanced, noisy 6-class financial complaint dataset with stratified splits."""
    rng = np.random.default_rng(seed)
    per_class = n_samples // len(LABELS)
    texts: list[str] = []
    labels: list[int] = []

    for label_idx, label_name in enumerate(LABELS):
        templates = _TEMPLATES[label_name]
        for _ in range(per_class):
            tmpl = templates[int(rng.integers(0, len(templates)))]
            text = tmpl.format(
                product=rng.choice(_PRODUCTS),
                city=rng.choice(_CITIES),
                merchant=rng.choice(_MERCHANTS),
                amount=rng.choice(_AMOUNTS),
                time=rng.choice(_TIMES),
            )
            text += str(rng.choice(_NOISE_SUFFIXES))
            # Mild random drop/swap realism: prepend occasional casual opener
            if rng.random() < 0.25:
                text = f"Urgent issue: {text}"
            elif rng.random() < 0.20:
                text = f"Following up again — {text}"
            texts.append(text)
            labels.append(label_idx)

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )
    return ComplaintDataset(
        train_texts=X_train,
        train_labels=y_train,
        val_texts=X_val,
        val_labels=y_val,
        test_texts=X_test,
        test_labels=y_test,
        label_names=LABELS,
        source="cfpb_synthetic_6class",
    )


def load_dataset_or_synthetic(csv_path: Path | str | None = None, n_samples: int = 1200, seed: int = 42) -> ComplaintDataset:
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        label_names = sorted(df["label"].unique().tolist())
        l2i = {l: i for i, l in enumerate(label_names)}
        texts = df["text"].astype(str).tolist()
        labels = [l2i[l] for l in df["label"].tolist()]
        X_train, X_temp, y_train, y_temp = train_test_split(texts, labels, test_size=0.30, random_state=seed, stratify=labels)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp)
        return ComplaintDataset(X_train, y_train, X_val, y_val, X_test, y_test, label_names, str(csv_path))
    return generate_complaints_dataset(n_samples=n_samples, seed=seed)
