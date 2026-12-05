"""When to alert and retrain, and how to score the model once labels arrive.

No Evidently import here, so these run in the normal CI test job.
"""

from sklearn.metrics import average_precision_score, f1_score

MIN_ROWS = 50  # skip runs with fewer predictions than this
RETRAIN_COOLDOWN_SEC = 30 * 60  # at most one retrain every 30 minutes


def enough_rows(n_rows: int, min_rows: int = MIN_ROWS) -> bool:
    return n_rows >= min_rows


def is_drifted(share_drifted: float, threshold: float) -> bool:
    """Drift when the share of drifted columns goes above the threshold."""
    return share_drifted > threshold


def should_retrain(
    share_drifted: float,
    threshold: float,
    last_retrain: float | None,
    now: float,
    cooldown_sec: float = RETRAIN_COOLDOWN_SEC,
) -> bool:
    """Retrain on drift, unless we already started one within the cooldown."""
    if not is_drifted(share_drifted, threshold):
        return False
    return last_retrain is None or now - last_retrain >= cooldown_sec


def performance(actual, probability, predicted) -> tuple[float | None, float | None]:
    """PR-AUC and F1 for predictions that have a true label.

    Returns (None, None) until there are labels from both classes, since PR-AUC
    isn't defined otherwise.
    """
    pairs = [(a, p, y) for a, p, y in zip(actual, probability, predicted) if a is not None]
    labels = [int(a) for a, _, _ in pairs]
    if len(set(labels)) < 2:
        return None, None
    probs = [float(p) for _, p, _ in pairs]
    preds = [int(y) for _, _, y in pairs]
    pr_auc = float(average_precision_score(labels, probs))
    f1 = float(f1_score(labels, preds, zero_division=0))
    return pr_auc, f1
