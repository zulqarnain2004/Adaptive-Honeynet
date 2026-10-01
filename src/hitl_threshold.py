"""
Adaptive Deception Mesh — HITL Confidence Threshold Derivation

Derives the HITL escalation threshold empirically via precision-recall
tradeoff analysis on CALIBRATED probabilities, per NFR-3 (escalated
decisions surfaced within 5s) and the earlier panel-flag: "how was the
HITL confidence threshold chosen?" — answer: not a guessed number, but the
threshold that bounds the false-negative escalation rate below a stated
target (5%), derived from the calibration set.
"""

import numpy as np
from sklearn.metrics import precision_recall_curve


def derive_hitl_threshold(model, X_cal: np.ndarray, y_cal: np.ndarray,
                            max_missed_attack_rate: float = 0.05,
                            min_autonomous_attack_precision: float = 0.95) -> dict:
    """
    Derives a TWO-THRESHOLD policy (not a single cutoff — a single
    "escalate below X" threshold was tried first and escalated 70-95% of
    ALL traffic, which defeats HITL's purpose; that result is why this
    two-threshold version replaced it):

    - Below t_low: autonomously classify as BENIGN, no action, no escalation.
    - Above t_high: autonomously classify as ATTACK, action taken, no
      escalation needed (logged for audit, not analyst review).
    - Between t_low and t_high (the uncertainty band): ESCALATED to HITL.

    t_low is chosen so that at most `max_missed_attack_rate` of TRUE
    attacks fall below it (i.e., get auto-classified as benign and
    silently missed — this is the actual safety-critical bound: a missed
    attack is far worse than an unnecessary escalation).

    t_high is chosen so that predictions above it hit at least
    `min_autonomous_attack_precision` — i.e., autonomous attack action
    rarely misfires on traffic that's actually benign.
    """
    proba = model.predict_proba_calibrated(X_cal)

    # --- t_low: bound the missed-attack rate ---
    # Sort attack-class probabilities ascending; find the value below which
    # at most max_missed_attack_rate of true attacks fall.
    attack_proba = np.sort(proba[y_cal == 1])
    n_attacks = len(attack_proba)
    missed_budget = int(np.floor(max_missed_attack_rate * n_attacks))
    t_low = float(attack_proba[missed_budget]) if missed_budget < n_attacks else float(attack_proba[-1])

    # --- t_high: bound autonomous-attack-action precision ---
    # Search thresholds descending from 1.0; find the highest recall
    # threshold that still keeps precision >= target among predictions
    # ABOVE that threshold.
    precision, recall, thresholds = precision_recall_curve(y_cal, proba)
    precision, recall = precision[:-1], recall[:-1]
    valid_high = precision >= min_autonomous_attack_precision
    if valid_high.any():
        # lowest threshold (most coverage) that still meets the precision bar
        candidate_idx = np.where(valid_high)[0]
        best_high_idx = candidate_idx[np.argmin(thresholds[candidate_idx])]
        t_high = float(thresholds[best_high_idx])
        high_target_met = True
    else:
        t_high = float(thresholds[np.argmax(precision)])
        high_target_met = False

    # Ensure t_high >= t_low (band must be non-negative width)
    t_high = max(t_high, t_low)

    escalated = (proba >= t_low) & (proba < t_high)
    auto_benign = proba < t_low
    auto_attack = proba >= t_high

    missed_attacks = ((proba < t_low) & (y_cal == 1)).sum()
    actual_missed_rate = missed_attacks / n_attacks if n_attacks > 0 else 0.0

    auto_attack_precision = (
        (y_cal[auto_attack] == 1).mean() if auto_attack.sum() > 0 else float("nan")
    )

    return {
        "t_low": t_low,
        "t_high": t_high,
        "escalation_rate": float(escalated.mean()),
        "auto_benign_rate": float(auto_benign.mean()),
        "auto_attack_rate": float(auto_attack.mean()),
        "actual_missed_attack_rate": float(actual_missed_rate),
        "missed_attack_target_met": actual_missed_rate <= max_missed_attack_rate + 1e-6,
        "auto_attack_precision": float(auto_attack_precision),
        "auto_attack_precision_target_met": high_target_met,
        "interpretation": (
            f"Traffic with calibrated attack-probability below {t_low:.4f} is auto-classified "
            f"benign ({auto_benign.mean()*100:.1f}% of traffic; misses {actual_missed_rate*100:.2f}% "
            f"of true attacks). Above {t_high:.4f}, traffic is auto-classified attack and acted on "
            f"autonomously ({auto_attack.mean()*100:.1f}% of traffic; {auto_attack_precision*100:.1f}% "
            f"precision). Everything in between ({escalated.mean()*100:.1f}% of traffic) is escalated to HITL."
        ),
    }


if __name__ == "__main__":
    import pickle
    from pathlib import Path

    PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

    for name in ["unsw", "cic"]:
        print(f"\n=== HITL threshold derivation: {name.upper()} ===")
        with open(PROCESSED_DIR / f"{name}_ensemble_model.pkl", "rb") as f:
            model = pickle.load(f)

        X_cal = np.load(PROCESSED_DIR / f"{name}_X_cal.npy")
        y_cal = np.load(PROCESSED_DIR / f"{name}_y_cal.npy")

        result = derive_hitl_threshold(model, X_cal, y_cal, max_missed_attack_rate=0.05)
        for k, v in result.items():
            print(f"  {k}: {v}")
