"""
Adaptive Deception Mesh — Fail-Safe Fallback (Phase 3)

Static, rule-based defense that activates automatically if the ML/RL/CSP
pipeline times out, crashes, or becomes unresponsive — per the Deployment
Runbook and the panel-flag about failure-mode handling: a security system
that silently goes blind on a component failure is worse than one with a
crude-but-functioning fallback.

Deliberately simple and dependency-free (no model loading, no learned
state) — the entire point is that it must keep working even when
everything else in the pipeline has failed.
"""

import time


class FailSafeMonitor:
    def __init__(self, timeout_seconds: float = 2.0):
        """timeout_seconds: per NFR-1's end-to-end pipeline latency target (<2s)."""
        self.timeout_seconds = timeout_seconds
        self.fallback_active = False
        self.fallback_activation_count = 0
        self.fallback_log = []

    def run_stage(self, stage_name: str, fn, *args, **kwargs):
        """
        Runs a pipeline stage with basic timing + exception guarding.
        On failure or timeout, returns a sentinel indicating fallback
        should be used instead — the caller decides what fallback means
        for that specific stage (e.g. static classification rule).
        """
        start = time.time()
        try:
            result = fn(*args, **kwargs)
            elapsed = time.time() - start
            if elapsed > self.timeout_seconds:
                self._log_failure(stage_name, f"timeout ({elapsed:.2f}s > {self.timeout_seconds}s)")
                return None, True  # (result, used_fallback)
            return result, False
        except Exception as e:
            self._log_failure(stage_name, f"exception: {e}")
            return None, True

    def _log_failure(self, stage_name: str, reason: str):
        self.fallback_active = True
        self.fallback_activation_count += 1
        self.fallback_log.append({"stage": stage_name, "reason": reason, "time": time.time()})

    @staticmethod
    def static_rule_classify(feature_row: dict, thresholds: dict = None) -> dict:
        """
        Crude, dependency-free fallback classification when the ML
        pipeline is unavailable. Intentionally simple, static thresholds —
        this is NOT meant to match the ML model's accuracy, only to keep
        SOME detection capability alive rather than going fully blind.

        Default rule: flag as suspicious if source TTL is unusually low
        (a common, simple network-security heuristic) or duration is extreme.
        """
        thresholds = thresholds or {"sttl_min": 30, "duration_max": 100.0}
        sttl = feature_row.get("sttl", 64)
        duration = feature_row.get("dur", 0.0)

        is_suspicious = sttl < thresholds["sttl_min"] or duration > thresholds["duration_max"]
        return {
            "prediction": 1 if is_suspicious else 0,
            "confidence": 0.5,  # static rules have no real confidence — always escalate to HITL
            "source": "fallback_static_rule",
        }

    def reset(self):
        self.fallback_active = False
