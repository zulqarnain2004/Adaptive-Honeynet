# Risk Management & Fallback Plan — Adaptive Deception Mesh

Supervisor: Dr. Rashid Jillani | Co-Supervisors: Ms. Beenish Urooj, Ms. Noor Nayyer
Team: Zulqarnain Umar (2023556), Awais Khan (2023139), Moawiz-ur-Rehman (2023278)
Document Version: 1.0

## 1. Purpose
Records identified execution risks and defines a pre-agreed,
priority-ordered de-scoping plan for use if team bandwidth, timeline, or
approval pressure requires cutting scope — so scope decisions under
pressure are made against a plan agreed upon in advance, not improvised
under deadline stress.

## 2. Identified Risks

| Risk | Description |
|---|---|
| R-1: Scope growth without corresponding cuts | Scope has expanded iteratively (anomaly module, adversarial testing, live deployment, red-team exercise, refined ML validation) without matching reduction elsewhere |
| R-2: Supervisor approval dependency | Live deployment and red-team plan depends on Dr. Jillani's review/sign-off, not yet obtained; requested changes could require rework |
| R-3: Learning-curve risk on advanced components | RL reward design, adversarial ML testing, live honeypot ops are being learned during the project rather than applied from existing expertise |
| R-4: Team bandwidth uncertainty | Full scope assumes three active contributors in parallel from project start; actual availability/role split not yet confirmed |

## 3. De-Scope Priority Plan
If timeline, approval, or bandwidth pressure requires cutting scope, apply
the following order top to bottom before any core objective is compromised.

**Tier 0 — Protected (never cut)**: core to the project's thesis, absorbs
pressure only through simplification of surrounding scope:
- ML detection subsystem (stacked ensemble classifier)
- RL-driven adaptive honeypot repositioning (DQN)
- Basic human-in-the-loop (HITL) review gateway

**Tier 1 — Simplify before cutting**:
- CSP/A* planner — reduce resource constraint dimensions modeled, don't drop the subsystem
- SHAP explainability — scope to the final classification decision only, not every intermediate RL/CSP step
- Anomaly module (Isolation Forest) — already minimally scoped; retain as-is unless under extreme pressure

**Tier 2 — Cut first, in this order**:
1. Tier 3 (AI-targeting) adversarial testing — already a bounded proof-of-concept, first to drop
2. Red-team exercise scope — reduce from full structured Tier 2/3 to a shorter, smaller scripted version; live opportunistic-traffic collection (Tier 1) retained regardless, as it requires no additional active effort
3. Dashboard polish — reduce fully real-time panels, fall back to static refresh, or (last resort) revert from React to Streamlit
4. Cross-dataset validation depth — report primarily on UNSW-NB15 with CIC-IDS2018 as a lighter supplementary check

**Never cut regardless of pressure**: Threat Model, Rules of Engagement,
and Data Handling & Retention Policy documents — already complete, cost
nothing further to retain, represent rigor at zero marginal cost.

## 4. How This Plan Is Used
At any checkpoint where the team is behind schedule, facing reduced
availability, or awaiting a scope-relevant supervisor decision, review this
list top to bottom and apply it in order — rather than debating what to
sacrifice under deadline pressure at that time.

## 5. Review
This plan should be reviewed and agreed upon by all three team members
once development begins, and revisited if supervisor feedback materially
changes project scope or approach.
