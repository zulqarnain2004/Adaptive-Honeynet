# Contributing

This is a GIKI FCSE Final Year Project (Adaptive Deception Mesh) developed
by Zulqarnain Umar, Awais Khan, and Moawiz-ur-Rehman under the supervision
of Dr. Rashid Jillani.

## Development setup
See `README.md` for the project overview and `RUNNING_LOCALLY.md` /
`SETUP_NOTES.md` for step-by-step local setup, including fixes for common
environment issues (Python version pins, Windows path handling, frontend
Tailwind config).

## Before committing
- Run `python -m pytest tests/ -v` and confirm all tests pass
- Keep raw datasets and generated `.npy`/`.parquet` artifacts out of
  version control (see `.gitignore`) — they're large and regenerable via
  `src/load_unsw_nb15.py` + `src/feature_engineering.py`
- Any change to a subsystem referenced in `docs/Architecture.md` should
  keep that document in sync

## Scope changes
Any change to project scope (adding/removing a subsystem, changing a
requirement) should be checked against `docs/Risk_Fallback_Plan.md` and
discussed with the team before implementation, per the de-scope priority
tiers defined there.

## Live deployment / red-team work
No live deployment or red-team testing activity should occur outside the
terms defined in `docs/Rules_of_Engagement.md` and without following
`docs/Deployment_Runbook.md`, including supervisor sign-off.
