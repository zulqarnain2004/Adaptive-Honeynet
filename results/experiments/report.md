## Static versus adaptive honeypot

Training episodes per seed: 800, evaluation episodes per seed: 60, seeds: [0, 1, 2]

Condition: baseline_attacker

| policy | mean reward | 95% CI | engaged steps | fingerprints | moves |
| --- | --- | --- | --- | --- | --- |
| never_move | 6.35 | 0.78 | 11.4 | 1.69 | 0.0 |
| random | -4.36 | 0.54 | 5.6 | 0.22 | 23.1 |
| follow_heat_heuristic | 15.37 | 0.98 | 22.2 | 1.80 | 3.7 |
| dqn_agent | 11.53 | 1.71 | 17.2 | 1.67 | 1.8 |

Condition: hopping_attacker

| policy | mean reward | 95% CI | engaged steps | fingerprints | moves |
| --- | --- | --- | --- | --- | --- |
| never_move | 6.29 | 0.07 | 11.5 | 1.73 | 0.0 |
| random | -4.01 | 0.28 | 6.0 | 0.24 | 23.1 |
| follow_heat_heuristic | 15.48 | 0.33 | 22.4 | 1.16 | 8.7 |
| dqn_agent | 10.67 | 0.89 | 15.8 | 1.46 | 1.9 |

Condition: cautious_attacker

| policy | mean reward | 95% CI | engaged steps | fingerprints | moves |
| --- | --- | --- | --- | --- | --- |
| never_move | 5.22 | 0.41 | 8.6 | 1.11 | 0.0 |
| random | -4.40 | 0.49 | 5.5 | 0.22 | 23.1 |
| follow_heat_heuristic | 14.10 | 0.54 | 20.0 | 1.48 | 3.7 |
| dqn_agent | 10.25 | 1.32 | 14.5 | 1.18 | 1.8 |

## Unseen attack recovery

Gate status: pending_approval

| stage | new attack recall | new attack f1 | reference recall | reference f1 |
| --- | --- | --- | --- | --- |
| before retraining | 0.000 | 0.000 | 0.975 | 0.987 |
| after gated retraining | 1.000 | 1.000 | 0.985 | 0.992 |

Poisoned batch: gate status rejected_by_gate, failed checks ['reference.f1_regression', 'reference.recall_regression'], current model unchanged True

## Multi agent honeypot placement

Zones: 6, simultaneous attackers: 3, training episodes per seed: 600, seeds: [0, 1]

Setting: 1_honeypots

| policy | team reward | 95% CI | attackers engaged per step | fingerprints | moves | refused moves |
| --- | --- | --- | --- | --- | --- | --- |
| never_move | 12.28 | 0.56 | 0.34 | 2.72 | 0.0 | 0.0 |
| greedy_all_follow_hottest | 30.36 | 0.39 | 0.70 | 2.21 | 13.0 | 0.0 |
| coordinated_heuristic | 31.56 | 0.87 | 0.72 | 2.19 | 12.5 | 0.0 |
| dqn_shared | 24.17 | 0.81 | 0.55 | 2.67 | 2.6 | 0.0 |
| dqn_shared_masked | 24.17 | 0.81 | 0.55 | 2.67 | 2.6 | 0.0 |

Setting: 3_honeypots

| policy | team reward | 95% CI | attackers engaged per step | fingerprints | moves | refused moves |
| --- | --- | --- | --- | --- | --- | --- |
| never_move | 29.97 | 2.25 | 0.85 | 6.93 | 0.0 | 0.0 |
| greedy_all_follow_hottest | 29.69 | 1.68 | 1.05 | 6.36 | 6.3 | 118.0 |
| coordinated_heuristic | 50.12 | 0.52 | 1.22 | 6.93 | 5.9 | 0.0 |
| dqn_shared | 30.22 | 0.20 | 0.94 | 7.09 | 1.4 | 40.8 |
| dqn_shared_masked | 36.12 | 4.76 | 0.96 | 6.98 | 2.0 | 0.0 |

## Adversarial robustness (synthetic detector)

Evasion rate is the share of detected attacks that become undetected after the perturbation, budget in feature standard deviations.

| budget | fgsm transfer | pgd transfer | black box search |
| --- | --- | --- | --- |
| 0.25 | 0.11 | 0.11 | 0.13 |
| 0.5 | 0.31 | 0.31 | 0.33 |
| 1.0 | 0.74 | 0.76 | 0.79 |
| 2.0 | 1.00 | 1.00 | 1.00 |

Adversarial training, worst case recall after attack:

| budget | baseline | adversarially trained | clean recall baseline | clean recall hardened |
| --- | --- | --- | --- | --- |
| 0.5 | 0.63 | 0.89 | 0.97 | 1.00 |
| 1.0 | 0.20 | 0.46 | 0.97 | 1.00 |

Move bait probe (attacker cycles target zones to force honeypot moves):

| guard | moves per 100 flows | lowest resource budget | moves refused |
| --- | --- | --- | --- |
| cooldown=0,reserve=0.0 | 99.5 | 0.00 | 0 |
| cooldown=0,reserve=0.3 | 8.5 | 0.20 | 149 |
| cooldown=10,reserve=0.0 | 9.5 | 0.09 | 144 |
| cooldown=10,reserve=0.3 | 8.5 | 0.21 | 146 |
| cooldown=25,reserve=0.0 | 4.0 | 0.90 | 153 |
| cooldown=25,reserve=0.3 | 4.0 | 0.90 | 153 |

## Federated learning

Nodes: 5, rounds: 30

Scenario: moderate_non_iid (Dirichlet alpha 0.5)

| setting | f1 | recall | fpr |
| --- | --- | --- | --- |
| local only (mean over nodes) | 0.654 | 0.826 | n/a |
| centralized | 0.965 | 0.963 | 0.028 |
| fedavg, all honest | 0.942 | 0.930 | 0.037 |
| one attacker (scale), fedavg | 0.266 | 0.154 | 0.000 |
| one attacker (scale), fedavg_clipped | 0.940 | 0.914 | 0.025 |
| one attacker (scale), median | 0.895 | 0.990 | 0.185 |
| one attacker (scale), trimmed_mean | 0.937 | 0.987 | 0.100 |
| one attacker (scale), krum | 0.625 | 1.000 | 1.000 |
| one attacker (label_flip), fedavg | 0.923 | 0.902 | 0.044 |
| one attacker (label_flip), fedavg_clipped | 0.921 | 0.898 | 0.043 |
| one attacker (label_flip), median | 0.698 | 0.946 | 0.637 |
| one attacker (label_flip), trimmed_mean | 0.704 | 0.965 | 0.647 |
| one attacker (label_flip), krum | 0.626 | 0.998 | 0.992 |

Scenario: extreme_non_iid (Dirichlet alpha 0.05)

| setting | f1 | recall | fpr |
| --- | --- | --- | --- |
| local only (mean over nodes) | 0.605 | 0.862 | n/a |
| centralized | 0.965 | 0.962 | 0.025 |
| fedavg, all honest | 0.673 | 0.526 | 0.032 |
