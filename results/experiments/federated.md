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
