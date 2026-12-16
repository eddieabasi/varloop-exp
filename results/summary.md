## Final-pass view (state after the last pass of each run, i.e. what the answer is generated from)
| P | acc | partial | n_gen | AUC all | AUC relevant | AUC irrelevant | AUC all (shuf) | fact-pos acc | (shuf) | lens logp | lens top1 | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 40 | 0.499 | 0.493 | 0.502 | 0.493 | 1.000 | 0.153 | -22.193 | 0.000 | 120 |
| 2 | 1.000 | 1.000 | 40 | 0.482 | 0.458 | 0.494 | 0.502 | 0.998 | 0.160 | -23.471 | 0.000 | 120 |
| 3 | 1.000 | 1.000 | 40 | 0.469 | 0.443 | 0.482 | 0.505 | 0.999 | 0.159 | -24.674 | 0.000 | 120 |
| 4 | 1.000 | 1.000 | 40 | 0.477 | 0.463 | 0.484 | 0.500 | 1.000 | 0.164 | -24.479 | 0.000 | 120 |
| 5 | 1.000 | 1.000 | 40 | 0.484 | 0.461 | 0.496 | 0.510 | 1.000 | 0.163 | -24.758 | 0.000 | 120 |

## Trajectory view (within the P=5 run; pass 0 = pre-loop baseline)
| after pass | AUC all | AUC relevant | AUC irrelevant | AUC all (shuf) | fact-pos acc | (shuf) | lens logp | lens top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.455 | 0.453 | 0.456 | 0.506 | 1.000 | 0.155 | -18.839 | 0.000 |
| 1 | 0.499 | 0.493 | 0.502 | 0.493 | 1.000 | 0.153 | -22.193 | 0.000 |
| 2 | 0.482 | 0.458 | 0.494 | 0.502 | 0.998 | 0.160 | -23.471 | 0.000 |
| 3 | 0.469 | 0.443 | 0.482 | 0.505 | 0.999 | 0.159 | -24.674 | 0.000 |
| 4 | 0.477 | 0.463 | 0.484 | 0.500 | 1.000 | 0.164 | -24.479 | 0.000 |
| 5 | 0.484 | 0.461 | 0.496 | 0.510 | 1.000 | 0.163 | -24.758 | 0.000 |

## State-vs-total-P consistency (max |diff| / max |state|; ~0 => pass-p state independent of total P)
- P1_vs_P5_pass0: 0.00e+00
- P1_vs_P5_pass1: 0.00e+00
- P2_vs_P5_pass0: 0.00e+00
- P2_vs_P5_pass1: 0.00e+00
- P2_vs_P5_pass2: 0.00e+00
- P3_vs_P5_pass0: 0.00e+00
- P3_vs_P5_pass1: 0.00e+00
- P3_vs_P5_pass2: 0.00e+00
- P3_vs_P5_pass3: 0.00e+00
- P4_vs_P5_pass0: 0.00e+00
- P4_vs_P5_pass1: 0.00e+00
- P4_vs_P5_pass2: 0.00e+00
- P4_vs_P5_pass3: 0.00e+00
- P4_vs_P5_pass4: 0.00e+00
