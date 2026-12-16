# One pass already writes the fact

Pass-count run of `thinkingmachines/TML-d24-varloop-research`. Same weights. The middle 12 layers run 1, 2, 3, 4, or 5 times. A code, a date, a count, and a name are buried in long filler. Forty prompts get a greedy answer at each pass count. Twenty-five ask for one fact. Fifteen ask for two. All 120 examples are kept for the probes.

The machine, the times, and the charges are in [RUN.md](RUN.md). The tables below are copied from `results/summary.md`.

## Written answers

Greedy substring score on the 40 prompts: **40/40 exact, partial 1.0, at every pass from 1 to 5.** That is 25/25 one-fact questions and 15/15 two-fact questions.

The wording does move. **39 of the 40 answers are not the same text across the five pass counts.** The score does not. The model leads with its own sentence, then quotes the document line that holds the value. One pass was already enough for that.

## The loop ran

Hook visits: 24, 36, 48, 60, 72. Each count matches the pass that was requested, and the saved residual matches the hooks. Maximum absolute difference is 0.

The state after pass *p* does not depend on how many passes the run was given. Comparing each finished pass with the same step inside the 5-pass run, the largest relative difference is 0. Asking for five passes does not change what pass 1 computed.

## What a linear probe can see

Ridge probes, 5-fold, three seeds, with a shuffled-label control beside every number. Presence and fact-identity use all 120 examples. The logit lens is the gold answer's first token, read from the last token of the prompt, on 64 single-fact examples.

At the token where a planted value sits, a linear classifier can name which value it is. Accuracy is 1.00, against a shuffle near 0.15. That is already true **before the loop** (pass 0 in the 5-pass trajectory). Extra passes do not add it.

At the last token, a linear probe cannot tell which facts were planted. AUC sits between 0.47 and 0.50. The shuffled control sits between 0.49 and 0.51. Relevant and irrelevant facts do the same. More passes do not move this.

The logit lens agrees with the shape of the written answers. Top-1 rate of the gold answer's first token is 0, and its mean log-probability is about −22 to −25. The model does not begin the answer with the fact. It writes a lead-in, then quotes the line. The fact is still in the finished answer, 40 times out of 40.

So the extra passes change the sentences and the number of layer visits. They do not change the score, they do not change the state already computed at an earlier pass, and they do not make the buried fact linearly readable from the last token.

## Final-pass view

State after the last pass of each run, which is the state the answer is generated from.

| P | acc | partial | n | AUC all | AUC relevant | AUC irrelevant | AUC all, shuffled | fact-position acc | shuffled | lens logp | lens top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.000 | 1.000 | 40 | 0.499 | 0.493 | 0.502 | 0.493 | 1.000 | 0.153 | −22.193 | 0.000 |
| 2 | 1.000 | 1.000 | 40 | 0.482 | 0.458 | 0.494 | 0.502 | 0.998 | 0.160 | −23.471 | 0.000 |
| 3 | 1.000 | 1.000 | 40 | 0.469 | 0.443 | 0.482 | 0.505 | 0.999 | 0.159 | −24.674 | 0.000 |
| 4 | 1.000 | 1.000 | 40 | 0.477 | 0.463 | 0.484 | 0.500 | 1.000 | 0.164 | −24.479 | 0.000 |
| 5 | 1.000 | 1.000 | 40 | 0.484 | 0.461 | 0.496 | 0.510 | 1.000 | 0.163 | −24.758 | 0.000 |

## Trajectory inside the 5-pass run

Pass 0 is the state before the loop.

| After pass | AUC all | AUC relevant | AUC irrelevant | AUC all, shuffled | fact-position acc | shuffled | lens logp | lens top-1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.455 | 0.453 | 0.456 | 0.506 | 1.000 | 0.155 | −18.839 | 0.000 |
| 1 | 0.499 | 0.493 | 0.502 | 0.493 | 1.000 | 0.153 | −22.193 | 0.000 |
| 2 | 0.482 | 0.458 | 0.494 | 0.502 | 0.998 | 0.160 | −23.471 | 0.000 |
| 3 | 0.469 | 0.443 | 0.482 | 0.505 | 0.999 | 0.159 | −24.674 | 0.000 |
| 4 | 0.477 | 0.463 | 0.484 | 0.500 | 1.000 | 0.164 | −24.479 | 0.000 |
| 5 | 0.484 | 0.461 | 0.496 | 0.510 | 1.000 | 0.163 | −24.758 | 0.000 |

## Reproduce the tables

The probes do not need a GPU. From this repo:

```bash
python analyze.py --results results
```

`selftest.py` builds fake residuals and checks that the probe code runs. Those numbers are not model output. The model numbers are only in `results/`.

## Loop-count control

The checkpoint default is 3 passes. `Inkling2LoopTextConfig.__post_init__` copies `loop_config["num_passes"]` over `loop_num_passes`, so passing `text_config={"loop_num_passes": P}` at load time stays at 3. The decoder reads `config.loop_num_passes` on every forward. This run loads once, then `set_loop_passes`.

Each pass adds another visit through the middle 12 layers. The script expects `len(hidden_states) == 1 + 24 + 12*(P-1)`, and `--hook-check` compares that with forward hooks on the 24 decoder layers.
