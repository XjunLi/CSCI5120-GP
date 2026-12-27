# Search results

BPB is the best development score so far. Lower scores are better. The arm means use complete runs.
Queries after the two warm-up steps count toward trace coverage and prediction accuracy. A revision counts a change in the recorded program or instruction between nonempty versions. Paired searches share the first two evaluations and the first autonomous decision at query 3.

## blocks (20 queries)

Table `dd3754e57e0c1368af0d6b3595d17972d929cc243817846eb4834a45b501938d` · version `{"code_version":"fa2fc16bd7851cb01548bf0c822df2797da2a1e02cc811f2dfaeb2ca3f8c1482","model":"Qwen3-4B-Instruct-2507-Q4_K_M","version":"self-edit-2"}`

| arm | complete | expected | q6_bpb | final_bpb | revision_steps | hits | predictions | hypothesis_fraction | reflection_fraction | program_fraction | outside_initial | outside_improvements |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 6 | 6 | 1.480411 | 1.474675 | 0 | 28 | 108 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 |
| gp | 6 | 6 | 1.479985 | 1.466742 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| memory | 6 | 6 | 1.480411 | 1.474675 | 49 | 37 | 108 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 |
| rsi | 6 | 6 | 1.480956 | 1.476494 | 81 | 47 | 108 | 1.000000 | 1.000000 | 1.000000 | 52 | 4 |
| uniform | 6 | 6 | 1.478289 | 1.473514 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

Paired gain is baseline minus challenger. Positive values favor the challenger. The p-value uses all paired sign flips in a two-sided test.

| baseline | challenger | checkpoint | n | q3_matches | gain | wins | ties | losses | p |
|---|---|---|---|---|---|---|---|---|---|
| fixed | rsi | q6 | 6 | 6 | -0.000546 | 1 | 4 | 1 | 1.000000 |
| fixed | rsi | final | 6 | 6 | -0.001819 | 1 | 3 | 2 | 0.750000 |
| fixed | memory | q6 | 6 | 6 | 0.000000 | 0 | 6 | 0 | 1.000000 |
| fixed | memory | final | 6 | 6 | 0.000000 | 0 | 6 | 0 | 1.000000 |
| memory | rsi | q6 | 6 | 6 | -0.000546 | 1 | 4 | 1 | 1.000000 |
| memory | rsi | final | 6 | 6 | -0.001819 | 1 | 3 | 2 | 0.750000 |

## blocks72 (20 queries)

Table `2e231c96ee5b1ebd538ab6448421b6529cd9bf5510058c8102a5f94ec4c8e52d` · version `{"code_version":"fa2fc16bd7851cb01548bf0c822df2797da2a1e02cc811f2dfaeb2ca3f8c1482","model":"Qwen3-4B-Instruct-2507-Q4_K_M","version":"self-edit-2"}`

| arm | complete | expected | q6_bpb | final_bpb | revision_steps | hits | predictions | hypothesis_fraction | reflection_fraction | program_fraction | outside_initial | outside_improvements |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 5 | 5 | 1.479568 | 1.471686 | 0 | 43 | 90 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 |
| gp | 5 | 5 | 1.470126 | 1.468502 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| memory | 5 | 5 | 1.477379 | 1.471816 | 47 | 39 | 90 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 |
| rsi | 5 | 5 | 1.479108 | 1.470580 | 54 | 35 | 90 | 1.000000 | 1.000000 | 1.000000 | 48 | 9 |
| uniform | 5 | 5 | 1.477417 | 1.470340 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

Paired gain is baseline minus challenger. Positive values favor the challenger. The p-value uses all paired sign flips in a two-sided test.

| baseline | challenger | checkpoint | n | q3_matches | gain | wins | ties | losses | p |
|---|---|---|---|---|---|---|---|---|---|
| fixed | rsi | q6 | 5 | 5 | 0.000460 | 1 | 4 | 0 | 1.000000 |
| fixed | rsi | final | 5 | 5 | 0.001107 | 3 | 1 | 1 | 0.375000 |
| fixed | memory | q6 | 5 | 5 | 0.002189 | 1 | 4 | 0 | 1.000000 |
| fixed | memory | final | 5 | 5 | -0.000130 | 0 | 4 | 1 | 1.000000 |
| memory | rsi | q6 | 5 | 5 | -0.001729 | 1 | 3 | 1 | 1.000000 |
| memory | rsi | final | 5 | 5 | 0.001237 | 3 | 1 | 1 | 0.250000 |

## Audit

Invalid runs: 0. Excluded pairs: 0. Failure logs, including prior attempts: 0.

