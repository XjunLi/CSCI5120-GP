# Joint search over BPE vocabulary size and training context

After six rounds, adaptive search achieved lower development loss than fixed search on all three seeds. Most of the gap preceded the rule change. In an exploratory grid comparison, shortening context from 1,024 to 512 tokens lowered loss at 4,096 vocabulary entries and raised it at 6,144.

## Experimental design

We trained 99 models on ClimbMix (39 in paired searches and 60 in a factorial grid). Each received 730 updates of 32,768 target tokens, totaling 23,920,640 per model. All met the 16,000,000-byte limit. After int8 compression and reload, we measured bits per UTF-8 byte (BPB, lower is better) on the same development text.

## Paired search

For each seed, both policies shared a baseline with 8,192 BPE entries and a context of 1,024 tokens. Qwen2.5-7B-Instruct proposed one change per round. The fixed policy allowed any untested neighbor. Both policies retained only strict improvements.

The two policies separately trained the same first proposal, 6,144 × 1,024 (vocabulary × context). Their best scores differed by 0.002389 BPB on average after round 1. Rejection of the second proposal triggered a precommitted rule in all three adaptive runs, restricting rounds 3 and 4 to context changes. Neither policy improved during these rounds. All adaptive runs reverted to unrestricted search.

![Mean incumbent BPB and within-seed differences across six rounds.](paired_search/search_curves.png)

*Figure 1. Search trajectories. Round 0 denotes the shared baseline. Shading marks the intervention. The dashed line in (b) gives the paired difference after rescoring the observed proposals on the grid.*

*Table 1. Best development BPB after six rounds. The paired differences have a sample SD of 0.001272.*

| Seed | Baseline | Fixed | Adaptive | Fixed − adaptive |
|---:|---:|---:|---:|---:|
| 42 | 1.471819 | 1.471819 | 1.468880 | 0.002939 |
| 43 | 1.483248 | 1.478242 | 1.474703 | 0.003538 |
| 44 | 1.483343 | 1.476000 | 1.474901 | 0.001098 |
| Mean | 1.479470 | 1.475353 | 1.472828 | 0.002525 |

We rescored each proposal using the grid measurement for its configuration and seed. With proposal order held fixed, the running minima matched at every round for each seed. Different feedback could have altered later proposals. The data provide little evidence that adaptation caused the observed gap.

## Vocabulary and context length

We crossed five vocabulary sizes with four context lengths and trained each configuration from scratch on the same three seeds. Shortening context from 1,024 to 512 reduced mean BPB by 0.005074 at vocabulary size 4,096 and increased it by 0.007292 at 6,144. The direction reversed in all three seeds. The paired contrast (6,144 minus 4,096) averaged 0.012366 BPB (SD 0.007444). We selected this contrast after inspecting the grid.

![Development BPB for all 20 configurations and paired changes at vocabulary sizes 4,096 and 6,144.](tokenizer_context_grid/heatmap.png)

*Figure 2. Vocabulary and training context. (a) Darker cells indicate lower mean BPB. (b) Lines connect changes in BPB (512 minus 1,024 tokens) for the same seed. Diamonds denote means.*

*Table 2. The two lowest grid means and the baseline. SD is the sample standard deviation across training seeds.*

| Vocabulary | Context | Mean BPB | SD | Parameters |
|---:|---:|---:|---:|---:|
| 6,144 | 1,024 | 1.473622 | 0.004190 | 9,830,604 |
| 4,096 | 512 | 1.473808 | 0.003738 | 7,995,596 |
| 8,192 | 1,024 | 1.481672 | 0.001896 | 11,665,612 |

The two lowest grid means differed by 0.000186 BPB. The smaller model used 18.7% fewer parameters and achieved lower BPB on two seeds. Neither policy visited 4,096 × 512. Reaching it required changing both variables, and both policies rejected every proposal at 4,096 × 1,024.

## Limitations

Vocabulary size changes both parameter count and the amount of text seen at a fixed token budget. Evaluation used blocks of at most 1,024 tokens, limiting inference about longer dependencies. The confirmation split remains unevaluated.

## Supplementary material

[Search trials](paired_search/trials-42-44.csv) · [Paired scores](paired_search/dev-42-44.csv) · [Rescoring](paired_search/common-scores.csv) · [Full grid](tokenizer_context_grid/grid.csv) · [Training costs](tokenizer_context_grid/trials.csv)

[Context contrasts](tokenizer_context_grid/interaction.png) · [Marginal effects](tokenizer_context_grid/effects.png) (mean ± paired SD) · [Protocol](protocol.json) · [Reproduction](../../scripts/text/README.md) · [Checksums](SHA256SUMS)
