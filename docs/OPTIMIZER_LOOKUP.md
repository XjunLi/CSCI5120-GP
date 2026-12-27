# Optimizer lookup experiment

One training seed (42), one shared ClimbMix sample stream, 730 updates per model, 32,768 targets per update. Every score is development BPB after int8 export and reload. This experiment does not evaluate the confirmation split. Keep its measurements separate from timed runs and previous agent searches.

## Design

Cross five matrix methods with eight relative rates and 25 training profiles. The first 100 cells include all five methods at every reference rate plus twelve settings at the default relative rate. The full 1,000 cells contain 200 matched groups. Each group has one candidate from each matrix method. Reserve rows at scale 0.875 are available only to replace invalid measurements in the same family. Invalid measurements are recorded separately.

- normuon uses the [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/train.py) matrix update with Polar Express iterations and variance normalization.
- muon_polar removes the variance normalization. muon_ns uses the repeated quintic instead. muon_row adds row normalization before Polar Express, inspired by [Parameter Golf](https://github.com/openai/parameter-golf/tree/f5c079314c4877fbb0af378c0abade5a8ca33d3a). All four use Nesterov-style momentum, shape scaling and cautious decay.
- adamw uses AdamW on matrices. All methods use the same auxiliary AdamW grouping. Relative rates multiply 0.04 or 0.001 respectively, before Muon aspect-ratio scaling. The high and higher momentum profiles use AdamW beta1 0.90 and 0.95 instead of 0.8 on matrices. The Muon counterparts ramp from 0.92 to 0.97 or 0.99 over 300 steps.
- The [NanoGPT optimization track](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization) motivates split cooldown, learning-rate floors and a tail EMA. Here tail EMA starts 150 steps before the end and blends 50% of its running average into the final weights. These are controlled adaptations to the course trainer.

## Running

Run `python lookup.py plan plan` to emit design and reserve CSVs. On a machine with one visible 4090 and prepared team data, run `python lookup.py worker TABLE_DIRECTORY`. Multiple workers can use the same directory on the same node. Locks protect each index, and only completed rows count towards the total. Rerunning a worker continues uncompleted rows. The CUDA graph replays a single microbatch and checks accumulated gradients against eager execution before training. The optimizer, gradients and model weights are reset between cells.

Use `python lookup.py export TABLE_DIRECTORY --check-models` to validate stored weights, the sampling stream and the result rows. The CSV contains measured rows only. Use a separate directory for `--profile smoke`. Never expose unqueried measurements to the proposing agent.
