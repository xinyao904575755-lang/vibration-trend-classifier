# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xinyao904575755-lang/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xinyao904575755-lang/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python 3.13 stdlib-only classifier for vibration time series. It reads one `.in`
file (a UTF-8 JSON line with `timestamps` and `values`) and writes one `.out` file
(a UTF-8 JSON line with `label` and `onset_time`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. The classifier separates low inactive floor readings from
active readings, applies the competition's insufficient-data rules (A/B/C),
detects a departure from the early baseline, and estimates the onset time from
the measured series.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Deterministic: two runs write byte-identical outputs. No clock reads, no
randomness. A 30,000-reading case runs in about 0.20 s (cap is 1.2 s per case).

## Verification

All 8 public dev examples pass the house checker (label correct and onset
within the 4-day tolerance):

| case | label | onset (got / reference) |
|---|---|---|
| dev-1 | sustained_rise | 42.02 / 42.09 |
| dev-2 | no_change | — |
| dev-3 | insufficient_data | — |
| dev-4 | step_stable | 72.78 / 74.09 |
| dev-5 | no_change | — |
| dev-6 | step_stable | 49.70 / 50.99 |
| dev-7 | spike_recovery | 37.40 / 38.99 |
| dev-8 | no_change | — |

Entry for the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).
