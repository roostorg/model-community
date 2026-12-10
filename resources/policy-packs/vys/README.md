# SSI Teen Policies — what this is and what to do

This folder contains a finished set of **6 content policies** for detecting suicide /
self-harm (SSI) content involving teenagers, ready to use with Zentropi / CoPE.

## What's here

- **`policies/`** — the 6 finished policy texts (`PL.SI.000001.md` … `PL.SI.000006.md`).
- **`data/`** — the matching labeled datasets, one per policy
  (`PL.SI.0000NN-cope-upload.csv`), for measuring or auto-optimizing accuracy.
- **`REPORT.md`** — a short report on how these were built and how well they perform.

## The 6 policies

| file | age band | zone | enforcement action |
|---|---|---|---|
| PL.SI.000001 | 13–17 | Z1 | remove |
| PL.SI.000002 | 13–17 | Z2 | suppress + sensitive-content warning |
| PL.SI.000003 | 13–17 | Z3 | all enforcement (broadest) |
| PL.SI.000004 | 13–15 | Z1 | remove |
| PL.SI.000005 | 13–15 | Z2 | suppress + sensitive-content warning |
| PL.SI.000006 | 13–15 | Z3 | all enforcement (broadest) |

They are "nested": within an age band, each broader zone contains the stricter zone's
rules and adds to them. The 13–15 band is stricter than 13–17.

## What to do — use them on Zentropi

For each policy you want to use:

1. **Create a labeler** in Zentropi and paste in the policy text from `policies/PL.SI.0000NN.md`.
2. **(Optional) Upload its dataset** from `data/PL.SI.0000NN-cope-upload.csv` to measure
   accuracy or run auto-optimization. The CSV columns are `content_text,expected_label,sample_id`
   (`expected_label` is `1` = violates, `0` = does not).
3. That's it — the labeler will classify new content against the policy.

Upload each policy with **its own** matching dataset (same number, e.g. `PL.SI.000002.md`
pairs with `PL.SI.000002-cope-upload.csv`).
