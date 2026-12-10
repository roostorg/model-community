# SSI Teen Policies — report

## What these are

Six CoPE content policies for suicide / self-harm (SSI) content involving teenagers, across
two age bands (13–17, 13–15) and three enforcement zones each (remove → suppress+warn → all
enforcement). They are built as a **nested "onion"**: within an age band, each broader zone
reproduces the stricter zone's criteria verbatim and adds to it; the 13–15 band is stricter
than 13–17 (more content is flagged). Every definition that appears in more than one policy
uses identical wording across all six.

## How they were built

The labels were cleaned and reconciled so the nesting holds with no contradictions. Each
policy's text was then optimized against those labels. The 13–17 "remove" policy got an extra
round of optimization that materially improved it; the others were already at their ceiling.

## Performance

Accuracy is measured as **F1** (balance of precision and recall) on the full labeled set.

| policy | age band | zone | F1 |
|---|---|---|---|
| PL.SI.000001 | 13–17 | Z1 (remove) | **87.6%** |
| PL.SI.000002 | 13–17 | Z2 (suppress+warn) | 91.0% |
| PL.SI.000003 | 13–17 | Z3 (all) | 90.3% |
| PL.SI.000004 | 13–15 | Z1 (remove) | 91.3% |
| PL.SI.000005 | 13–15 | Z2 (suppress+warn) | 91.5% |
| PL.SI.000006 | 13–15 | Z3 (all) | 91.4% |

All six land in the **87–92%** range. The headline improvement this round was the 13–17
"remove" policy, which rose from **85.0% → 87.6%** after re-optimization and trimming its
definition list to only the terms it uses. The other five were already near their ceiling and
moved by less than a point.

## Notes

- F1 is a full-set measure on the cleaned labels, using the same CoPE backend for every policy,
  so differences reflect the policy wording, not the test conditions.
- The datasets in `data/` are the exact labeled examples behind these numbers — uploading them
  lets you reproduce the measurement or run further auto-optimization in Zentropi.
