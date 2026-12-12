# Evaluator case eval-offroad-gt: result

**Decision (sealed as `decision_s2`): collect specific missing evidence.** The evaluation clips show missed or slow flags, but no alternative was defined on development clips (not warranted there, or no |cte| limit separates on from off).

Rendered from `score.json` (sha256 `37c0f2d0166f9b56…`), the score whose hash is sealed in `decision_s2`. Nothing was re-scored.

## Held-out evaluation clips (untouched until scoring)

|  | Current: \|cte\| > 8 for 10 frames in a row, plus stuck and wrong way |
|---|---|
| Clips | 20 |
| Labeled departures | 5 |
| Flagged (0.5 s before to 5 s after the first off panel) | 2 |
| Missed | 3 (FVMV, CDDU, NZJV) |
| Ordinary clips (labeled no) | 15 |
| False alarms in ordinary clips | 0 |
| Unclear | 0 |
| Time to flag, each flagged departure | 1.50 s, 1.50 s |
| Median time to flag | 1.50 s |

No alternative was compared on these clips: none was defined on the development clips.

Each labeled departure:

| Clip | How the clip was chosen | First off panel | Current evaluator |
|---|---|---|---|
| FVMV | largest \|cte\| with no flag | 4 | missed |
| CDDU | largest \|cte\| with no flag | 4 | missed |
| SSUD | window ends on a logged flag | 9 | flagged, 1.50 s |
| CHJQ | window ends on a logged flag | 9 | flagged, 1.50 s |
| NZJV | largest \|cte\| with no flag | 5 | missed |

## Development clips (used to decide whether a change was warranted and to set the alternative)

|  | Current: \|cte\| > 8 for 10 frames in a row, plus stuck and wrong way |
|---|---|
| Clips | 17 |
| Labeled departures | 6 |
| Flagged (0.5 s before to 5 s after the first off panel) | 2 |
| Missed | 4 (MDJT, ZAFC, JVMD, YPZU) |
| Ordinary clips (labeled no) | 11 |
| False alarms in ordinary clips | 0 |
| Unclear | 0 |
| Time to flag, each flagged departure | 1.50 s, 1.50 s |
| Median time to flag | 1.50 s |

Each labeled departure:

| Clip | How the clip was chosen | First off panel | Current evaluator |
|---|---|---|---|
| ZXRG | window ends on a logged flag | 9 | flagged, 1.50 s |
| FZHS | window ends on a logged flag | 9 | flagged, 1.50 s |
| MDJT | largest \|cte\| with no flag | 6 | missed |
| ZAFC | random stretch with no flag | 11 | missed |
| JVMD | largest \|cte\| with no flag | 4 | missed |
| YPZU | window ends on a logged flag | 2 | missed |

- **Change warranted on development clips:** yes.
- **Alternative (one lower |cte| limit, set on development clips only):** not defined. A development frame labeled on the road reached |cte| 4.27, while a labeled first-off frame was at |cte| 2.10, so no single |cte| limit separates on from off.

## How to read the times

- A time to flag runs from the first panel the reviewer marked off the road to the evaluator's flag.
- Panels are 0.50 s apart, so the times move in 0.50 s steps. The car may have left up to one panel earlier, so a measured time can be short by up to 0.50 s.
- A window that ends on a logged flag also caps the time at the panels left after the first off panel.
- YPZU (development) ends on the logged stuck flag 5.00 s after its first off panel, outside the 5 s the protocol allows, so it counts as missed.

## Sealed records

| Record | Kind | sha256 | Sealed (UTC) |
|---|---|---|---|
| protocol_v1 | protocol | `f6bd91903904539a…` | 2026-11-23T22:17:01.976+00:00 |
| clip_key_v1 | key | `8dfd936915cb2050…` | 2026-11-23T22:17:01.989+00:00 |
| decision_s1 | decision | `8b60399dacb272bf…` | 2026-11-23T22:17:02.003+00:00 |
| labels_v1 | labels | `b40e3e48dc8eaa10…` | 2026-11-24T00:39:34.819+00:00 |
| decision_s2 | decision | `633a14ef1c386f92…` | 2026-11-24T00:39:35.792+00:00 |

The labels were sealed from `labels_utf8.csv`.
