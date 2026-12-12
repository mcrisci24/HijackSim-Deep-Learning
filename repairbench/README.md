# RepairBench (HijackSim extension)

When a robot mission fails, RepairBench answers three questions in order: what cheap check to run next, what to
change if that check supports a change, and whether the change earned its cost on fresh missions. It can also
answer "the evaluator is wrong", "leave the policy alone" or "we can't tell yet". Every decision is sealed (hashed,
write-once, chained in a ledger) before any outcome it depends on exists.

HijackSim is the first testbed. The core runs without a GPU, a simulator, a cloud account or an LLM, so another team
can submit decisions as JSON. **Name clash:** "RepairBench" is already the name of an LLM program-repair leaderboard
(Silva & Monperrus, 2024), so rename this before any public use.

## Layout

| Path | What |
|---|---|
| `repairbench/contracts.py` | The three contracts (incident packet, decision receipt, outcome packet) and the protocol; `selector_view()` |
| `repairbench/seal.py` | Write-once sealed records + hash-chained `ledger.jsonl` |
| `repairbench/selector.py` | The default rule (staged, with abstention) and the named "ordinary response" heuristic |
| `repairbench/scorer.py`, `report.py` | Launch-level counts, Wilson / Newcombe intervals, verdicts, `RESULT_SHEET.md` |
| `repairbench/adapters/hijacksim_sim.py` | The only code that knows about the simulator. It reuses `hijacksim/drive/closed_loop.py` unchanged |
| `repairbench/fixtures/` | FIXTURE demo (synthetic) and two known-answer replays restated from README, Design decisions |
| `runs/repairbench/<case>/` | Outputs (gitignored): `incident.json`, `sealed/`, `ledger.jsonl`, `diagnostics/`, `score.json`, `RESULT_SHEET.md`, `logs/` |

## Commands (PowerShell, from the project root)

```powershell
.venv\Scripts\python.exe -m repairbench doctor
.venv\Scripts\python.exe -m repairbench demo
.venv\Scripts\python.exe -m pytest repairbench\tests -q
```

- **`doctor`** prints OK/WARN lines and writes nothing.
- **`demo`** runs offline in a fresh folder under `runs\repairbench\demo-<time>\`. It ends with
  `case verdict: keep current policy | cleared the segment in all 6 decisive fresh launches`. It is synthetic.
- **The tests** check the guarantees listed below. The project's own suite still runs with `.venv\Scripts\python.exe -m pytest`.

**PyCharm:** Run → Edit Configurations → Python. Set "Module name" to `repairbench`, parameters to `demo` (or any
command), the working directory to the project root, and the interpreter to `.venv`.

### The real case: D at node 23 (generated_track)

```powershell
.venv\Scripts\python.exe -m repairbench hijacksim ingest --run runs\drive\20261120T140028Z_D_generated_track --case d-node23
.venv\Scripts\python.exe -m repairbench hijacksim checkpoint-check --case d-node23
.venv\Scripts\python.exe -m repairbench hijacksim protocol --case d-node23
.venv\Scripts\python.exe -m repairbench decide --case d-node23
.venv\Scripts\python.exe -m repairbench hijacksim recurrence --case d-node23
.venv\Scripts\python.exe -m repairbench decide --case d-node23
.venv\Scripts\python.exe -m repairbench evaluate --case d-node23
.venv\Scripts\python.exe -m repairbench report --case d-node23
```

1. **`ingest`** writes the incident packet. It refuses test tracks, `runs/test` and attack drives. The human
   reference is pinned to the training-track Silver run.
2. **`checkpoint-check`** replays the incident's frames through the runner's own `Policy` and must reproduce the
   logged commands.
3. **`protocol`** builds the draft protocol.
4. **The first `decide`** seals the protocol, the rule's stage-1 decision and the heuristic's decision.
5. **`recurrence`** needs a closed simulator, about 10 minutes, and no operator. It scores the first attempt of each
   fresh launch.
6. **The second `decide`** applies the sealed plan.
7. **`evaluate` and `report`** write `score.json` and `RESULT_SHEET.md`.

The separate reset check (`hijacksim reset-check`) tests whether a uniform 1 s wait after resets makes a reset start
look like a first start. It is never pooled with the recurrence count. Every command takes `--dry-run`.

### Evaluator cases: does the failure detector catch what an operator needs?

```powershell
.venv\Scripts\python.exe -m repairbench hijacksim evaluator-case --case eval-offroad-gt
.venv\Scripts\python.exe -m repairbench hijacksim evaluator-score --case eval-offroad-gt --labels runs\repairbench\eval-offroad-gt\labeling\labels.csv
```

**`evaluator-case`** (code in `repairbench/adapters/hijacksim_evaluator.py`):
- Replays the runner's own intervention rules offline. The replay must reproduce every logged intervention.
- Splits whole launches of ordinary footage into development and evaluation.
- Cuts a bounded sample of 6 s clips: logged departures, the largest-|cte| moments with no flag, and ordinary turns
  or random stretches.
- Writes a blinded labeling packet: frames only, random IDs.
- Seals the protocol, the clip key and the first decision before any label exists.

**`evaluator-score`**:
- Seals the labels first, then unblinds.
- Scores the current rule on development clips and, if that warrants a change, sets one alternative (a lower |cte|
  limit) on development clips only.
- Compares both on the untouched evaluation clips: missed departures, false alarms in ordinary driving, time to flag.
- Applies the sealed decision rule: keep the evaluator, advance a change to a fresh trial, or collect specific
  missing evidence.

## The contracts (JSON, versioned by `schema`)

- **Incident packet** (`repairbench.incident/1`) holds what was observable before any repair: observations, the
  failure rule, context, excluded evidence with reasons, the action menu with costs, the equal resource ceiling and
  candidate explanations. Decision makers get only `selector_view()` of it. That view is a whitelist, and it refuses
  any packet with outcome-like keys at any depth.
- **Decision receipt** (`repairbench.decision/1`) holds the chosen action, the candidates, the discriminating
  observation and what would change the decision, a sealed plan for later stages, expected benefit, committed costs
  and the abstention condition.
- **Outcome packet** (`repairbench.outcome/1`) holds launch and mission IDs, per-mission outcomes, exclusions with
  reasons, costs and artifact hashes. The launch is the unit. Only the first scored mission per launch and arm counts,
  and duplicate rows are dropped or refused.

### Blind challenge

`python -m repairbench challenge --case <case>` writes `challenge_packet.json`. It contains the public view, budget
and action menu, and no outcome. An outside team fills in `decision_template` and returns it. Seal it with
`python -m repairbench decide --case <case> --submit their_decision.json`.

Actions nobody ran are reported as **unobserved**: no counterfactual reward is invented and nothing is ranked.
A retrospective case with a public answer (the two `known_*` fixtures) is never a blind win.

## Guarantees and the tests that check them (`repairbench/tests`)

| Guarantee | Test |
|---|---|
| The selector can't consume outcome fields; it imports no scorer or simulator code | `test_core.py::test_selector_view_*`, `test_rule_reads_only_*`, `test_selector_module_imports_*` |
| Frozen tracks are refused before any launch; `runs/test` is refused | `test_hijacksim_adapter.py::test_frozen_*` |
| A sealed choice can't silently change | `test_core.py::test_a_sealed_choice_cannot_change_silently`, `test_ledger_chain_*` |
| Repeated frames, rows or attempts can't inflate the mission count | `test_core.py::test_repeated_rows_*`, `test_conflicting_*` |
| Two scorers get the same result from the same packets | `test_cli_and_demo.py::test_two_scorers_agree`, `test_core.py::test_an_independent_count_*` |
| `--help`, `doctor`, `inventory` and dry runs write nothing | `test_cli_and_demo.py::test_*_writes_nothing` |
| The sealed outcome rule (four outcomes per launch) | `test_hijacksim_adapter.py::test_left_*`, `test_cleared_*`, `test_only_the_first_*` |

Logs are JSON lines with run id, stage, duration, counts and tracebacks, in `runs/repairbench/<case>/logs/`. Writes
are atomic, and sealed files are write-once and read-only. Nothing in `hijacksim/` is modified.
