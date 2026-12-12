"""RepairBench: after a robot mission fails, decide what cheap check to run next, what to change if the
check supports it, and whether the change earned its cost on fresh missions. Keep score honestly.

The core (contracts, seal, selector, scorer, report, cli) is plain Python 3.11 with no simulator, GPU,
network or LLM dependency, so another team can use it with nothing but their own JSON packets.
Everything that knows about HijackSim lives in repairbench/adapters/hijacksim_sim.py.
"""
__version__ = "0.1.0"

SCHEMA_INCIDENT = "repairbench.incident/1"
SCHEMA_DECISION = "repairbench.decision/1"
SCHEMA_OUTCOME = "repairbench.outcome/1"
SCHEMA_PROTOCOL = "repairbench.protocol/1"
SCHEMA_SCORE = "repairbench.score/1"
