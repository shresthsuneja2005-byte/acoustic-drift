"""Google OR-Tools CP-SAT parallel-machine scheduler with risk-aware rerouting."""
import math
import time
from functools import lru_cache

import pandas as pd
from ortools.sat.python import cp_model

MACHINES = [("CNC-Alpha", 1.0), ("CNC-Beta", 1.25), ("CNC-Gamma", 1.6)]
# (job, base minutes, priority 1-5)
JOBS = [("Turbine Blade", 90, 5), ("Gear Shaft", 60, 4), ("Valve Housing", 75, 3), ("Piston Rod", 45, 4),
        ("Bearing Race", 50, 2), ("Impeller", 80, 5), ("Camshaft", 65, 3), ("Flange Coupling", 40, 1)]
MAINT_MINUTES = 120
WARNING_RISK_PENALTY = 3          # per priority-weighted minute on a degraded machine
COST_SAVED = {"NORMAL": 0, "WARNING": 25000, "CRITICAL": 150000}  # illustrative INR estimates


@lru_cache(maxsize=4)
def _solve(severity: str):
    model = cp_model.CpModel()
    horizon = sum(math.ceil(b * 1.6) for _, b, _ in JOBS)
    starts, ends, pres, per_machine, obj = [], [], [], [[] for _ in MACHINES], []
    for j, (_, base, prio) in enumerate(JOBS):
        s = model.NewIntVar(0, horizon, f"s{j}")
        e = model.NewIntVar(0, horizon, f"e{j}")
        row = []
        for m, (_, factor) in enumerate(MACHINES):
            if severity == "CRITICAL" and m == 0:
                row.append(None)
                continue
            d = math.ceil(base * factor)
            p = model.NewBoolVar(f"p{j}_{m}")
            per_machine[m].append(model.NewOptionalIntervalVar(s, d, e, p, f"i{j}_{m}"))
            row.append(p)
            if severity == "WARNING" and m == 0:
                obj.append(WARNING_RISK_PENALTY * prio * d * p)
        model.AddExactlyOne([p for p in row if p is not None])
        starts.append(s); ends.append(e); pres.append(row)
        obj.append(prio * e)
    for ivs in per_machine:
        if ivs:
            model.AddNoOverlap(ivs)
    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, ends)
    model.Minimize(20 * makespan + sum(obj))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 1.5
    solver.parameters.num_workers = 4
    solver.parameters.random_seed = 7
    t0 = time.perf_counter()
    status = solver.Solve(model)
    ms = (time.perf_counter() - t0) * 1000
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [], 0, solver.StatusName(status), ms
    rows = []
    for j, (name, base, prio) in enumerate(JOBS):
        m = next(i for i, p in enumerate(pres[j]) if p is not None and solver.Value(p))
        rows.append((name, MACHINES[m][0], solver.Value(starts[j]), solver.Value(ends[j]), prio))
    return rows, solver.Value(makespan), solver.StatusName(status), ms


def run_schedule(severity: str = "NORMAL"):
    """Return (schedule DataFrame, KPI dict). Results are cached per severity, so refreshes are instant."""
    severity = severity if severity in COST_SAVED else "NORMAL"
    base_rows, base_makespan, _, _ = _solve("NORMAL")
    rows, makespan, status, ms = _solve(severity)
    base_machine = {r[0]: r[1] for r in base_rows}
    recs, rerouted = [], 0
    for name, machine, s, e, prio in rows:
        moved = machine != base_machine.get(name)
        rerouted += int(moved and severity != "NORMAL")
        recs.append({"Job": name, "Machine": machine, "Start": s, "End": e, "Duration": e - s,
                     "Priority": prio, "Status": "Rerouted" if (moved and severity != "NORMAL") else "Scheduled"})
    if severity == "CRITICAL":
        recs.append({"Job": "Preventive Maintenance", "Machine": "CNC-Alpha", "Start": 0, "End": MAINT_MINUTES,
                     "Duration": MAINT_MINUTES, "Priority": 0, "Status": "Maintenance"})
    df = pd.DataFrame(recs, columns=["Job", "Machine", "Start", "End", "Duration", "Priority", "Status"])
    kpis = {"makespan": makespan, "baseline_makespan": base_makespan, "rerouted_jobs_count": rerouted,
            "estimated_failure_cost_saved": COST_SAVED[severity], "solver_status": status,
            "solve_time_ms": round(ms, 1), "severity": severity}
    return df, kpis
