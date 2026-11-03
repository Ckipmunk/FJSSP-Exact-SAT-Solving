"""
cpsat_solver.py
Exact Constraint Programming solver for FJSSP using Google OR-Tools CP-SAT.
"""

import time
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Optional
from ortools.sat.python import cp_model
from src.instance_parser import FJSSPInstance


class FJSSPCPModel:
    def __init__(self, instance: FJSSPInstance, time_limit: float = 300.0):
        self.instance = instance
        self.time_limit = time_limit

    def solve(self) -> Dict:
        model = cp_model.CpModel()
        horizon = self.instance.compute_trivial_upper_bound()

        # Variables: start time and end time for each operation
        start_vars = {}
        end_vars = {}
        machine_choices = {}  # (op_id, m) -> BoolVar
        all_machine_intervals = {m: [] for m in range(self.instance.num_machines)}

        for op in self.instance.all_operations:
            uid = op.global_id
            start_vars[uid] = model.NewIntVar(0, horizon, f"start_{uid}")
            end_vars[uid] = model.NewIntVar(0, horizon, f"end_{uid}")

            # Machine selection variables
            m_lits = []
            for m, dur in op.machines.items():
                x = model.NewBoolVar(f"x_{uid}_{m}")
                machine_choices[(uid, m)] = x
                m_lits.append(x)

                # Optional interval for machine m
                opt_interval = model.NewOptionalIntervalVar(
                    start_vars[uid],
                    dur,
                    end_vars[uid],
                    x,
                    f"interval_{uid}_{m}"
                )
                all_machine_intervals[m].append(opt_interval)

            # Exactly one machine must be selected
            model.AddExactlyOne(m_lits)

        # Machine non-overlap constraints
        for m, intervals in all_machine_intervals.items():
            if intervals:
                model.AddNoOverlap(intervals)

        # Job precedence constraints
        for job in self.instance.jobs:
            for k in range(len(job.operations) - 1):
                u = job.operations[k].global_id
                v = job.operations[k + 1].global_id
                model.Add(start_vars[v] >= end_vars[u])

        # Objective: minimize makespan
        makespan = model.NewIntVar(0, horizon, "makespan")
        for job in self.instance.jobs:
            last_op = job.operations[-1].global_id
            model.Add(makespan >= end_vars[last_op])

        model.Minimize(makespan)

        # Solve
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        solver.parameters.num_workers = 1  # Standard single thread for fair comparison

        start_solve = time.time()
        solver_status = solver.Solve(model)
        solve_time = time.time() - start_solve

        if solver_status == cp_model.OPTIMAL:
            status = "OPT"
            best_cmax = int(solver.ObjectiveValue())
        elif solver_status == cp_model.FEASIBLE:
            status = "FEAS"
            best_cmax = int(solver.ObjectiveValue())
        else:
            status = "TO"
            best_cmax = None

        schedule = None
        if status in ("OPT", "FEAS"):
            op_schedules = []
            for op in self.instance.all_operations:
                uid = op.global_id
                assigned_m = None
                for m in op.capable_machines:
                    if solver.BooleanValue(machine_choices[(uid, m)]):
                        assigned_m = m
                        break
                s_t = int(solver.Value(start_vars[uid]))
                e_t = int(solver.Value(end_vars[uid]))
                op_schedules.append({
                    'global_id': uid,
                    'job_id': op.job_id,
                    'op_id': op.op_id,
                    'machine': assigned_m,
                    'start_time': s_t,
                    'end_time': e_t,
                    'duration': e_t - s_t
                })
            schedule = {
                'makespan': best_cmax,
                'operations': op_schedules
            }

        return {
            'status': status,
            'makespan': best_cmax,
            'solving_time': round(solve_time, 4),
            'schedule': schedule
        }


if __name__ == '__main__':
    from src.instance_parser import parse_fjs_file
    inst = parse_fjs_file(r"C:\Users\Asus\.gemini\antigravity\scratch\fjssp_sat_project\data\kacem\k1.txt")
    print(f"Testing CP-SAT on {inst.name}...")
    cp_solver = FJSSPCPModel(inst, time_limit=30.0)
    res = cp_solver.solve()
    print("CP-SAT Result:", res['status'], "Makespan:", res['makespan'], "Time:", res['solving_time'], "s")
