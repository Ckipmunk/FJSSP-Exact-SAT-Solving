"""
milp_solver.py
Exact Mixed-Integer Linear Programming (MILP) solver for FJSSP using SCIP / CBC.
Implements the classical disjunctive FJSSP formulation (e.g., Liu et al., 2021).
"""

import time
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Optional
from ortools.linear_solver import pywraplp
from src.instance_parser import FJSSPInstance


class FJSSPMILPSolver:
    def __init__(self, instance: FJSSPInstance, solver_backend: str = "SCIP", time_limit: float = 300.0):
        self.instance = instance
        self.solver_backend = solver_backend
        self.time_limit = time_limit

    def solve(self) -> Dict:
        solver = pywraplp.Solver.CreateSolver(self.solver_backend)
        if not solver:
            raise RuntimeError(f"MILP solver backend '{self.solver_backend}' not available.")

        solver.SetTimeLimit(int(self.time_limit * 1000))  # ms

        horizon = self.instance.compute_trivial_upper_bound()
        BigM = horizon + 100

        # Continuous variables: Start times S_u >= 0
        start_vars = {}
        for op in self.instance.all_operations:
            uid = op.global_id
            start_vars[uid] = solver.NumVar(0.0, float(horizon), f"S_{uid}")

        # Binary machine selection: X[uid, m]
        X = {}
        for op in self.instance.all_operations:
            uid = op.global_id
            for m in op.capable_machines:
                X[(uid, m)] = solver.BoolVar(f"X_{uid}_{m}")

            # Constraint: Exactly one machine per operation
            solver.Add(solver.Sum([X[(uid, m)] for m in op.capable_machines]) == 1)

        # Job precedence: S_{u+1} >= S_u + sum_m (dur * X_{u, m})
        for job in self.instance.jobs:
            for k in range(len(job.operations) - 1):
                u = job.operations[k]
                v = job.operations[k + 1]
                duration_expr = solver.Sum([dur * X[(u.global_id, m)] for m, dur in u.machines.items()])
                solver.Add(start_vars[v.global_id] >= start_vars[u.global_id] + duration_expr)

        # Machine capacity disjunctive constraints:
        # If u and v both run on machine m, either u precedes v or v precedes u
        Y = {}  # Y[(u, v, m)] = 1 if u precedes v on machine m
        num_ops = len(self.instance.all_operations)
        for i in range(num_ops):
            u = self.instance.all_operations[i]
            for j in range(i + 1, num_ops):
                v = self.instance.all_operations[j]
                if u.job_id == v.job_id:
                    continue

                shared_machines = set(u.capable_machines).intersection(set(v.capable_machines))
                for m in shared_machines:
                    y_var = solver.BoolVar(f"Y_{u.global_id}_{v.global_id}_{m}")
                    Y[(u.global_id, v.global_id, m)] = y_var

                    dur_u = u.machines[m]
                    dur_v = v.machines[m]

                    # S_v >= S_u + dur_u - BigM * (3 - X_{u, m} - X_{v, m} - Y)
                    solver.Add(
                        start_vars[v.global_id] >= start_vars[u.global_id] + dur_u
                        - BigM * (3 - X[(u.global_id, m)] - X[(v.global_id, m)] - y_var)
                    )

                    # S_u >= S_v + dur_v - BigM * (2 - X_{u, m} - X_{v, m} + Y)
                    solver.Add(
                        start_vars[u.global_id] >= start_vars[v.global_id] + dur_v
                        - BigM * (2 - X[(u.global_id, m)] - X[(v.global_id, m)] + y_var)
                    )

        # Objective: minimize Cmax >= S_last + sum_m (dur * X_{last, m})
        cmax_var = solver.NumVar(0.0, float(horizon), "Cmax")
        for job in self.instance.jobs:
            last_op = job.operations[-1]
            last_dur_expr = solver.Sum([dur * X[(last_op.global_id, m)] for m, dur in last_op.machines.items()])
            solver.Add(cmax_var >= start_vars[last_op.global_id] + last_dur_expr)

        solver.Minimize(cmax_var)

        # Solve
        start_solve = time.time()
        result_status = solver.Solve()
        solve_time = time.time() - start_solve

        if result_status == pywraplp.Solver.OPTIMAL:
            status = "OPT"
            best_cmax = int(round(cmax_var.solution_value()))
        elif result_status == pywraplp.Solver.FEASIBLE:
            status = "FEAS"
            best_cmax = int(round(cmax_var.solution_value()))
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
                    if X[(uid, m)].solution_value() > 0.5:
                        assigned_m = m
                        break
                s_t = int(round(start_vars[uid].solution_value()))
                dur = op.machines[assigned_m]
                op_schedules.append({
                    'global_id': uid,
                    'job_id': op.job_id,
                    'op_id': op.op_id,
                    'machine': assigned_m,
                    'start_time': s_t,
                    'end_time': s_t + dur,
                    'duration': dur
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
    print(f"Testing MILP (SCIP) on {inst.name}...")
    milp_solver = FJSSPMILPSolver(inst, solver_backend="SCIP", time_limit=30.0)
    res = milp_solver.solve()
    print("MILP Result:", res['status'], "Makespan:", res['makespan'], "Time:", res['solving_time'], "s")
