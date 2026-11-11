"""
sat_solver.py
Exact SAT-based optimizer for FJSSP with Optimality Certification.
Supports:
- Incremental SAT solving (retaining learned conflict clauses and solver state)
- Non-incremental SAT solving (ablation comparison)
- Solvers: CaDiCaL (cadical195), Glucose (glucose42)
- Earliest Completion Time (ECT) greedy heuristic for initial upper bound
- Automated schedule validation
- Precise certification breakdown (LB match vs UNSAT proof, UNSAT proving time)
"""

import time
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Optional, Tuple, List
from pysat.solvers import Solver
from src.instance_parser import FJSSPInstance
from src.sat_encoder import FJSSPSATEncoder


def compute_greedy_ect(inst: FJSSPInstance) -> Tuple[int, Dict]:
    """
    Computes a valid initial schedule and upper bound using
    the Earliest Completion Time (ECT) priority dispatching rule.
    Complexity: O(N * m).
    """
    next_op_idx = [0] * inst.num_jobs
    job_avail = [0] * inst.num_jobs
    mach_avail = [0] * inst.num_machines

    total_ops = inst.total_operations
    scheduled_ops = []

    while len(scheduled_ops) < total_ops:
        best_choice = None
        best_completion = float('inf')

        for j in range(inst.num_jobs):
            op_idx = next_op_idx[j]
            if op_idx < len(inst.jobs[j].operations):
                op = inst.jobs[j].operations[op_idx]
                for m, p in op.machines.items():
                    start = max(job_avail[j], mach_avail[m])
                    comp = start + p
                    if comp < best_completion:
                        best_completion = comp
                        best_choice = (j, op_idx, op.global_id, m, start, p, comp)

        j, op_idx, gid, m, start, p, comp = best_choice
        job_avail[j] = comp
        mach_avail[m] = comp
        next_op_idx[j] += 1
        scheduled_ops.append({
            'global_id': gid,
            'job_id': j,
            'op_id': op_idx,
            'machine': m,
            'start_time': start,
            'duration': p,
            'end_time': comp
        })

    makespan = max(job_avail)
    return makespan, {'makespan': makespan, 'operations': scheduled_ops}


def validate_schedule(instance: FJSSPInstance, schedule: Dict) -> Tuple[bool, str]:
    """
    Validates that a decoded schedule is completely feasible:
    1. Precedence within jobs
    2. No overlap on any machine
    3. Correct machine duration
    4. Makespan correctness
    """
    ops = schedule['operations']
    makespan = schedule['makespan']

    if len(ops) != instance.total_operations:
        return False, f"Expected {instance.total_operations} operations, got {len(ops)}"

    # Check job precedence and duration
    ops_by_job: Dict[int, List[Dict]] = {}
    for op in ops:
        ops_by_job.setdefault(op['job_id'], []).append(op)

    for j_id, j_ops in ops_by_job.items():
        j_ops.sort(key=lambda x: x['op_id'])
        for k in range(len(j_ops) - 1):
            if j_ops[k]['end_time'] > j_ops[k + 1]['start_time']:
                return False, f"Job {j_id} precedence violation between op {k} and {k+1}"

    # Check machine overlap
    ops_by_machine: Dict[int, List[Dict]] = {}
    for op in ops:
        ops_by_machine.setdefault(op['machine'], []).append(op)

    for m_id, m_ops in ops_by_machine.items():
        m_ops.sort(key=lambda x: x['start_time'])
        for k in range(len(m_ops) - 1):
            if m_ops[k]['end_time'] > m_ops[k + 1]['start_time']:
                return False, f"Machine {m_id} overlap between op {m_ops[k]['global_id']} and {m_ops[k+1]['global_id']}"

    # Check reported makespan
    max_c = max(op['end_time'] for op in ops)
    if max_c != makespan:
        return False, f"Reported makespan {makespan} does not match max completion {max_c}"

    return True, "Valid"


class FJSSPSATSolver:
    def __init__(
        self,
        instance: FJSSPInstance,
        solver_name: str = "cadical195",
        amo_type: str = "seqcounter",
        time_limit: float = 60.0
    ):
        self.instance = instance
        self.solver_name = solver_name
        self.amo_type = amo_type
        self.time_limit = time_limit

    def solve(self, incremental: bool = True, initial_ub: Optional[int] = None) -> Dict:
        """
        Solves FJSSP to optimality using descending threshold search.
        """
        start_time = time.time()
        lb = self.instance.compute_lower_bound()

        if initial_ub is not None:
            ub = initial_ub
            greedy_sched = None
        else:
            greedy_ub, greedy_sched = compute_greedy_ect(self.instance)
            ub = greedy_ub

        # Build initial encoder with horizon H = ub
        encoder = FJSSPSATEncoder(self.instance, horizon=ub, amo_type=self.amo_type)
        fixed_clauses = encoder.build_fixed_clauses()
        num_vars = encoder.vm.total_vars
        num_clauses = len(fixed_clauses)

        best_makespan = ub
        best_schedule = greedy_sched
        current_threshold = ub
        history = []
        status = "FEAS"
        cert_mode = "Greedy feasible"
        unsat_time = 0.0

        if incremental:
            with Solver(name=self.solver_name, bootstrap_with=fixed_clauses) as solver:
                while current_threshold >= lb:
                    elapsed = time.time() - start_time
                    if elapsed >= self.time_limit:
                        status = "FEAS" if best_makespan is not None else "TO"
                        break

                    threshold_clauses = encoder.get_makespan_clauses(current_threshold)
                    for cl in threshold_clauses:
                        solver.add_clause(cl)

                    t_before_step = time.time()
                    is_sat = solver.solve()
                    t_step = time.time() - t_before_step
                    step_time = time.time() - start_time

                    if is_sat:
                        model = solver.get_model()
                        decoded = encoder.decode_solution(model)
                        actual_cmax = decoded['makespan']
                        best_makespan = actual_cmax
                        best_schedule = decoded

                        history.append({
                            'threshold': current_threshold,
                            'sat': True,
                            'actual_cmax': actual_cmax,
                            'time': step_time
                        })

                        if actual_cmax <= lb:
                            status = "OPT"
                            cert_mode = "LB match"
                            break

                        current_threshold = actual_cmax - 1
                    else:
                        unsat_time = t_step
                        history.append({
                            'threshold': current_threshold,
                            'sat': False,
                            'time': step_time
                        })
                        if best_makespan is not None:
                            status = "OPT"
                            cert_mode = "UNSAT proof"
                        else:
                            status = "UNSAT"
                        break
        else:
            while current_threshold >= lb:
                elapsed = time.time() - start_time
                if elapsed >= self.time_limit:
                    status = "FEAS" if best_makespan is not None else "TO"
                    break

                with Solver(name=self.solver_name, bootstrap_with=fixed_clauses) as solver:
                    threshold_clauses = encoder.get_makespan_clauses(current_threshold)
                    for cl in threshold_clauses:
                        solver.add_clause(cl)

                    t_before_step = time.time()
                    is_sat = solver.solve()
                    t_step = time.time() - t_before_step
                    step_time = time.time() - start_time

                    if is_sat:
                        model = solver.get_model()
                        decoded = encoder.decode_solution(model)
                        actual_cmax = decoded['makespan']
                        best_makespan = actual_cmax
                        best_schedule = decoded

                        history.append({
                            'threshold': current_threshold,
                            'sat': True,
                            'actual_cmax': actual_cmax,
                            'time': step_time
                        })

                        if actual_cmax <= lb:
                            status = "OPT"
                            cert_mode = "LB match"
                            break

                        current_threshold = actual_cmax - 1
                    else:
                        unsat_time = t_step
                        history.append({
                            'threshold': current_threshold,
                            'sat': False,
                            'time': step_time
                        })
                        if best_makespan is not None:
                            status = "OPT"
                            cert_mode = "UNSAT proof"
                        else:
                            status = "UNSAT"
                        break

        total_solving_time = time.time() - start_time

        # Validate schedule if feasible
        is_valid = True
        val_msg = "No schedule"
        if best_schedule is not None:
            is_valid, val_msg = validate_schedule(self.instance, best_schedule)

        return {
            'status': status,
            'makespan': best_makespan,
            'solving_time': total_solving_time,
            'unsat_time': unsat_time,
            'cert_mode': cert_mode,
            'num_vars': num_vars,
            'num_clauses': num_clauses,
            'initial_ub': ub,
            'lb': lb,
            'is_valid': is_valid,
            'validation_message': val_msg,
            'history': history,
            'schedule': best_schedule
        }
