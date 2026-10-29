"""
sat_encoder.py
Exact SAT Formulation for Flexible Job Shop Scheduling Problem (FJSSP).
Extends the order-encoding framework of Crawford & Baker (1994) and Koshimura et al. (2010)
to handle dynamic machine alternatives with machine-dependent runtimes.
Pure Python implementation of cardinality encodings:
- Pairwise
- Sequential Counter (Sinz 2005)
- Bitwise / Binary
- Ladder (Gent & Nightingale 2004)
- Totalizer (Bailleux & Boufkhad 2003)
"""

import math
from typing import List, Dict, Tuple, Set, Optional
from src.instance_parser import FJSSPInstance, Operation


class VariableManager:
    """Manages unique 1-based Boolean variable IDs for SAT solvers."""

    def __init__(self):
        self._name_to_id: Dict[str, int] = {}
        self._id_to_name: Dict[int, str] = {}
        self._current_id = 0

    def get_var(self, name: str) -> int:
        if name not in self._name_to_id:
            self._current_id += 1
            self._name_to_id[name] = self._current_id
            self._id_to_name[self._current_id] = name
        return self._name_to_id[name]

    def get_name(self, var_id: int) -> str:
        return self._id_to_name.get(var_id, f"unknown_{var_id}")

    @property
    def total_vars(self) -> int:
        return self._current_id


class FJSSPSATEncoder:
    """
    Translates an FJSSP instance and horizon H into Conjunctive Normal Form (CNF).
    """

    def __init__(self, instance: FJSSPInstance, horizon: int, amo_type: str = "seqcounter"):
        self.instance = instance
        self.H = horizon
        self.amo_type = amo_type.lower()
        self.vm = VariableManager()
        self.clauses: List[List[int]] = []

        # Earliest Start and Tail Durations
        self.earliest_start: Dict[int, int] = {}
        self.tail_duration: Dict[int, int] = {}
        self._compute_domain_bounds()

    def _compute_domain_bounds(self):
        for job in self.instance.jobs:
            cum_start = 0
            for op in job.operations:
                self.earliest_start[op.global_id] = cum_start
                min_p = min(op.machines.values())
                cum_start += min_p

            cum_tail = 0
            for op in reversed(job.operations):
                self.tail_duration[op.global_id] = cum_tail
                min_p = min(op.machines.values())
                cum_tail += min_p

    # Propositional Variables
    def var_ma(self, op_id: int, machine_id: int) -> int:
        """ma_{u,m}: Operation u is assigned to machine m."""
        return self.vm.get_var(f"ma_{op_id}_{machine_id}")

    def var_sa(self, op_id: int, t: int) -> int:
        """sa_{u,t}: Operation u starts at or after time t."""
        return self.vm.get_var(f"sa_{op_id}_{t}")

    def var_eb(self, op_id: int, t: int) -> int:
        """eb_{u,t}: Operation u ends by or before time t."""
        return self.vm.get_var(f"eb_{op_id}_{t}")

    def var_pr(self, op_u: int, op_v: int) -> int:
        """pr_{u,v}: Operation u precedes operation v on a common machine."""
        return self.vm.get_var(f"pr_{op_u}_{op_v}")

    def build_fixed_clauses(self) -> List[List[int]]:
        """
        Constructs static problem constraints (Rules 0 to 8).
        Threshold constraints (Rule 9) are appended dynamically during incremental solving.
        """
        self.clauses = []
        self._encode_rule0_machine_selection()
        self._encode_rule1_intra_job_precedence()
        self._encode_rule2_machine_disjunctions()
        self._encode_rule3_rule4_boundary_domains()
        self._encode_rule5_rule6_monotonicity()
        self._encode_rule7_duration_consistency()
        self._encode_rule8_precedence_propagation()
        return self.clauses

    def _encode_rule0_machine_selection(self):
        """Rule 0: Exactly one machine per operation."""
        for op in self.instance.all_operations:
            lits = [self.var_ma(op.global_id, m) for m in op.capable_machines]
            if len(lits) == 1:
                self.clauses.append([lits[0]])
                continue

            # At-Least-One (ALO)
            self.clauses.append(lits)

            # At-Most-One (AMO)
            amo_cls = self._encode_amo(lits, prefix=f"amo_{op.global_id}")
            self.clauses.extend(amo_cls)

    def _encode_amo(self, lits: List[int], prefix: str) -> List[List[int]]:
        n = len(lits)
        if n <= 1:
            return []
        if n == 2 or self.amo_type == "pairwise":
            cls = []
            for i in range(n):
                for j in range(i + 1, n):
                    cls.append([-lits[i], -lits[j]])
            return cls

        if self.amo_type == "seqcounter":
            # Sinz (2005) Sequential Counter for At-Most-1
            s = [self.vm.get_var(f"{prefix}_sc_{i}") for i in range(n - 1)]
            cls = [[-lits[0], s[0]]]
            for i in range(1, n - 1):
                cls.append([-lits[i], s[i]])
                cls.append([-s[i - 1], s[i]])
                cls.append([-lits[i], -s[i - 1]])
            cls.append([-lits[n - 1], -s[n - 2]])
            return cls

        if self.amo_type in ("bitwise", "binary"):
            # Binary / Bitwise encoding
            num_bits = math.ceil(math.log2(n))
            bits = [self.vm.get_var(f"{prefix}_bit_{b}") for b in range(num_bits)]
            cls = []
            for i, lit in enumerate(lits):
                for b in range(num_bits):
                    if (i >> b) & 1:
                        cls.append([-lit, bits[b]])
                    else:
                        cls.append([-lit, -bits[b]])
            return cls

        if self.amo_type == "ladder":
            # Ladder AMO encoding (Gent & Nightingale 2004)
            l = [self.vm.get_var(f"{prefix}_lad_{i}") for i in range(n - 1)]
            cls = []
            for i in range(n - 2):
                cls.append([-l[i], l[i + 1]])
            cls.append([-lits[0], l[0]])
            for i in range(1, n - 1):
                cls.append([-lits[i], -l[i - 1]])
                cls.append([-lits[i], l[i]])
            cls.append([-lits[n - 1], -l[n - 2]])
            return cls

        if self.amo_type == "totalizer":
            # Real Totalizer tree (Bailleux & Boufkhad 2003) for At-Most-1
            cls, _ = self._encode_totalizer_tree(lits, prefix)
            return cls

        # Default fallback: Pairwise
        cls = []
        for i in range(n):
            for j in range(i + 1, n):
                cls.append([-lits[i], -lits[j]])
        return cls

    def _encode_totalizer_tree(self, lits: List[int], prefix: str) -> Tuple[List[List[int]], Optional[int]]:
        n = len(lits)
        if n <= 1:
            return [], (lits[0] if n == 1 else None)
        if n == 2:
            out = self.vm.get_var(f"{prefix}_tot")
            cls = [
                [-lits[0], -lits[1]],
                [-lits[0], out],
                [-lits[1], out]
            ]
            return cls, out

        mid = n // 2
        left_cls, left_out = self._encode_totalizer_tree(lits[:mid], f"{prefix}_L")
        right_cls, right_out = self._encode_totalizer_tree(lits[mid:], f"{prefix}_R")

        cls = left_cls + right_cls
        out = self.vm.get_var(f"{prefix}_tot")

        if left_out is not None and right_out is not None:
            cls.append([-left_out, -right_out])
            cls.append([-left_out, out])
            cls.append([-right_out, out])
        elif left_out is not None:
            cls.append([-left_out, out])
        elif right_out is not None:
            cls.append([-right_out, out])

        return cls, out

    def _encode_rule1_intra_job_precedence(self):
        """Rule 1: Precedence between consecutive operations of the same job."""
        for job in self.instance.jobs:
            for i in range(len(job.operations) - 1):
                u = job.operations[i]
                v = job.operations[i + 1]

                for m, dur in u.machines.items():
                    ma_u = self.var_ma(u.global_id, m)
                    for t in range(self.earliest_start[u.global_id], self.H + 1):
                        sa_u_t = self.var_sa(u.global_id, t)
                        if t + dur <= self.H:
                            sa_v_next = self.var_sa(v.global_id, t + dur)
                            self.clauses.append([-sa_u_t, -ma_u, sa_v_next])
                        else:
                            self.clauses.append([-sa_u_t, -ma_u])

    def _encode_rule2_machine_disjunctions(self):
        """Rule 2: Machine conflict disjunction and anti-symmetry."""
        num_ops = len(self.instance.all_operations)
        for i in range(num_ops):
            u = self.instance.all_operations[i]
            for j in range(i + 1, num_ops):
                v = self.instance.all_operations[j]
                if u.job_id == v.job_id:
                    continue

                shared = set(u.capable_machines).intersection(set(v.capable_machines))
                if not shared:
                    continue

                pr_uv = self.var_pr(u.global_id, v.global_id)
                pr_vu = self.var_pr(v.global_id, u.global_id)

                for m in shared:
                    ma_u = self.var_ma(u.global_id, m)
                    ma_v = self.var_ma(v.global_id, m)
                    self.clauses.append([-ma_u, -ma_v, pr_uv, pr_vu])

                self.clauses.append([-pr_uv, -pr_vu])

    def _encode_rule3_rule4_boundary_domains(self):
        """Rule 3: Earliest start unit clause; Rule 4: Horizon end unit clause."""
        for op in self.instance.all_operations:
            uid = op.global_id
            es = self.earliest_start[uid]
            if es <= self.H:
                self.clauses.append([self.var_sa(uid, es)])

            latest_finish = self.H - self.tail_duration[uid]
            if 0 <= latest_finish <= self.H:
                self.clauses.append([self.var_eb(uid, latest_finish)])

    def _encode_rule5_rule6_monotonicity(self):
        """Rules 5 & 6: Order-encoding monotonicity over time."""
        for op in self.instance.all_operations:
            uid = op.global_id
            for t in range(1, self.H + 1):
                self.clauses.append([-self.var_sa(uid, t), self.var_sa(uid, t - 1)])
            for t in range(0, self.H):
                self.clauses.append([-self.var_eb(uid, t), self.var_eb(uid, t + 1)])

    def _encode_rule7_duration_consistency(self):
        """
        Rule 7: Temporal duration consistency between sa, ma, and eb.
        Forward: If u starts at t on machine m, it cannot finish before t + p - 1.
        Base: Cannot finish at t < p on machine m.
        """
        for op in self.instance.all_operations:
            uid = op.global_id
            for m, dur in op.machines.items():
                ma_u = self.var_ma(uid, m)

                # Base condition: cannot complete before execution duration
                for t in range(0, min(dur, self.H + 1)):
                    self.clauses.append([-self.var_eb(uid, t), -ma_u])

                # Forward consistency
                for t in range(self.earliest_start[uid], self.H + 1):
                    sa_u_t = self.var_sa(uid, t)
                    end_prev = t + dur - 1
                    if end_prev <= self.H:
                        self.clauses.append([-sa_u_t, -ma_u, -self.var_eb(uid, end_prev)])
                    else:
                        self.clauses.append([-sa_u_t, -ma_u])

    def _encode_rule8_precedence_propagation(self):
        """
        Rule 8: Precedence propagation between distinct jobs on shared machines.
        Includes boundary conditions when t + p > H.
        """
        num_ops = len(self.instance.all_operations)
        for i in range(num_ops):
            u = self.instance.all_operations[i]
            for j in range(i + 1, num_ops):
                v = self.instance.all_operations[j]
                if u.job_id == v.job_id:
                    continue

                shared = set(u.capable_machines).intersection(set(v.capable_machines))
                if not shared:
                    continue

                pr_uv = self.var_pr(u.global_id, v.global_id)
                pr_vu = self.var_pr(v.global_id, u.global_id)

                for m in shared:
                    dur_u = u.machines[m]
                    dur_v = v.machines[m]
                    ma_u = self.var_ma(u.global_id, m)
                    ma_v = self.var_ma(v.global_id, m)

                    # u before v on machine m
                    for t in range(self.earliest_start[u.global_id], self.H + 1):
                        sa_u_t = self.var_sa(u.global_id, t)
                        if t + dur_u <= self.H:
                            sa_v_next = self.var_sa(v.global_id, t + dur_u)
                            self.clauses.append([-sa_u_t, -ma_u, -ma_v, -pr_uv, sa_v_next])
                        else:
                            self.clauses.append([-sa_u_t, -ma_u, -ma_v, -pr_uv])

                    # v before u on machine m
                    for t in range(self.earliest_start[v.global_id], self.H + 1):
                        sa_v_t = self.var_sa(v.global_id, t)
                        if t + dur_v <= self.H:
                            sa_u_next = self.var_sa(u.global_id, t + dur_v)
                            self.clauses.append([-sa_v_t, -ma_u, -ma_v, -pr_vu, sa_u_next])
                        else:
                            self.clauses.append([-sa_v_t, -ma_u, -ma_v, -pr_vu])

    def get_makespan_clauses(self, L: int) -> List[List[int]]:
        """
        Generates clauses enforcing makespan <= L (Rule 9).
        """
        cls = []
        for job in self.instance.jobs:
            last_op = job.operations[-1]
            if L <= self.H:
                cls.append([self.var_eb(last_op.global_id, L)])

            for op in job.operations[:-1]:
                latest_end = L - self.tail_duration[op.global_id]
                if 0 <= latest_end <= self.H:
                    cls.append([self.var_eb(op.global_id, latest_end)])
                elif latest_end < 0:
                    cls.append([])
        return cls

    def decode_solution(self, model: List[int]) -> Dict:
        model_set = set(model)
        op_schedules = []
        actual_makespan = 0

        for op in self.instance.all_operations:
            uid = op.global_id
            assigned_m = None
            for m in op.capable_machines:
                if self.var_ma(uid, m) in model_set:
                    assigned_m = m
                    break
            if assigned_m is None:
                assigned_m = op.capable_machines[0]

            dur = op.machines[assigned_m]

            # Start time: largest t where sa_{u,t} is True
            start_t = 0
            for t in range(self.H, -1, -1):
                if self.var_sa(uid, t) in model_set:
                    start_t = t
                    break

            end_t = start_t + dur
            if end_t > actual_makespan:
                actual_makespan = end_t

            op_schedules.append({
                'global_id': uid,
                'job_id': op.job_id,
                'op_id': op.op_id,
                'machine': assigned_m,
                'start_time': start_t,
                'duration': dur,
                'end_time': end_t
            })

        return {
            'makespan': actual_makespan,
            'operations': op_schedules
        }
