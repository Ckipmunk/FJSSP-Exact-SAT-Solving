"""
instance_parser.py
Parser for Flexible Job Shop Scheduling Problem (FJSSP) benchmark instances.
Compatible with Brandimarte, Fattahi (SFJS/MFJS), and Kacem benchmark datasets.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os


@dataclass
class Operation:
    job_id: int          # 0-indexed job index
    op_id: int           # 0-indexed position within job
    global_id: int       # unique 0-indexed index across all operations in instance
    machines: Dict[int, int]  # machine_id -> processing_time

    @property
    def min_duration(self) -> int:
        return min(self.machines.values())

    @property
    def max_duration(self) -> int:
        return max(self.machines.values())

    @property
    def capable_machines(self) -> List[int]:
        return sorted(list(self.machines.keys()))


@dataclass
class Job:
    job_id: int
    operations: List[Operation] = field(default_factory=list)

    @property
    def num_operations(self) -> int:
        return len(self.operations)

    @property
    def min_job_duration(self) -> int:
        return sum(op.min_duration for op in self.operations)


@dataclass
class FJSSPInstance:
    name: str
    num_jobs: int
    num_machines: int
    jobs: List[Job] = field(default_factory=list)
    all_operations: List[Operation] = field(default_factory=list)

    @property
    def total_operations(self) -> int:
        return len(self.all_operations)

    def compute_lower_bound(self) -> int:
        """
        Computes a valid lower bound for the makespan:
        LB = max(max_job_duration, max_machine_load_lower_bound)
        """
        # Job lower bound: maximum over all jobs of the sum of minimal op durations
        job_lb = max(job.min_job_duration for job in self.jobs)

        # Machine lower bound: if an op has only 1 capable machine, that machine must do it.
        # More generally, total workload divided by number of machines:
        total_min_workload = sum(op.min_duration for op in self.all_operations)
        machine_lb = (total_min_workload + self.num_machines - 1) // self.num_machines

        return max(job_lb, machine_lb)

    def compute_trivial_upper_bound(self) -> int:
        """
        Computes a trivial upper bound: sequentially scheduling all operations on max durations.
        """
        return sum(op.max_duration for op in self.all_operations)


def parse_fjs_file(filepath: str) -> FJSSPInstance:
    """
    Parses a standard .txt or .fjs benchmark file.
    Format:
      Line 1: <num_jobs> <num_machines> [optional float]
      Line 2..N+1: <num_ops> then for each op: <num_machines> <m_1> <p_1> <m_2> <p_2> ...
    """
    name = os.path.splitext(os.path.basename(filepath))[0]
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    header = lines[0].split()
    num_jobs = int(header[0])
    num_machines = int(header[1])

    jobs: List[Job] = []
    all_ops: List[Operation] = []
    global_op_counter = 0

    for job_id in range(num_jobs):
        tokens = [int(x) for x in lines[job_id + 1].split()]
        num_ops = tokens[0]
        idx = 1
        job_ops: List[Operation] = []

        for op_id in range(num_ops):
            num_capable = tokens[idx]
            idx += 1
            machines_dict: Dict[int, int] = {}
            for _ in range(num_capable):
                m_id = tokens[idx]
                dur = tokens[idx + 1]
                # In some datasets machines are 1-indexed, in others 0-indexed.
                # If m_id == num_machines, it's 1-indexed. Let's normalize to 0-indexed.
                machines_dict[m_id] = dur
                idx += 2

            # Check if 1-indexed (any m_id == num_machines or min m_id >= 1)
            # We'll normalize afterwards across the instance if needed
            op = Operation(
                job_id=job_id,
                op_id=op_id,
                global_id=global_op_counter,
                machines=machines_dict
            )
            job_ops.append(op)
            all_ops.append(op)
            global_op_counter += 1

        jobs.append(Job(job_id=job_id, operations=job_ops))

    # Normalize machine indices to 0..(num_machines-1) if they are 1-indexed
    all_m_ids = set()
    for op in all_ops:
        all_m_ids.update(op.machines.keys())
    if min(all_m_ids) == 1 and max(all_m_ids) == num_machines:
        for op in all_ops:
            op.machines = {m - 1: d for m, d in op.machines.items()}

    return FJSSPInstance(
        name=name,
        num_jobs=num_jobs,
        num_machines=num_machines,
        jobs=jobs,
        all_operations=all_ops
    )


if __name__ == '__main__':
    # Test parser on sample downloaded files
    sample_path = r"C:\Users\Asus\.gemini\antigravity\scratch\fjssp_sat_project\data\brandimarte\mk01.txt"
    if os.path.exists(sample_path):
        inst = parse_fjs_file(sample_path)
        print(f"Loaded {inst.name}: {inst.num_jobs} jobs, {inst.num_machines} machines, {inst.total_operations} ops.")
        print(f"LB = {inst.compute_lower_bound()}, Trivial UB = {inst.compute_trivial_upper_bound()}")
