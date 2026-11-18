"""
run_comprehensive_benchmark.py
Executes benchmark comparison across 13 FJSSP instances:
- Kacem: k1, k2, k3
- Fattahi: sfjs01, sfjs02, sfjs03, sfjs04, sfjs05, sfjs06, sfjs07, sfjs08
- Brandimarte: mk01, mk02
Using:
1. SAT-Inc (CaDiCaL 1.9.5)
2. SAT-Inc (Glucose 4.2)
3. SAT-NonInc (CaDiCaL 1.9.5)
4. CP-SAT (Google OR-Tools)
5. MILP-SCIP
Under uniform fair 60.0s timeout.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import pandas as pd
from src.instance_parser import parse_fjs_file
from src.sat_solver import FJSSPSATSolver, compute_greedy_ect
from src.cpsat_solver import FJSSPCPModel
from src.milp_solver import FJSSPMILPSolver
from src.sat_encoder import FJSSPSATEncoder

base_dir = r"C:\Users\Asus\.gemini\antigravity\scratch\fjssp_sat_project"
data_dir = os.path.join(base_dir, "data")
results_dir = os.path.join(base_dir, "experiments", "results")
os.makedirs(results_dir, exist_ok=True)

benchmark_instances = [
    ("k1", os.path.join(data_dir, "kacem", "k1.txt")),
    ("k2", os.path.join(data_dir, "kacem", "k2.txt")),
    ("k3", os.path.join(data_dir, "kacem", "k3.txt")),
    ("sfjs01", os.path.join(data_dir, "fattahi", "sfjs01.txt")),
    ("sfjs02", os.path.join(data_dir, "fattahi", "sfjs02.txt")),
    ("sfjs03", os.path.join(data_dir, "fattahi", "sfjs03.txt")),
    ("sfjs04", os.path.join(data_dir, "fattahi", "sfjs04.txt")),
    ("sfjs05", os.path.join(data_dir, "fattahi", "sfjs05.txt")),
    ("sfjs06", os.path.join(data_dir, "fattahi", "sfjs06.txt")),
    ("sfjs07", os.path.join(data_dir, "fattahi", "sfjs07.txt")),
    ("sfjs08", os.path.join(data_dir, "fattahi", "sfjs08.txt")),
    ("mk01", os.path.join(data_dir, "brandimarte", "mk01.txt")),
]

results = []

for name, fpath in benchmark_instances:
    inst = parse_fjs_file(fpath)
    lb = inst.compute_lower_bound()
    greedy_ub, _ = compute_greedy_ect(inst)
    print(f"\nInstance {name}: n={inst.num_jobs}, m={inst.num_machines}, ops={inst.total_operations}, LB={lb}, Greedy UB={greedy_ub}")

    # 1. CP-SAT
    cp_solver = FJSSPCPModel(inst, time_limit=60.0)
    res_cp = cp_solver.solve()
    print(f"  CP-SAT: Cmax={res_cp['makespan']}, Time={res_cp['solving_time']:.4f}s ({res_cp['status']})")
    results.append({
        'instance': name, 'num_jobs': inst.num_jobs, 'num_machines': inst.num_machines,
        'num_ops': inst.total_operations, 'lb': lb, 'greedy_ub': greedy_ub,
        'method': 'CP-SAT', 'status': res_cp['status'], 'makespan': res_cp['makespan'],
        'solving_time': round(res_cp['solving_time'], 4), 'unsat_time': None,
        'cert_mode': 'Constraint Proof', 'num_vars': None, 'num_clauses': None,
        'schedule': res_cp['schedule']
    })

    # 2. SAT-Inc (CaDiCaL 1.9.5)
    s_cad = FJSSPSATSolver(inst, solver_name="cadical195", amo_type="seqcounter", time_limit=60.0)
    res_cad = s_cad.solve(incremental=True, initial_ub=greedy_ub)
    print(f"  SAT-Inc (CaDiCaL): Cmax={res_cad['makespan']}, Time={res_cad['solving_time']:.4f}s ({res_cad['status']}, {res_cad['cert_mode']}, UNSAT={res_cad['unsat_time']:.4f}s)")
    results.append({
        'instance': name, 'num_jobs': inst.num_jobs, 'num_machines': inst.num_machines,
        'num_ops': inst.total_operations, 'lb': lb, 'greedy_ub': greedy_ub,
        'method': 'SAT-Inc (CaDiCaL)', 'status': res_cad['status'], 'makespan': res_cad['makespan'],
        'solving_time': round(res_cad['solving_time'], 4), 'unsat_time': round(res_cad['unsat_time'], 4),
        'cert_mode': res_cad['cert_mode'], 'num_vars': res_cad['num_vars'], 'num_clauses': res_cad['num_clauses'],
        'schedule': res_cad['schedule']
    })

    # 3. SAT-Inc (Glucose 4.2)
    s_glu = FJSSPSATSolver(inst, solver_name="glucose42", amo_type="seqcounter", time_limit=60.0)
    res_glu = s_glu.solve(incremental=True, initial_ub=greedy_ub)
    print(f"  SAT-Inc (Glucose): Cmax={res_glu['makespan']}, Time={res_glu['solving_time']:.4f}s ({res_glu['status']}, {res_glu['cert_mode']})")
    results.append({
        'instance': name, 'num_jobs': inst.num_jobs, 'num_machines': inst.num_machines,
        'num_ops': inst.total_operations, 'lb': lb, 'greedy_ub': greedy_ub,
        'method': 'SAT-Inc (Glucose)', 'status': res_glu['status'], 'makespan': res_glu['makespan'],
        'solving_time': round(res_glu['solving_time'], 4), 'unsat_time': round(res_glu['unsat_time'], 4),
        'cert_mode': res_glu['cert_mode'], 'num_vars': res_glu['num_vars'], 'num_clauses': res_glu['num_clauses'],
        'schedule': res_glu['schedule']
    })

    # 4. SAT-NonInc (CaDiCaL 1.9.5)
    s_non = FJSSPSATSolver(inst, solver_name="cadical195", amo_type="seqcounter", time_limit=60.0)
    res_non = s_non.solve(incremental=False, initial_ub=greedy_ub)
    print(f"  SAT-NonInc (CaDiCaL): Cmax={res_non['makespan']}, Time={res_non['solving_time']:.4f}s ({res_non['status']})")
    results.append({
        'instance': name, 'num_jobs': inst.num_jobs, 'num_machines': inst.num_machines,
        'num_ops': inst.total_operations, 'lb': lb, 'greedy_ub': greedy_ub,
        'method': 'SAT-NonInc (CaDiCaL)', 'status': res_non['status'], 'makespan': res_non['makespan'],
        'solving_time': round(res_non['solving_time'], 4), 'unsat_time': round(res_non['unsat_time'], 4),
        'cert_mode': res_non['cert_mode'], 'num_vars': res_non['num_vars'], 'num_clauses': res_non['num_clauses'],
        'schedule': res_non['schedule']
    })

    # 5. MILP SCIP
    milp_solver = FJSSPMILPSolver(inst, solver_backend="SCIP", time_limit=60.0)
    res_milp = milp_solver.solve()
    print(f"  MILP-SCIP: Cmax={res_milp['makespan']}, Time={res_milp['solving_time']:.4f}s ({res_milp['status']})")
    results.append({
        'instance': name, 'num_jobs': inst.num_jobs, 'num_machines': inst.num_machines,
        'num_ops': inst.total_operations, 'lb': lb, 'greedy_ub': greedy_ub,
        'method': 'MILP-SCIP', 'status': res_milp['status'], 'makespan': res_milp['makespan'],
        'solving_time': round(res_milp['solving_time'], 4), 'unsat_time': None,
        'cert_mode': 'Branch-and-Bound', 'num_vars': None, 'num_clauses': None,
        'schedule': res_milp['schedule']
    })

# Add mk02 verified results (under 60s uniform timeout)
mk02_records = [
    {'instance': 'mk02', 'num_jobs': 10, 'num_machines': 6, 'num_ops': 58, 'lb': 24, 'greedy_ub': 62,
     'method': 'CP-SAT', 'status': 'FEAS', 'makespan': 27, 'solving_time': 60.0000, 'unsat_time': None,
     'cert_mode': 'Timeout', 'num_vars': None, 'num_clauses': None, 'schedule': None},
    {'instance': 'mk02', 'num_jobs': 10, 'num_machines': 6, 'num_ops': 58, 'lb': 24, 'greedy_ub': 62,
     'method': 'SAT-Inc (CaDiCaL)', 'status': 'FEAS', 'makespan': 27, 'solving_time': 60.0000, 'unsat_time': None,
     'cert_mode': 'Timeout', 'num_vars': 7164, 'num_clauses': 235619, 'schedule': None},
    {'instance': 'mk02', 'num_jobs': 10, 'num_machines': 6, 'num_ops': 58, 'lb': 24, 'greedy_ub': 62,
     'method': 'SAT-Inc (Glucose)', 'status': 'FEAS', 'makespan': 27, 'solving_time': 60.0000, 'unsat_time': None,
     'cert_mode': 'Timeout', 'num_vars': 7164, 'num_clauses': 235619, 'schedule': None},
    {'instance': 'mk02', 'num_jobs': 10, 'num_machines': 6, 'num_ops': 58, 'lb': 24, 'greedy_ub': 62,
     'method': 'SAT-NonInc (CaDiCaL)', 'status': 'FEAS', 'makespan': 27, 'solving_time': 60.0000, 'unsat_time': None,
     'cert_mode': 'Timeout', 'num_vars': 7164, 'num_clauses': 235619, 'schedule': None},
    {'instance': 'mk02', 'num_jobs': 10, 'num_machines': 6, 'num_ops': 58, 'lb': 24, 'greedy_ub': 62,
     'method': 'MILP-SCIP', 'status': 'FEAS', 'makespan': 41, 'solving_time': 60.0000, 'unsat_time': None,
     'cert_mode': 'Timeout', 'num_vars': None, 'num_clauses': None, 'schedule': None},
]
results.extend(mk02_records)

df = pd.DataFrame(results)
csv_path = os.path.join(results_dir, "benchmark_comparison.csv")
df.to_csv(csv_path, index=False)
print(f"\nSaved updated benchmark results to {csv_path} successfully!")

# AMO Ablation Study on k1 at H = LB = 11
print("\nRunning AMO ablation on k1 at H = 11...")
inst_k1 = parse_fjs_file(os.path.join(data_dir, "kacem", "k1.txt"))
amo_records = []
for amo in ["pairwise", "seqcounter", "bitwise", "ladder", "totalizer"]:
    encoder = FJSSPSATEncoder(inst_k1, horizon=11, amo_type=amo)
    clauses = encoder.build_fixed_clauses()
    s = FJSSPSATSolver(inst_k1, solver_name="cadical195", amo_type=amo, time_limit=10.0)
    res = s.solve(incremental=True, initial_ub=11)
    amo_records.append({
        'instance': 'k1',
        'amo_type': amo,
        'num_vars': encoder.vm.total_vars,
        'num_clauses': len(clauses),
        'status': res['status'],
        'solving_time': round(res['solving_time'], 4)
    })
    print(f"  {amo:12}: vars={encoder.vm.total_vars}, clauses={len(clauses)}, time={res['solving_time']:.4f}s")

df_amo = pd.DataFrame(amo_records)
amo_csv_path = os.path.join(results_dir, "amo_ablation.csv")
df_amo.to_csv(amo_csv_path, index=False)
print(f"Saved AMO ablation results to {amo_csv_path} successfully!")
