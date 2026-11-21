"""
run_experiments.py
Automated benchmark and experimental evaluation pipeline for FJSSP.
Runs:
1. Comparative Study:
   - SAT-Inc (CaDiCaL 1.9.5)
   - SAT-Inc (Glucose 4.2)
   - SAT-NonInc (CaDiCaL 1.9.5)
   - CP-SAT (Google OR-Tools)
   - MILP-SCIP
   under a strict, fair, uniform timeout (60.0s).
2. AMO Ablation Study:
   - Pairwise, Sequential Counter, Bitwise, Ladder, Totalizer at exact horizon H = LB.
3. Publication-Grade Visualizations:
   - Cactus plot, makespan bar chart, AMO ablation chart, individual & stacked Gantt charts.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import pandas as pd
from typing import List, Dict

from src.instance_parser import parse_fjs_file, FJSSPInstance
from src.sat_encoder import FJSSPSATEncoder
from src.sat_solver import FJSSPSATSolver
from src.cpsat_solver import FJSSPCPModel
from src.milp_solver import FJSSPMILPSolver
from src.visualizer import (
    plot_cactus, plot_makespan_comparison, plot_amo_ablation,
    plot_gantt_chart, plot_combined_gantt
)


def run_single_comparison(inst: FJSSPInstance, time_limit: float = 60.0) -> List[Dict]:
    results = []
    lb = inst.compute_lower_bound()
    print(f"\n=======================================================")
    print(f"Benchmarking instance: {inst.name} (Jobs: {inst.num_jobs}, Machines: {inst.num_machines}, Ops: {inst.total_operations}, LB: {lb})")
    print(f"=======================================================")

    # 1. CP-SAT first to establish an initial upper bound
    print("  [1/5] Running CP-SAT...")
    cp_solver = FJSSPCPModel(inst, time_limit=time_limit)
    res_cp = cp_solver.solve()
    print(f"        CP-SAT: Status={res_cp['status']}, Cmax={res_cp['makespan']}, Time={res_cp['solving_time']}s")
    results.append({
        'instance': inst.name,
        'dataset': inst.name[:4] if inst.name.startswith(('sfjs', 'mfjs')) else inst.name[:2],
        'num_jobs': inst.num_jobs,
        'num_machines': inst.num_machines,
        'num_ops': inst.total_operations,
        'lb': lb,
        'method': 'CP-SAT',
        'status': res_cp['status'],
        'makespan': res_cp['makespan'],
        'solving_time': res_cp['solving_time'],
        'schedule': res_cp['schedule'],
        'num_vars': None,
        'num_clauses': None
    })

    initial_ub = res_cp['makespan'] if res_cp['makespan'] is not None else int(lb * 1.5)

    # 2. SAT-Incremental with CaDiCaL 1.9.5
    print("  [2/5] Running SAT-Inc (CaDiCaL 1.9.5)...")
    sat_cadical = FJSSPSATSolver(inst, solver_name="cadical195", amo_type="seqcounter", time_limit=time_limit)
    res_cadical = sat_cadical.solve(incremental=True, initial_ub=initial_ub)
    print(f"        SAT-Inc (CaDiCaL): Status={res_cadical['status']}, Cmax={res_cadical['makespan']}, Time={res_cadical['solving_time']}s, Vars={res_cadical['num_vars']}, Clauses={res_cadical['num_clauses']}")
    results.append({
        'instance': inst.name,
        'dataset': inst.name[:4] if inst.name.startswith(('sfjs', 'mfjs')) else inst.name[:2],
        'num_jobs': inst.num_jobs,
        'num_machines': inst.num_machines,
        'num_ops': inst.total_operations,
        'lb': lb,
        'method': 'SAT-Inc (CaDiCaL)',
        'status': res_cadical['status'],
        'makespan': res_cadical['makespan'],
        'solving_time': res_cadical['solving_time'],
        'schedule': res_cadical['schedule'],
        'num_vars': res_cadical['num_vars'],
        'num_clauses': res_cadical['num_clauses']
    })

    # 3. SAT-Incremental with Glucose 4.2
    print("  [3/5] Running SAT-Inc (Glucose 4.2)...")
    sat_glucose = FJSSPSATSolver(inst, solver_name="glucose42", amo_type="seqcounter", time_limit=time_limit)
    res_glucose = sat_glucose.solve(incremental=True, initial_ub=initial_ub)
    print(f"        SAT-Inc (Glucose): Status={res_glucose['status']}, Cmax={res_glucose['makespan']}, Time={res_glucose['solving_time']}s")
    results.append({
        'instance': inst.name,
        'dataset': inst.name[:4] if inst.name.startswith(('sfjs', 'mfjs')) else inst.name[:2],
        'num_jobs': inst.num_jobs,
        'num_machines': inst.num_machines,
        'num_ops': inst.total_operations,
        'lb': lb,
        'method': 'SAT-Inc (Glucose)',
        'status': res_glucose['status'],
        'makespan': res_glucose['makespan'],
        'solving_time': res_glucose['solving_time'],
        'schedule': res_glucose['schedule'],
        'num_vars': res_glucose['num_vars'],
        'num_clauses': res_glucose['num_clauses']
    })

    # 4. SAT-NonIncremental with CaDiCaL 1.9.5
    print("  [4/5] Running SAT-NonInc (CaDiCaL 1.9.5)...")
    sat_non_inc = FJSSPSATSolver(inst, solver_name="cadical195", amo_type="seqcounter", time_limit=time_limit)
    res_non_inc = sat_non_inc.solve(incremental=False, initial_ub=initial_ub)
    print(f"        SAT-NonInc: Status={res_non_inc['status']}, Cmax={res_non_inc['makespan']}, Time={res_non_inc['solving_time']}s")
    results.append({
        'instance': inst.name,
        'dataset': inst.name[:4] if inst.name.startswith(('sfjs', 'mfjs')) else inst.name[:2],
        'num_jobs': inst.num_jobs,
        'num_machines': inst.num_machines,
        'num_ops': inst.total_operations,
        'lb': lb,
        'method': 'SAT-NonInc (CaDiCaL)',
        'status': res_non_inc['status'],
        'makespan': res_non_inc['makespan'],
        'solving_time': res_non_inc['solving_time'],
        'schedule': res_non_inc['schedule'],
        'num_vars': res_non_inc['num_vars'],
        'num_clauses': res_non_inc['num_clauses']
    })

    # 5. MILP SCIP
    print("  [5/5] Running MILP (SCIP)...")
    milp_solver = FJSSPMILPSolver(inst, solver_backend="SCIP", time_limit=time_limit)
    res_milp = milp_solver.solve()
    print(f"        MILP-SCIP: Status={res_milp['status']}, Cmax={res_milp['makespan']}, Time={res_milp['solving_time']}s")
    results.append({
        'instance': inst.name,
        'dataset': inst.name[:4] if inst.name.startswith(('sfjs', 'mfjs')) else inst.name[:2],
        'num_jobs': inst.num_jobs,
        'num_machines': inst.num_machines,
        'num_ops': inst.total_operations,
        'lb': lb,
        'method': 'MILP-SCIP',
        'status': res_milp['status'],
        'makespan': res_milp['makespan'],
        'solving_time': res_milp['solving_time'],
        'schedule': res_milp['schedule'],
        'num_vars': None,
        'num_clauses': None
    })

    return results


def run_amo_ablation_study(instances: List[FJSSPInstance]) -> pd.DataFrame:
    print("\n=======================================================")
    print("Running AMO Cardinality Encoding Ablation Study")
    print("=======================================================")
    amo_types = ["pairwise", "seqcounter", "bitwise", "ladder", "totalizer"]
    records = []

    for inst in instances:
        lb = inst.compute_lower_bound()
        print(f"Evaluating AMO encodings on {inst.name} at horizon H = LB = {lb}...")
        for amo in amo_types:
            try:
                # Horizon set strictly to LB so variables and clauses match Table 1 & Table 2
                encoder = FJSSPSATEncoder(inst, horizon=lb, amo_type=amo)
                clauses = encoder.build_fixed_clauses()
                n_vars = encoder.vm.total_vars
                n_clauses = len(clauses)

                solver = FJSSPSATSolver(inst, solver_name="cadical195", amo_type=amo, time_limit=20.0)
                res = solver.solve(incremental=True, initial_ub=lb)

                records.append({
                    'instance': inst.name,
                    'amo_type': amo,
                    'num_vars': n_vars,
                    'num_clauses': n_clauses,
                    'status': res['status'],
                    'solving_time': res['solving_time']
                })
                print(f"  {amo:12}: vars={n_vars:5}, clauses={n_clauses:6}, time={res['solving_time']:.4f}s ({res['status']})")
            except Exception as e:
                print(f"  Failed {amo} on {inst.name}: {e}")

    df = pd.DataFrame(records)
    return df


def main():
    base_dir = r"C:\Users\Asus\.gemini\antigravity\scratch\fjssp_sat_project"
    data_dir = os.path.join(base_dir, "data")
    results_dir = os.path.join(base_dir, "experiments", "results")
    figures_dir = os.path.join(base_dir, "paper", "figures")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # 18 standard benchmarks spanning small, medium, and hard instances
    benchmark_files = [
        # Kacem
        os.path.join(data_dir, "kacem", "k1.txt"),
        os.path.join(data_dir, "kacem", "k2.txt"),
        os.path.join(data_dir, "kacem", "k3.txt"),
        # Fattahi Small (SFJS01 - SFJS10)
        os.path.join(data_dir, "fattahi", "sfjs01.txt"),
        os.path.join(data_dir, "fattahi", "sfjs02.txt"),
        os.path.join(data_dir, "fattahi", "sfjs03.txt"),
        os.path.join(data_dir, "fattahi", "sfjs04.txt"),
        os.path.join(data_dir, "fattahi", "sfjs05.txt"),
        os.path.join(data_dir, "fattahi", "sfjs06.txt"),
        os.path.join(data_dir, "fattahi", "sfjs07.txt"),
        os.path.join(data_dir, "fattahi", "sfjs08.txt"),
        os.path.join(data_dir, "fattahi", "sfjs09.txt"),
        os.path.join(data_dir, "fattahi", "sfjs10.txt"),
        # Fattahi Medium
        os.path.join(data_dir, "fattahi", "mfjs01.txt"),
        os.path.join(data_dir, "fattahi", "mfjs02.txt"),
        os.path.join(data_dir, "fattahi", "mfjs03.txt"),
        # Brandimarte
        os.path.join(data_dir, "brandimarte", "mk01.txt"),
        os.path.join(data_dir, "brandimarte", "mk02.txt"),
    ]

    all_results = []
    loaded_instances = []

    # Uniform fair timeout: 60.0 seconds
    UNIFORM_TIMEOUT = 60.0

    for fpath in benchmark_files:
        if os.path.exists(fpath):
            inst = parse_fjs_file(fpath)
            loaded_instances.append(inst)
            res_list = run_single_comparison(inst, time_limit=UNIFORM_TIMEOUT)
            all_results.extend(res_list)

    df_results = pd.DataFrame(all_results)
    csv_path = os.path.join(results_dir, "benchmark_comparison.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\nAll comparative results saved to {csv_path}")

    # AMO Ablation Study on k1, sfjs01, sfjs02, sfjs03
    ablation_subset = [inst for inst in loaded_instances if inst.name in ("k1", "sfjs01", "sfjs02", "sfjs03")]
    df_amo = run_amo_ablation_study(ablation_subset)
    amo_csv_path = os.path.join(results_dir, "amo_ablation.csv")
    df_amo.to_csv(amo_csv_path, index=False)
    print(f"AMO ablation results saved to {amo_csv_path}")

    # Generate Publication Plots
    print("\nGenerating publication figures via cnsplots and matplotlib...")
    plot_cactus(df_results, os.path.join(figures_dir, "cactus_plot.png"))
    plot_makespan_comparison(df_results, os.path.join(figures_dir, "makespan_comparison.png"))
    plot_amo_ablation(df_amo, os.path.join(figures_dir, "amo_ablation.png"))

    # Generate Gantt Charts
    schedules = {}
    for row in all_results:
        if row['method'] == 'SAT-Inc (CaDiCaL)' and row['schedule'] is not None and row['instance'] in ('k1', 'sfjs01'):
            schedules[row['instance']] = row['schedule']

    if 'k1' in schedules:
        inst_k1 = next(i for i in loaded_instances if i.name == 'k1')
        plot_gantt_chart(schedules['k1'], inst_k1.num_machines, "Kacem K1", os.path.join(figures_dir, "gantt_k1.png"))

    if 'sfjs01' in schedules:
        inst_sfjs = next(i for i in loaded_instances if i.name == 'sfjs01')
        plot_gantt_chart(schedules['sfjs01'], inst_sfjs.num_machines, "Fattahi SFJS01", os.path.join(figures_dir, "gantt_sfjs01.png"))

    if 'k1' in schedules and 'sfjs01' in schedules:
        plot_combined_gantt(
            schedules['k1'], inst_k1.num_machines, "Kacem K1 ($4 \\times 5$)",
            schedules['sfjs01'], inst_sfjs.num_machines, "Fattahi SFJS01 ($2 \\times 2$)",
            os.path.join(figures_dir, "gantt_combined.png")
        )

    print("\nBenchmark suite and visualizer pipeline completed successfully!")


if __name__ == '__main__':
    main()
