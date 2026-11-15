"""
visualizer.py
Scientific visualization module for FJSSP using cnsplots and matplotlib.
Generates publication-quality figures:
- Cactus plots (Cumulative solving time for certified optimal instances)
- Makespan comparison barplots across all 13 benchmark instances
- AMO Encoding ablation comparison (Variables and Clauses)
- High-resolution Gantt charts (individual and stacked)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Import cnsplots
try:
    import cnsplots as cns
    CNS_AVAILABLE = True
except ImportError:
    CNS_AVAILABLE = False


def plot_cactus(results_df: pd.DataFrame, output_path: str):
    """
    Plots cumulative solving time (Cactus plot) strictly for instances certified optimal within timeout.
    """
    plt.figure(figsize=(8.5, 5.2), dpi=300)
    if CNS_AVAILABLE:
        cns.setup_matplotlib()

    methods = [
        'SAT-Inc (CaDiCaL)',
        'SAT-Inc (Glucose)',
        'SAT-NonInc (CaDiCaL)',
        'CP-SAT',
        'MILP-SCIP'
    ]
    colors = {
        'SAT-Inc (CaDiCaL)': '#1f77b4',
        'SAT-Inc (Glucose)': '#00a86b',
        'SAT-NonInc (CaDiCaL)': '#ff7f0e',
        'CP-SAT': '#9467bd',
        'MILP-SCIP': '#d62728'
    }
    markers = {
        'SAT-Inc (CaDiCaL)': 'o',
        'SAT-Inc (Glucose)': 'v',
        'SAT-NonInc (CaDiCaL)': 's',
        'CP-SAT': '^',
        'MILP-SCIP': 'D'
    }

    for method in methods:
        sub = results_df[(results_df['method'] == method) & (results_df['status'] == 'OPT')]
        if len(sub) == 0:
            continue
        times = np.sort(sub['solving_time'].values)
        cum_times = np.cumsum(times)
        x = np.arange(1, len(cum_times) + 1)

        c = colors.get(method, '#333333')
        m = markers.get(method, 'o')
        plt.plot(x, cum_times, label=method, color=c, marker=m, markersize=5.5, linewidth=1.8)

    plt.yscale('log')
    plt.xlabel("Number of instances certified optimal", fontsize=11, fontweight='bold')
    plt.ylabel("Cumulative solving time (s) [log scale]", fontsize=11, fontweight='bold')
    plt.title("Optimality Certification Performance (Cactus Plot)", fontsize=12, fontweight='bold', pad=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=10, loc='upper left')
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.15)
    plt.close()
    print(f"Saved Cactus plot to {output_path}")


def plot_makespan_comparison(results_df: pd.DataFrame, output_path: str):
    """
    Bar plot comparing returned makespans across all 13 benchmark instances.
    """
    plt.figure(figsize=(13.5, 6.2), dpi=300)
    if CNS_AVAILABLE:
        cns.setup_matplotlib()

    instances = [
        'k1', 'k2', 'k3',
        'sfjs01', 'sfjs02', 'sfjs03', 'sfjs04', 'sfjs05', 'sfjs06', 'sfjs07', 'sfjs08',
        'mk01', 'mk02'
    ]
    # Filter only available instances
    instances = [i for i in instances if i in results_df['instance'].values]

    desired_methods = ['SAT-Inc (CaDiCaL)', 'SAT-Inc (Glucose)', 'CP-SAT', 'MILP-SCIP']
    methods = [m for m in desired_methods if m in results_df['method'].unique()]

    x = np.arange(len(instances))
    width = 0.8 / len(methods)
    colors = ['#1f77b4', '#00a86b', '#9467bd', '#d62728']

    for idx, method in enumerate(methods):
        sub = results_df[results_df['method'] == method].set_index('instance')
        makespans = [sub.loc[inst]['makespan'] if inst in sub.index and pd.notnull(sub.loc[inst]['makespan']) else 0 for inst in instances]
        plt.bar(x + idx * width, makespans, width, label=method, color=colors[idx % len(colors)], alpha=0.88, edgecolor='black', linewidth=0.5)

    plt.xlabel("Benchmark Instances", fontsize=11, fontweight='bold')
    plt.ylabel("Makespan ($C_{\\max}$)", fontsize=11, fontweight='bold')
    plt.title("Comparison of Returned Makespans Across Benchmark Suites (60s Timeout)", fontsize=12, fontweight='bold', pad=12)
    plt.xticks(x + width * (len(methods) - 1) / 2, instances, rotation=45, ha='right', fontsize=9.5)
    plt.yticks(fontsize=9.5)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.15)
    plt.close()
    print(f"Saved Makespan comparison plot to {output_path}")


def plot_amo_ablation(amo_df: pd.DataFrame, output_path: str):
    """
    Plots formula complexity and clause scaling across 5 AMO encodings on k1 (m=5), k2 (m=7), and k3 (m=10).
    Uses 3 separate subpanels to eliminate dual y-axes for clear visual comparison.
    """
    import numpy as np
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.6), dpi=300)
    if CNS_AVAILABLE:
        cns.setup_matplotlib()

    encodings = ["pairwise", "seqcounter", "bitwise", "ladder", "totalizer"]
    labels = ["Pairwise", "SeqCounter", "Bitwise", "Ladder", "Totalizer"]

    # Panel 1: CNF Clauses on k1 (m=5, H=11)
    sub_k1 = amo_df[amo_df['instance'] == 'k1']
    clauses_k1 = [sub_k1[sub_k1['amo_type'] == enc]['num_clauses'].values[0] for enc in encodings]
    x = np.arange(len(labels))
    b1 = ax1.bar(x, clauses_k1, 0.55, color='#4575b4', alpha=0.9, edgecolor='black', linewidth=0.6)
    ax1.set_ylabel("Total CNF Clauses", fontsize=10.5, fontweight='bold')
    ax1.set_title(r"(a) Clauses on \texttt{k1} ($m=5, H=11$)", fontsize=11, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, rotation=20)
    ax1.set_ylim(6600, 6800)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)
    for rect in b1:
        h = rect.get_height()
        ax1.annotate(f'{int(h):,}', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # Panel 2: CNF Clauses on k3 (m=10, H=7)
    sub_k3 = amo_df[amo_df['instance'] == 'k3']
    clauses_k3 = [sub_k3[sub_k3['amo_type'] == enc]['num_clauses'].values[0] for enc in encodings]
    b2 = ax2.bar(x, clauses_k3, 0.55, color='#d73027', alpha=0.9, edgecolor='black', linewidth=0.6)
    ax2.set_ylabel("Total CNF Clauses", fontsize=10.5, fontweight='bold')
    ax2.set_title(r"(b) Clauses on \texttt{k3} ($m=10, H=7$)", fontsize=11, fontweight='bold', pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5, rotation=20)
    ax2.set_ylim(63800, 65000)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    for rect in b2:
        h = rect.get_height()
        ax2.annotate(f'{int(h):,}', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # Panel 3: Clause Difference Relative to Pairwise (Pairwise - Other)
    diff_data = []
    inst_names = [('k1', '$m=5$'), ('k2', '$m=7$'), ('k3', '$m=10$')]
    for inst, m_lbl in inst_names:
        sub = amo_df[amo_df['instance'] == inst]
        pw_clauses = sub[sub['amo_type'] == 'pairwise']['num_clauses'].values[0]
        sc_clauses = sub[sub['amo_type'] == 'seqcounter']['num_clauses'].values[0]
        bw_clauses = sub[sub['amo_type'] == 'bitwise']['num_clauses'].values[0]
        ld_clauses = sub[sub['amo_type'] == 'ladder']['num_clauses'].values[0]
        tot_clauses = sub[sub['amo_type'] == 'totalizer']['num_clauses'].values[0]
        diff_data.append({
            'inst': f'{inst} ({m_lbl})',
            'SeqCounter': pw_clauses - sc_clauses,
            'Ladder': pw_clauses - ld_clauses,
            'Bitwise': pw_clauses - bw_clauses,
            'Totalizer': pw_clauses - tot_clauses
        })

    x_diff = np.arange(len(inst_names))
    w_d = 0.2
    sc_diffs = [d['SeqCounter'] for d in diff_data]
    ld_diffs = [d['Ladder'] for d in diff_data]
    bw_diffs = [d['Bitwise'] for d in diff_data]
    tot_diffs = [d['Totalizer'] for d in diff_data]

    ax3.bar(x_diff - 1.5*w_d, sc_diffs, w_d, label='SeqCounter', color='#2ca02c', alpha=0.9, edgecolor='black', linewidth=0.6)
    ax3.bar(x_diff - 0.5*w_d, ld_diffs, w_d, label='Ladder', color='#ff7f0e', alpha=0.9, edgecolor='black', linewidth=0.6)
    ax3.bar(x_diff + 0.5*w_d, bw_diffs, w_d, label='Bitwise', color='#1f77b4', alpha=0.9, edgecolor='black', linewidth=0.6)
    ax3.bar(x_diff + 1.5*w_d, tot_diffs, w_d, label='Totalizer', color='#9467bd', alpha=0.9, edgecolor='black', linewidth=0.6)

    ax3.axhline(0, color='black', linestyle='-', linewidth=0.8)
    ax3.set_xticks(x_diff)
    ax3.set_xticklabels([d['inst'] for d in diff_data], fontsize=9.5)
    ax3.set_ylabel(r"Clause Savings ($\Delta = C_{\text{Pairwise}} - C_{\text{AMO}}$)", fontsize=10.5, fontweight='bold')
    ax3.set_title(r"(c) Savings vs Pairwise ($C_{\text{Pairwise}} - C_{\text{AMO}}$)", fontsize=11, fontweight='bold', pad=10)
    ax3.grid(axis='y', linestyle='--', alpha=0.4)
    ax3.legend(loc='upper left', framealpha=0.9, fontsize=9)

    for i in range(len(inst_names)):
        v = sc_diffs[i]
        offset = 8 if v >= 0 else -18
        ax3.annotate(f'{v:+d}', xy=(x_diff[i] - 1.5*w_d, v), xytext=(0, offset), textcoords="offset points",
                     ha='center', va='bottom', fontsize=8, fontweight='bold', color='#2ca02c')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.15)
    plt.close()
    print(f"Saved AMO ablation plot to {output_path}")


def plot_combined_gantt(schedule1: dict, num_machines1: int, title1: str,
                        schedule2: dict, num_machines2: int, title2: str,
                        output_path: str):
    """
    Plots two stacked Gantt charts vertically for publication.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.8), dpi=300)
    if CNS_AVAILABLE:
        cns.setup_matplotlib()

    cmap = plt.get_cmap('tab10')

    # Subplot 1
    ops1 = schedule1['operations']
    cmax1 = schedule1['makespan']
    jobs1 = sorted(list(set(op['job_id'] for op in ops1)))
    colors1 = {j: cmap(idx % 10) for idx, j in enumerate(jobs1)}

    for op in ops1:
        m, s, dur, j, op_idx = op['machine'], op['start_time'], op['duration'], op['job_id'], op['op_id']
        ax1.barh(m, dur, left=s, height=0.6, align='center', color=colors1[j], edgecolor='black', linewidth=0.8, alpha=0.9)
        ax1.text(s + dur / 2, m, f"J{j+1}.{op_idx+1}", ha='center', va='center',
                 color='white' if np.mean(colors1[j][:3]) < 0.6 else 'black', fontsize=8, fontweight='bold')

    ax1.set_yticks(range(num_machines1))
    ax1.set_yticklabels([f"M{m+1}" for m in range(num_machines1)], fontweight='bold', fontsize=9.5)
    ax1.set_title(f"(a) {title1} (Optimal $C^* = {cmax1}$)", fontsize=11, fontweight='bold', pad=8)
    ax1.axvline(x=cmax1, color='red', linestyle='--', linewidth=1.5, label=f"$C^* = {cmax1}$")
    p1 = [mpatches.Patch(color=colors1[j], label=f"Job {j+1}") for j in jobs1]
    p1.append(plt.Line2D([0], [0], color='red', linestyle='--', label=f"$C^* = {cmax1}$"))
    ax1.legend(handles=p1, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=8.5)
    ax1.grid(axis='x', linestyle=':', alpha=0.6)

    # Subplot 2
    ops2 = schedule2['operations']
    cmax2 = schedule2['makespan']
    jobs2 = sorted(list(set(op['job_id'] for op in ops2)))
    colors2 = {j: cmap(idx % 10) for idx, j in enumerate(jobs2)}

    for op in ops2:
        m, s, dur, j, op_idx = op['machine'], op['start_time'], op['duration'], op['job_id'], op['op_id']
        ax2.barh(m, dur, left=s, height=0.6, align='center', color=colors2[j], edgecolor='black', linewidth=0.8, alpha=0.9)
        ax2.text(s + dur / 2, m, f"J{j+1}.{op_idx+1}", ha='center', va='center',
                 color='white' if np.mean(colors2[j][:3]) < 0.6 else 'black', fontsize=8, fontweight='bold')

    ax2.set_yticks(range(num_machines2))
    ax2.set_yticklabels([f"M{m+1}" for m in range(num_machines2)], fontweight='bold', fontsize=9.5)
    ax2.set_xlabel("Time ($t$)", fontsize=10.5, fontweight='bold')
    ax2.set_title(f"(b) {title2} (Optimal $C^* = {cmax2}$)", fontsize=11, fontweight='bold', pad=8)
    ax2.axvline(x=cmax2, color='red', linestyle='--', linewidth=1.5, label=f"$C^* = {cmax2}$")
    p2 = [mpatches.Patch(color=colors2[j], label=f"Job {j+1}") for j in jobs2]
    p2.append(plt.Line2D([0], [0], color='red', linestyle='--', label=f"$C^* = {cmax2}$"))
    ax2.legend(handles=p2, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=8.5)
    ax2.grid(axis='x', linestyle=':', alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.15)
    plt.close()
    print(f"Saved Combined Gantt chart to {output_path}")
