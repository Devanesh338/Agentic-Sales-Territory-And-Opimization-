import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

def validate_solution_suite(
    assignments: List[Dict[str, Any]],
    total_docs: int,
    total_rx: float,
    total_wl: float,
    optimization_result: Dict[str, Any],
    reps: pd.DataFrame
) -> Tuple[Dict[str, bool], bool]:
    
    rep_list = reps["Rep_ID"].tolist()
    target_caps = optimization_result.get("target_workload", [])
    target_cap_map = dict(zip(rep_list, target_caps))
    
    cap_mode = optimization_result.get("cap_mode", "proportional")
    tol_wl = optimization_result.get("workload_tolerance", 0.14)
    max_disrupt_pct = optimization_result.get("max_disruption_ratio", 1.0)
    
    assignment_df = pd.DataFrame(assignments)
    if assignment_df.empty:
        checks = {
             "Every Doctor assigned exactly once": False,
             "No Doctor missing (Volume conserved)": False,
             "Total Rx potential preserved": False,
             "Total workload preserved": False,
             "Workload constraints satisfied": False,
             "Reassignment limit satisfied": False,
             "No invalid Representative ID": False,
             "Overall solution feasible": False,
        }
        return checks, False
        
    after_wl = assignment_df.groupby("Optimized_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
    after_wl_sum = assignment_df["Workload_Score"].sum()
    after_pot_sum = assignment_df["Potential_Score"].sum()
    
    # 1. Single Assignment & No Missing Doctors
    assigned_doctor_ids = set(assignment_df["Doctor_ID"].tolist())
    every_doc_assigned = (len(assigned_doctor_ids) == len(assignment_df)) # no duplicates
    
    checks = {
        "Every Doctor assigned exactly once": every_doc_assigned,
        "No Doctor missing (Volume conserved)": bool(len(assignment_df) == total_docs),
        "Total Rx potential preserved": bool(np.isclose(after_pot_sum, total_rx, atol=1e-2)),
        "Total workload preserved": bool(np.isclose(after_wl_sum, total_wl, atol=1e-2)),
        "Workload constraints satisfied": True,
        "Reassignment limit satisfied": True,
        "No invalid Representative ID": True,
        "Overall solution feasible": True,
    }

    # Validation: Representative ID check
    invalid_reps = set(assignment_df["Optimized_Rep"]) - set(rep_list)
    if invalid_reps:
        checks["No invalid Representative ID"] = False

    # Validation: Disruption constraint
    reassigned_count = (assignment_df["Current_Rep"] != assignment_df["Optimized_Rep"]).sum()
    reassigned_pct = (reassigned_count / total_docs) * 100.0 if total_docs > 0 else 0
    if reassigned_pct > (max_disrupt_pct * 100.0 + 1e-2):
        checks["Reassignment limit satisfied"] = False

    # Validation: Workload constraints
    for r_id, w_act in after_wl.items():
        t_cap = target_cap_map.get(r_id, 0)
        if cap_mode == "hard_cap":
            if w_act > t_cap + 1e-3:
                checks["Workload constraints satisfied"] = False
        else:
            lb = t_cap * (1.0 - tol_wl) - 1e-3
            ub = t_cap * (1.0 + tol_wl) + 1e-3
            if total_docs < len(reps):
                lb = 0.0
                max_doc_wl = assignment_df["Workload_Score"].max() if not assignment_df.empty else 0.0
                rep_max = reps.loc[reps["Rep_ID"] == r_id, "Max_Workload"].values[0]
                ub = min(float(rep_max), max(ub, max_doc_wl)) + 1e-3
            if not (lb <= w_act <= ub):
                checks["Workload constraints satisfied"] = False

    checks["Overall solution feasible"] = all(v for k, v in checks.items() if k != "Overall solution feasible")
    return checks, checks["Overall solution feasible"]
