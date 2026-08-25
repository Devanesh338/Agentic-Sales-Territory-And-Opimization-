import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from scipy.optimize import Bounds, LinearConstraint, milp

from .preprocessing import validate_datasets
from .config import BUSINESS_PROFILES, SPECIALTY_MEDICINE_AFFINITY
from .travel import compute_vectorized_travel_matrix, calculate_travel_time

#Checking whether the problem can be solved or not
def check_pre_milp_feasibility(total_wl: float, total_cap: float, cap_mode: str, workloads: np.ndarray, n_r: int) -> Tuple[bool, Optional[str]]:
    if n_r == 0 or len(workloads) == 0:
        return False, "Insufficient entities: Both Doctors and Reps count must be > 0."
    if total_cap <= 0:
        return False, "Total representative capacity must be greater than zero."
    if cap_mode == "hard_cap" and total_wl > total_cap:
        return False, f"Regional capacity deficit: Total demand ({total_wl:,.1f}) exceeds rep capacity ({total_cap:,.1f})."
    if cap_mode == "hard_cap" and max(workloads) > (total_cap / n_r) * 2.0:
        return False, "Outlier account detected: An individual doctor's workload score exceeds single rep tolerance limits."
    return True, None

#It tells which doctor is mapped with rep
def solve_hybrid_alignment(
    docs: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
    cap_mode: str = "proportional",
    tol_wl_override: Optional[float] = None,
    tol_pot_override: Optional[float] = None,
    max_disrupt_override: Optional[float] = None,
    dyn_speed_kmh: float = 30.0,
    dyn_circuity: float = 1.30
):
    config = BUSINESS_PROFILES.get(priority_name, BUSINESS_PROFILES[" Balance Territories (Recommended)"])
    w_t = config.get("travel_weight", 1.0)
    w_p = config.get("potential_weight", 0.8)
    w_d = config.get("disruption_weight", 1.5)
    w_m = config.get("medicine_weight", 2.5)

    tol_wl = tol_wl_override if tol_wl_override is not None else config.get("workload_tolerance", 0.14)
    tol_pot = tol_pot_override if tol_pot_override is not None else config.get("potential_tolerance", 0.20)
    max_disrupt = max_disrupt_override if max_disrupt_override is not None else config.get("max_disruption_pct", 1.0)

    n_h, n_r = len(docs), len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    # Vectorized travel time
    _, times = compute_vectorized_travel_matrix(docs, reps, avg_speed_kmh=dyn_speed_kmh, circuity=dyn_circuity)

    avg_travel = np.mean(times)
    workloads = docs["Workload_Score"].values
    potentials = docs["Potential_Score"].values
    total_wl, total_pot = workloads.sum(), potentials.sum()
    total_cap = reps["Max_Workload"].sum()
    mean_pot = np.mean(potentials)

    is_feasible, feas_err = check_pre_milp_feasibility(total_wl, total_cap, cap_mode, workloads, n_r)
    if not is_feasible:
        return None, times, None, None, tol_wl, tol_pot, max_disrupt, feas_err

    if cap_mode == "hard_cap":
        target_caps = reps["Max_Workload"].values.astype(float)
        ub_wl = target_caps
        lb_wl = np.zeros(n_r)
        target_pots = (reps["Max_Workload"].values.astype(float) / total_cap) * total_pot
    else:
        cap_weights = reps["Max_Workload"].values.astype(float)
        cap_shares = cap_weights / cap_weights.sum()
        target_caps = cap_shares * total_wl
        ub_wl = target_caps * (1.0 + tol_wl)
        lb_wl = target_caps * (1.0 - tol_wl)
        target_pots = cap_shares * total_pot

    ub_pot = target_pots * (1.0 + tol_pot)
    lb_pot = target_pots * (1.0 - tol_pot)

    if n_h < n_r:
        lb_wl = np.zeros(n_r)
        lb_pot = np.zeros(n_r)
        if len(workloads) > 0:
            ub_wl = np.minimum(reps["Max_Workload"].values.astype(float), np.maximum(ub_wl, workloads.max()))
        if len(potentials) > 0:
            ub_pot = np.maximum(ub_pot, potentials.max())

    # Construct Objective Cost Matrix with Medicine Mismatch Penalty
    cost_matrix = np.zeros((n_h, n_r))
    for i, h in docs.iterrows():
        h_spec = str(h.get("Specialty", "General Physician"))
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)

        for j, r in reps.iterrows():
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_pot + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0

            # Medicine affinity check (0 mismatch penalty if matching, 1.0 if mismatched)
            rep_med_type = str(r.get("Medicine_Type", ""))
            allowed_med_types = SPECIALTY_MEDICINE_AFFINITY.get(h_spec, ["General Medicine & Anti-Infective"])
            med_mismatch = 0.0 if rep_med_type in allowed_med_types else 1.0

            deterministic_tie_breaker = 1e-6 * ((i * n_r + j) / (n_h * n_r))
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt) + (w_m * med_mismatch) + deterministic_tie_breaker

    c = cost_matrix.flatten()

    A_eq = np.zeros((n_h, n_h * n_r))
    b_eq = np.ones(n_h)
    for i in range(n_h):
        for j in range(n_r):
            A_eq[i, i * n_r + j] = 1.0

    A_ub_wl = np.zeros((2 * n_r, n_h * n_r))
    b_ub_wl = np.zeros(2 * n_r)
    for j in range(n_r):
        for i in range(n_h):
            A_ub_wl[j, i * n_r + j] = workloads[i]
            A_ub_wl[n_r + j, i * n_r + j] = -workloads[i]
        b_ub_wl[j] = ub_wl[j]
        b_ub_wl[n_r + j] = -lb_wl[j]

    A_ub_pot = np.zeros((2 * n_r, n_h * n_r))
    b_ub_pot = np.zeros(2 * n_r)
    for j in range(n_r):
        for i in range(n_h):
            A_ub_pot[j, i * n_r + j] = potentials[i]
            A_ub_pot[n_r + j, i * n_r + j] = -potentials[i]
        b_ub_pot[j] = ub_pot[j]
        b_ub_pot[n_r + j] = -lb_pot[j]

    constraints_list = [A_eq, A_ub_wl, A_ub_pot]
    lhs_list = [b_eq, [-np.inf] * (2 * n_r), [-np.inf] * (2 * n_r)]
    rhs_list = [b_eq, b_ub_wl, b_ub_pot]

    if max_disrupt < 1.0:
        A_disrupt = np.zeros((1, n_h * n_r))
        for i, h in docs.iterrows():
            curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
            for j in range(n_r):
                if j != curr_rep_idx:
                    A_disrupt[0, i * n_r + j] = 1.0
        constraints_list.append(A_disrupt)
        lhs_list.append([-np.inf])
        rhs_list.append([max_disrupt * n_h])

    A_all = np.vstack(constraints_list)
    lhs = np.concatenate(lhs_list)
    rhs = np.concatenate(rhs_list)

    res = milp(
        c=c,
        integrality=np.ones(n_h * n_r),
        constraints=LinearConstraint(A_all, lhs, rhs),
        bounds=Bounds(0, 1),
        options={"disp": False}
    )

    if not res.success:
        error_reasons = []
        if cap_mode == "hard_cap" and total_wl > total_cap:
            error_reasons.append("Total workload exceeds total capacity.")
        if tol_wl <= 0.05:
            error_reasons.append(f"Very strict workload tolerance ({tol_wl}). Increasing workload tolerance may make the problem feasible.")
        if tol_pot <= 0.05:
            error_reasons.append(f"Very strict potential tolerance ({tol_pot}).")
        if max_disrupt == 0:
            error_reasons.append("Zero disruption is required, but the current allocation violates hard constraints.")
            
        reason_str = " ".join(error_reasons) if error_reasons else "The specified tolerances, capacity limits, or disruption limits cannot be met simultaneously."
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, f"Optimization Infeasible: {reason_str}"

    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, None

#Convert the optimizer's answer into actual doctor → rep assignments.

def extract_assignments(sol_rec: np.ndarray, doctors: pd.DataFrame, reps: pd.DataFrame, times: np.ndarray, dyn_speed: float, dyn_circuity: float) -> List[Dict[str, Any]]:
    total_doctors = len(doctors)
    rep_list = reps["Rep_ID"].tolist()
    rep_medtype_map = dict(zip(reps["Rep_ID"], reps["Medicine_Type"]))
    rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in reps.iterrows()}
    
    new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
    new_times = [times[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]
    
    def check_med_match(spec, rep_id):
        if rep_id in rep_medtype_map:
            med_type = rep_medtype_map[rep_id]
            return med_type in SPECIALTY_MEDICINE_AFFINITY.get(spec, ["General Medicine & Anti-Infective"])
        return False

    assignments = []
    for i, (_, h) in enumerate(doctors.iterrows()):
        curr_r = h.get("Current_Rep")
        new_r = new_reps[i]
        
        # Calculate before travel time
        if curr_r in rep_coord_map:
            b_tt = calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[curr_r][0], rep_coord_map[curr_r][1], avg_speed_kmh=dyn_speed, circuity=dyn_circuity)
        else:
            b_tt = new_times[i] # Fallback if unknown
            
        spec = str(h.get("Specialty", "General Physician"))
        
        assignments.append({
            "Doctor_ID": h["Doctor_ID"],
            "Current_Rep": curr_r,
            "Optimized_Rep": new_r,
            "Region": h.get("Region", "Unknown"),
            "Before_Travel_Time": float(b_tt),
            "New_Travel_Time": float(new_times[i]),
            "Before_Medicine_Matched": check_med_match(spec, curr_r),
            "Medicine_Matched": check_med_match(spec, new_r),
            "Potential_Score": float(h.get("Potential_Score", 0)),
            "Workload_Score": float(h.get("Workload_Score", 0))
        })
    return assignments

# Why did we move this doctor

def classify_reassignment_reason(assignment: dict, before_wl: dict, target_caps: dict) -> str:
    if assignment["Current_Rep"] == assignment["Optimized_Rep"]:
        return "Unchanged"
        
    curr_r = assignment["Current_Rep"]
    time_saved = assignment.get("Before_Travel_Time", 0) - assignment.get("New_Travel_Time", 0)
    pot_score = assignment.get("Potential_Score", 0)
    med_matched = assignment.get("Medicine_Matched", False)
    is_overloaded = before_wl.get(curr_r, 0) > target_caps.get(curr_r, 999999)

    if med_matched and not assignment.get("Before_Medicine_Matched", False):
        return "Therapy & Medicine Specialization"
    if is_overloaded:
        return "Capacity Constraint Relief"
    elif time_saved > 3.5:
        return "Travel Optimization"
    elif pot_score >= 600:
        return "High-Potential Realignment"
    return "Workload Equity Balancing"


# Is this sales rep being used properly
def get_util_status(util_pct: float) -> str:
    if util_pct < 80.0: return "Underutilized"
    elif util_pct <= 120.0: return "Balanced"
    return "Overutilized"

#Is this rep's actual workload within the allowed range
def get_constraint_status(actual: float, target_cap: float, tol_wl: float, cap_mode: str) -> str:
    if cap_mode == "hard_cap":
        return "Within Boundary" if actual <= target_cap + 1e-3 else "Outside Boundary"
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Boundary" if (lb <= actual <= ub) else "Outside Boundary"

#How far are my actual territories from their ideal targets
def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0

#It optimizes the current allocation
def optimize_region(
    doctors: pd.DataFrame, 
    reps: pd.DataFrame, 
    priority_name: str,
    cap_mode: str = "proportional",
    tol_wl_override: Optional[float] = None,
    tol_pot_override: Optional[float] = None,
    max_disrupt_override: Optional[float] = None,
    dyn_speed_kmh: float = 30.0,
    dyn_circuity: float = 1.30
) -> Dict[str, Any]:
    
    valid, err = validate_datasets(doctors, reps)
    if not valid:
        return {
            "status": "failed",
            "error": err,
            "assignments": []
        }
    
    if priority_name not in BUSINESS_PROFILES:
        return {
            "status": "failed",
            "error": f"Invalid priority_name. Choose from: {list(BUSINESS_PROFILES.keys())}",
            "assignments": []
        }
        
    sol_rec, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
        doctors, reps, priority_name, cap_mode, tol_wl_override, tol_pot_override, max_disrupt_override, dyn_speed_kmh, dyn_circuity
    )
        
    if sol_rec is None:
         return {
            "status": "failed",
            "error": err,
            "assignments": []
        }
        
    assignments = extract_assignments(sol_rec, doctors, reps, times, dyn_speed_kmh, dyn_circuity)
    
    # POST-SOLUTION VALIDATION
    from .validation import validate_solution_suite
    checks, is_valid = validate_solution_suite(
        assignments, len(doctors), doctors["Potential_Score"].sum(), doctors["Workload_Score"].sum(),
        {"target_workload": target_caps, "cap_mode": cap_mode, "workload_tolerance": tol_wl, "max_disruption_ratio": max_disrupt},
        reps
    )
    if not is_valid:
        failed_reasons = [k for k, v in checks.items() if not v]
        return {
            "status": "failed",
            "error": f"Post-optimization validation failed: {', '.join(failed_reasons)}",
            "assignments": []
        }
    
    # Calculate reassignment reasons
    b_wl = doctors.groupby("Current_Rep")["Workload_Score"].sum().to_dict()
    target_cap_map = dict(zip(reps["Rep_ID"].tolist(), target_caps))
    for a in assignments:
        a["Reason"] = classify_reassignment_reason(a, b_wl, target_cap_map)
    
    return {
        "status": "success",
        "assignments": assignments,
        "travel_times": times.tolist() if times is not None else [],
        "target_workload": target_caps.tolist() if target_caps is not None else [],
        "target_potential": target_pots.tolist() if target_pots is not None else [],
        "workload_tolerance": tol_wl,
        "potential_tolerance": tol_pot,
        "max_disruption_ratio": max_disrupt,
        "error": None,
        "cap_mode": cap_mode
    }
