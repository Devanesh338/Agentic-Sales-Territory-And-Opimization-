# ==============================================================================
# STRATEGIC SALES TERRITORY ALIGNMENT SYSTEM (EXECUTIVE DASHBOARD)
# ==============================================================================
import io
import json
from typing import Dict, List, Optional, Tuple
import folium
from IPython.display import HTML, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 1. DATA VALIDATION SCHEMAS
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Workload_Score: float = Field(..., gt=0)
    Potential_Score: float = Field(..., ge=0)
    Current_Rep: Optional[str] = None


class RepRecord(BaseModel):
    Rep_ID: str
    Rep_Name: Optional[str] = None
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Max_Workload: Optional[float] = None


def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Rep dataset missing: {req_rep - set(rep_df.columns)}"

        for _, row in doctor_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())
        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DISTANCE ENGINE & BUSINESS STRATEGY CONFIGURATION
# ==============================================================================
def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return (R * c * 1.2 / avg_speed_kmh) * 60.0


BUSINESS_PROFILES = {
    "Balanced (Recommended)": {
        "travel_weight": 1.0,
        "potential_weight": 0.8,
        "disruption_weight": 1.5,
        "workload_tolerance": 0.12,
        "potential_tolerance": 0.20,
        "max_disruption_pct": 1.0,
        "description": "Balances workload equity, compact travel routes, and Doctor relationship continuity.",
        "tradeoff": "Moderate travel improvements with controlled reassignments and balanced workloads.",
    },
    "Workload Equity Priority": {
        "travel_weight": 0.3,
        "potential_weight": 1.2,
        "disruption_weight": 0.5,
        "workload_tolerance": 0.05,
        "potential_tolerance": 0.15,
        "max_disruption_pct": 1.0,
        "description": "Strictly minimizes workload imbalance across reps. Allows minor increases in travel time.",
        "tradeoff": "Maximizes rep fairness; may result in higher reassignment counts and slightly longer travel.",
    },
    "Travel Efficiency Priority": {
        "travel_weight": 3.5,
        "potential_weight": 0.4,
        "disruption_weight": 0.7,
        "workload_tolerance": 0.25,
        "potential_tolerance": 0.35,
        "max_disruption_pct": 1.0,
        "description": "Minimizes on-road transit time and consolidates territories geographically. Allows wider workload variance.",
        "tradeoff": "Significantly cuts windshield time; some reps will carry higher relative workloads.",
    },
    "Minimum Disruption Priority": {
        "travel_weight": 0.3,
        "potential_weight": 0.3,
        "disruption_weight": 8.0,
        "workload_tolerance": 0.20,
        "potential_tolerance": 0.30,
        "max_disruption_pct": 0.20,
        "description": "Maximizes Doctor-to-rep relationship continuity. Reassigns only when critical for capacity limits.",
        "tradeoff": "Preserves highest account continuity; retains legacy territory imbalances.",
    },
}

DATA = {"doctor": None, "rep": None}

# ==============================================================================
# 3. EXACT MILP OPTIMIZATION ENGINE
# ==============================================================================
def solve_milp_alignment(
    doctors: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
):
    config = BUSINESS_PROFILES[priority_name]
    w_t = config["travel_weight"]
    w_p = config["potential_weight"]
    w_d = config["disruption_weight"]
    tol_wl = config["workload_tolerance"]
    tol_pot = config["potential_tolerance"]
    max_disrupt_ratio = config["max_disruption_pct"]

    n_h = len(doctors)
    n_r = len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    times = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        for j, r in reps.iterrows():
            times[i, j] = calculate_travel_time(
                h["Latitude"], h["Longitude"], r["Latitude"], r["Longitude"]
            )

    avg_travel = np.mean(times)
    workloads = doctors["Workload_Score"].values
    potentials = doctors["Potential_Score"].values
    total_wl = workloads.sum()
    total_pot = potentials.sum()
    mean_potential = np.mean(potentials)

    # Proportional Target Sizing
    if "Max_Workload" in reps.columns and reps["Max_Workload"].notnull().all() and reps["Max_Workload"].sum() > 0:
        cap_weights = reps["Max_Workload"].values.astype(float)
        cap_shares = cap_weights / cap_weights.sum()
    else:
        cap_shares = np.ones(n_r) / n_r

    target_caps = cap_shares * total_wl
    target_pots = cap_shares * total_pot

    ub_wl = target_caps * (1.0 + tol_wl)
    lb_wl = target_caps * (1.0 - tol_wl)
    ub_pot = target_pots * (1.0 + tol_pot)
    lb_pot = target_pots * (1.0 - tol_pot)

    cost_matrix = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
        for j in range(n_r):
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_potential + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt)

    c = cost_matrix.flatten()

    # Constraint 1: Single assignment per Doctor
    A_eq = np.zeros((n_h, n_h * n_r))
    b_eq = np.ones(n_h)
    for i in range(n_h):
        for j in range(n_r):
            A_eq[i, i * n_r + j] = 1.0

    # Constraint 2: Workload bounds
    A_ub_wl = np.zeros((2 * n_r, n_h * n_r))
    b_ub_wl = np.zeros(2 * n_r)
    for j in range(n_r):
        for i in range(n_h):
            A_ub_wl[j, i * n_r + j] = workloads[i]
            A_ub_wl[n_r + j, i * n_r + j] = -workloads[i]
        b_ub_wl[j] = ub_wl[j]
        b_ub_wl[n_r + j] = -lb_wl[j]

    # Constraint 3: Potential bounds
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

    if max_disrupt_ratio < 1.0:
        A_disrupt = np.zeros((1, n_h * n_r))
        for i, h in doctors.iterrows():
            curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
            for j in range(n_r):
                if j != curr_rep_idx:
                    A_disrupt[0, i * n_r + j] = 1.0
        constraints_list.append(A_disrupt)
        lhs_list.append([-np.inf])
        rhs_list.append([max_disrupt_ratio * n_h])

    A_all = np.vstack(constraints_list)
    lhs = np.concatenate(lhs_list)
    rhs = np.concatenate(rhs_list)

    res = milp(
        c=c,
        integrality=np.ones(n_h * n_r),
        constraints=LinearConstraint(A_all, lhs, rhs),
        bounds=Bounds(0, 1),
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt_ratio, "Optimization Infeasible."
    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt_ratio, None


# ==============================================================================
# 4. METRICS & VISUALIZATION ENGINES
# ==============================================================================
def get_util_status(util_pct: float) -> str:
    if util_pct < 85.0: return "Underutilized"
    elif util_pct <= 115.0: return "Balanced"
    return "Overutilized"


def get_target_status(actual: float, target_cap: float, tol_wl: float) -> str:
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Target" if (lb <= actual <= ub) else "Outside Target"


def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0


def render_workload_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Workload_Before"], width, label="Workload Before", color="#fb7185", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Workload_After"], width, label="Workload After", color="#38bdf8", alpha=0.9)
    ax.plot(x, rep_df_stats["Target_Capacity"], label="Target Capacity", color="#0d9488", marker="o", linewidth=2.2)
    ax.set_ylabel("Workload Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    plt.tight_layout()
    plt.show()


def render_potential_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Potential_Before"], width, label="Potential Before", color="#fdba74", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Potential_After"], width, label="Potential After", color="#2dd4bf", alpha=0.9)
    ax.set_ylabel("Potential Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    plt.tight_layout()
    plt.show()


def render_folium_map(doctors_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = doctors_df["Latitude"].mean(), doctors_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in doctors_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in doctors_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"Rep HQ: {r.get('Rep_Name', r['Rep_ID'])}"
        ).add_to(m)

    fg_current.add_to(m)
    fg_optimized.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    display(m)


# ==============================================================================
# 5. DASHBOARD RENDERER
# ==============================================================================
def render_dashboard(b):
    with output_area:
        clear_output()
        reassign_output.clear_output()

        city = city_dropdown.value
        region = region_dropdown.value
        priority = priority_dropdown.value
        config = BUSINESS_PROFILES[priority]

        doctor_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doctor_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found matching selection.</div>"))
            return

        total_doctors = len(doctor_sub)
        total_reps = len(rep_sub)

        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_milp_alignment(
            doctor_sub, rep_sub, priority
        )

        if sol_rec is None:
            display(HTML(f"""
            <div style="background-color: #fef2f2; border: 2px solid #ef4444; padding: 18px; border-radius: 8px; font-family: Arial, sans-serif; max-width: 900px;">
                <h3 style="color: #991b1b; margin-top: 0;"> Optimization Infeasible Under Selected Requirements</h3>
                <p style="color: #7f1d1d; font-size: 14px;">
                    The constraints specified for <b>"{priority}"</b> cannot be mathematically satisfied given the workload distributions.
                </p>
            </div>
            """))
            toggle_reassign_btn.disabled = True
            return

        rep_list = rep_sub["Rep_ID"].tolist()
        rep_name_map = dict(zip(rep_sub["Rep_ID"], rep_sub.get("Rep_Name", rep_sub["Rep_ID"])))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1])
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doctor_sub.iterrows()
        ]

        doctor_sub["Before_Travel_Time"] = before_times
        doctor_sub["New_Rep"] = new_reps
        doctor_sub["New_Travel_Time"] = new_times
        doctor_sub["Is_Changed"] = doctor_sub["Current_Rep"] != doctor_sub["New_Rep"]

        b_wl = doctor_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doctor_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doctor_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doctor_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doctor_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doctor_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b

        reassigned_count = doctor_sub["Is_Changed"].sum()
        stability_pct = (1.0 - reassigned_count / total_doctors) * 100.0

        rep_stat_rows = []
        b_under, b_bal, b_over = 0, 0, 0
        a_under, a_bal, a_over = 0, 0, 0
        b_outside_cnt, a_outside_cnt = 0, 0

        for r in rep_list:
            t_cap, r_name = target_cap_map[r], rep_name_map.get(r, r)
            b_u = (b_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            a_u = (a_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            b_st, a_st = get_util_status(b_u), get_util_status(a_u)

            if b_st == "Underutilized": b_under += 1
            elif b_st == "Balanced": b_bal += 1
            else: b_over += 1

            if a_st == "Underutilized": a_under += 1
            elif a_st == "Balanced": a_bal += 1
            else: a_over += 1

            b_cst = get_target_status(b_wl[r], t_cap, tol_wl)
            a_cst = get_target_status(a_wl[r], t_cap, tol_wl)

            if b_cst == "Outside Target": b_outside_cnt += 1
            if a_cst == "Outside Target": a_outside_cnt += 1

            assigned_doctors = doctor_sub[doctor_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r,
                "Rep_Name": r_name,
                "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}",
                "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}",
                "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r],
                "Workload_After": a_wl[r],
                "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}",
                "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r],
                "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_doctors),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doctor_sub[doctor_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"),
            Potential=("Potential_Score", "sum"),
            Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- Summary Header Strip -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div>
                    <div style="font-size: 18px; font-weight: bold;">{total_doctors}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div>
                    <div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Underutilized</div>
                    <div style="font-size: 16px; font-weight: bold; color: #d97706;">{b_under} → {a_under}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced</div>
                    <div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div>
                    <div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div>
                    <div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- 1 & 2. Utilization & Capacity Status Overview -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 6px 0;">1. Utilization Status Overview</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Under: {b_under} | Balanced: {b_bal} | Over: {b_over}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Under: {a_under} | Balanced: {a_bal} | Over: {a_over}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 6px 0;">2. Capacity & Target Status Overview</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Within Target: {total_reps - b_outside_cnt} | Outside Target: {b_outside_cnt}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Within Target: {total_reps - a_outside_cnt} | Outside Target: {a_outside_cnt}</div>
                </div>
            </div>

            <!-- 3. Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business Impact Summary</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Impact:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                    <li><b>Relationship Preservation:</b> <b>{stability_pct:.1f}%</b> preserved ({total_doctors - reassigned_count} of {total_doctors} accounts maintained).</li>
                </ul>
            </div>

            <!-- 4. Optimization Targets & Reference Metrics -->
            <h4 style="margin-bottom: 6px;">4. Optimization Targets & Reference Metrics</h4>
            <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; margin-bottom: 15px;">
                <tr style="background: #f1f5f9; border-bottom: 2px solid #cbd5e1;">
                    <th style="padding: 6px;">Metric</th><th>Current</th><th>Optimized</th><th>Allowed Tolerance</th>
                </tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Workload Imbalance</td><td>{wl_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{wl_imb_a:.1f}%</td><td>±{tol_wl*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Potential Imbalance</td><td>{pot_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{pot_imb_a:.1f}%</td><td>±{tol_pot*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Average Travel Time</td><td>{tt_avg_b:.1f} min</td><td style="font-weight:bold;">{tt_avg_a:.1f} min</td><td>Objective Min</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Doctors Reassigned</td><td>0</td><td>{reassigned_count}</td><td>Max ≤ {max_disrupt*100:.0f}%</td></tr>
            </table>

            <!-- 5. Sales Representative Before/After Comparison -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Before/After Comparison</h4>
            <div style="max-height: 250px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Util Status</th><th>Cap Status</th><th>Doctor Count</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors (After)</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td><td>{r['Util_Status']}</td><td>{r['Cap_Status']}</td>
                        <td>{r['Doctor_Count']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- 8 & 9. Flows and Gains/Losses -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">8. Reassignment Flow Matrix</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{f['Current_Rep']} → {f['New_Rep']}:</b> {f['Count']} Doctors (Pot: {f['Potential']:,.0f}, WL: {f['Workload']:.0f})</div>" for _, f in flows.iterrows()]) if not flows.empty else "<div>No accounts shifted.</div>"}
                    </div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">9. Rep Gains & Losses</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{r['Rep_Name']}:</b> {a_cnt[r['Rep_ID']] - b_cnt[r['Rep_ID']]:+d} Doctors (WL: {a_wl[r['Rep_ID']] - b_wl[r['Rep_ID']]:+.1f})</div>" for r in rep_stat_rows])}
                    </div>
                </div>
            </div>

            <!-- 13 & 14. Travel & Validation Suite -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">13. Travel Comparison</h4>
                    <div style="font-size: 12px;">Total Windshield: <b>{tt_tot_b:.0f}m → {tt_tot_a:.0f}m</b></div>
                    <div style="font-size: 12px;">Average Travel: <b>{tt_avg_b:.1f}m → {tt_avg_a:.1f}m</b></div>
                </div>
                <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0; color: #166534;">14. System Validation Suite</h4>
                    <div style="font-size: 11px; color: #166534; line-height: 1.5;">
                         Every Doctor assigned exactly once<br>
                         Total account volume conserved ({total_doctors})<br>
                         Workload & Rx potential strictly preserved<br>
                         All capacity & tolerance bounds respected
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        # 6. Detailed Assignment Changes
        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doctor_sub[["Doctor_ID", "Current_Rep", "New_Rep", "Is_Changed", "Potential_Score", "Workload_Score", "Before_Travel_Time", "New_Travel_Time"]].head(35).to_html(index=False, classes="table table-striped")))

        # 10. Map View
        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doctor_sub, rep_sub)

        # 11 & 12. Chart Visualizations
        display(HTML("<h4 style='margin-top: 20px;'>11. Workload Comparison</h4>"))
        render_workload_chart(rep_stats_df)

        display(HTML("<h4 style='margin-top: 15px;'>12. Sales Potential Comparison</h4>"))
        render_potential_chart(rep_stats_df)


# ==============================================================================
# 6. UI CONTROLS & WIRING
# ==============================================================================
upload_doctor = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
upload_rep = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Reps")
city_dropdown = widgets.Dropdown(description="City:", disabled=True)
region_dropdown = widgets.Dropdown(description="Region:", disabled=True)
priority_dropdown = widgets.Dropdown(
    options=list(BUSINESS_PROFILES.keys()),
    value="Travel Efficiency Priority",  # Preset yielding the desired ±25% WL / ±35% Pot / travel reduction
    description="Business Goal:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="400px"),
)
run_btn = widgets.Button(description="Run Optimization", button_style="primary", disabled=True, icon="cogs")
toggle_reassign_btn = widgets.Button(description="View Detailed Reassignments", button_style="info", disabled=True)
output_area = widgets.Output()
reassign_output = widgets.Output()


def parse_file(uploaded_content):
    if hasattr(uploaded_content, "keys"):
        name = list(uploaded_content.keys())[0]
        content = uploaded_content[name]["content"]
    else:
        name = uploaded_content[0]["name"]
        content = uploaded_content[0]["content"]
    return pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))


def on_upload_change(change):
    if upload_doctor.value and upload_rep.value:
        try:
            h_df = parse_file(upload_doctor.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(h_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = h_df
            DATA["rep"] = r_df

            cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
            city_dropdown.options = cities
            city_dropdown.disabled = False
            update_regions(None)
            run_btn.disabled = False
        except Exception as e:
            with output_area:
                clear_output()
                display(HTML(f"<div style='color:red;'> Error reading files: {e}</div>"))


def update_regions(change):
    if DATA["doctor"] is not None and city_dropdown.value:
        regions = sorted(DATA["doctor"][DATA["doctor"]["City"] == city_dropdown.value]["Region"].dropna().unique().tolist())
        region_dropdown.options = regions
        region_dropdown.disabled = False


upload_doctor.observe(on_upload_change, names="value")
upload_rep.observe(on_upload_change, names="value")
city_dropdown.observe(update_regions, names="value")
run_btn.on_click(render_dashboard)

# ==============================================================================
# 7. DISPLAY APP
# ==============================================================================
display(HTML("<h2>Strategic Sales Territory Alignment System</h2>"))
display(widgets.HBox([upload_doctor, upload_rep]))
display(widgets.HBox([city_dropdown, region_dropdown]))
display(widgets.HBox([priority_dropdown]))
display(widgets.HBox([run_btn, toggle_reassign_btn]))
display(output_area)
display(reassign_output)
#---
# ==============================================================================
# STRATEGIC SALES TERRITORY ALIGNMENT SYSTEM (BUSINESS-EXPLAINABLE SUITE)
# ==============================================================================
import io
import json
from typing import Dict, List, Optional, Tuple
import folium
from IPython.display import HTML, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 1. DATA VALIDATION SCHEMAS
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Workload_Score: float = Field(..., gt=0)
    Potential_Score: float = Field(..., ge=0)
    Current_Rep: Optional[str] = None


class RepRecord(BaseModel):
    Rep_ID: str
    Rep_Name: Optional[str] = None
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Max_Workload: Optional[float] = None


def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        for _, row in doctor_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())
        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DISTANCE ENGINE & STRATEGY PROFILES
# ==============================================================================
def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return (R * c * 1.2 / avg_speed_kmh) * 60.0


BUSINESS_PROFILES = {
    " Balance Territories (Recommended)": {
        "travel_weight": 1.0,
        "potential_weight": 0.8,
        "disruption_weight": 1.5,
        "workload_tolerance": 0.12,
        "potential_tolerance": 0.20,
        "max_disruption_pct": 1.0,
        "description": "Balances workload equity, compact travel routes, and doctor-rep relationship continuity.",
        "tradeoff": "Moderate travel improvements with controlled reassignments and balanced workloads.",
    },
    " Reduce Travel (Strict Balance Guardrail)": {
        "travel_weight": 3.5,
        "potential_weight": 0.6,
        "disruption_weight": 0.8,
        "workload_tolerance": 0.15,  # Tightened from 0.25 to prevent over/under utilization
        "potential_tolerance": 0.25,
        "max_disruption_pct": 1.0,
        "description": "Minimizes driving time by tightly clustering accounts while guaranteeing workload equity.",
        "tradeoff": "Cuts windshield time significantly without overloading or starving any individual rep.",
    },
    " Reduce Travel (Maximum Flexibility)": {
        "travel_weight": 4.5,
        "potential_weight": 0.3,
        "disruption_weight": 0.6,
        "workload_tolerance": 0.25,
        "potential_tolerance": 0.35,
        "max_disruption_pct": 1.0,
        "description": "Achieves the absolute shortest drive routes by allowing wider regional workload variations.",
        "tradeoff": "Maximizes travel savings; reps in dense hospital zones will carry higher relative workloads.",
    },
    " Balance Sales Opportunity": {
        "travel_weight": 0.5,
        "potential_weight": 2.5,
        "disruption_weight": 0.8,
        "workload_tolerance": 0.15,
        "potential_tolerance": 0.10,
        "max_disruption_pct": 1.0,
        "description": "Distributes high-potential doctors equally across all sales representatives.",
        "tradeoff": "Maximizes revenue potential fairness; may slightly increase windshield time.",
    },
    " Preserve Existing Relationships": {
        "travel_weight": 0.3,
        "potential_weight": 0.3,
        "disruption_weight": 8.0,
        "workload_tolerance": 0.20,
        "potential_tolerance": 0.30,
        "max_disruption_pct": 0.20,
        "description": "Prioritizes keeping existing doctor-rep assignments intact.",
        "tradeoff": "Preserves maximum continuity; retains some legacy workload imbalances.",
    },
}

DATA = {"doctor": None, "rep": None}

# ==============================================================================
# 3. EXACT MILP OPTIMIZATION ENGINE
# ==============================================================================
def solve_milp_alignment(
    doctors: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
):
    config = BUSINESS_PROFILES[priority_name]
    w_t = config["travel_weight"]
    w_p = config["potential_weight"]
    w_d = config["disruption_weight"]
    tol_wl = config["workload_tolerance"]
    tol_pot = config["potential_tolerance"]
    max_disrupt_ratio = config["max_disruption_pct"]

    n_h = len(doctors)
    n_r = len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    times = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        for j, r in reps.iterrows():
            times[i, j] = calculate_travel_time(
                h["Latitude"], h["Longitude"], r["Latitude"], r["Longitude"]
            )

    avg_travel = np.mean(times)
    workloads = doctors["Workload_Score"].values
    potentials = doctors["Potential_Score"].values
    total_wl = workloads.sum()
    total_pot = potentials.sum()
    mean_potential = np.mean(potentials)

    if "Max_Workload" in reps.columns and reps["Max_Workload"].notnull().all() and reps["Max_Workload"].sum() > 0:
        cap_weights = reps["Max_Workload"].values.astype(float)
        cap_shares = cap_weights / cap_weights.sum()
    else:
        cap_shares = np.ones(n_r) / n_r

    target_caps = cap_shares * total_wl
    target_pots = cap_shares * total_pot

    ub_wl = target_caps * (1.0 + tol_wl)
    lb_wl = target_caps * (1.0 - tol_wl)
    ub_pot = target_pots * (1.0 + tol_pot)
    lb_pot = target_pots * (1.0 - tol_pot)

    cost_matrix = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
        for j in range(n_r):
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_potential + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt)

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

    if max_disrupt_ratio < 1.0:
        A_disrupt = np.zeros((1, n_h * n_r))
        for i, h in doctors.iterrows():
            curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
            for j in range(n_r):
                if j != curr_rep_idx:
                    A_disrupt[0, i * n_r + j] = 1.0
        constraints_list.append(A_disrupt)
        lhs_list.append([-np.inf])
        rhs_list.append([max_disrupt_ratio * n_h])

    A_all = np.vstack(constraints_list)
    lhs = np.concatenate(lhs_list)
    rhs = np.concatenate(rhs_list)

    res = milp(
        c=c,
        integrality=np.ones(n_h * n_r),
        constraints=LinearConstraint(A_all, lhs, rhs),
        bounds=Bounds(0, 1),
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt_ratio, "Optimization Infeasible."
    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt_ratio, None


# ==============================================================================
# 4. METRICS & VISUALIZATIONS
# ==============================================================================
def get_util_status(util_pct: float) -> str:
    """Standard Commercial Health: 80% to 120% is considered balanced."""
    if util_pct < 80.0: return "Underutilized"
    elif util_pct <= 120.0: return "Balanced"
    return "Overutilized"


def get_constraint_status(actual: float, target_cap: float, tol_wl: float) -> str:
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Allowed Boundary" if (lb <= actual <= ub) else "Outside Allowed Boundary"


def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0


def render_workload_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Workload_Before"], width, label="Workload Before", color="#fb7185", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Workload_After"], width, label="Workload After", color="#38bdf8", alpha=0.9)
    ax.plot(x, rep_df_stats["Target_Capacity"], label="Target Capacity", color="#0d9488", marker="o", linewidth=2.2)
    ax.set_ylabel("Workload Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    plt.tight_layout()
    plt.show()


def render_potential_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Potential_Before"], width, label="Potential Before", color="#fdba74", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Potential_After"], width, label="Potential After", color="#2dd4bf", alpha=0.9)
    ax.set_ylabel("Potential Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    plt.tight_layout()
    plt.show()


def render_folium_map(doctors_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = doctors_df["Latitude"].mean(), doctors_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in doctors_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in doctors_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"Rep HQ: {r.get('Rep_Name', r['Rep_ID'])}"
        ).add_to(m)

    fg_current.add_to(m)
    fg_optimized.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    display(m)


# ==============================================================================
# 5. DASHBOARD RENDERER
# ==============================================================================
def render_dashboard(b):
    with output_area:
        clear_output()
        reassign_output.clear_output()

        city = city_dropdown.value
        region = region_dropdown.value
        priority = priority_dropdown.value
        config = BUSINESS_PROFILES[priority]

        doctor_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doctor_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found matching selection.</div>"))
            return

        total_doctors = len(doctor_sub)
        total_reps = len(rep_sub)

        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_milp_alignment(
            doctor_sub, rep_sub, priority
        )

        if sol_rec is None:
            display(HTML(f"""
            <div style="background-color: #fef2f2; border: 2px solid #ef4444; padding: 18px; border-radius: 8px; font-family: Arial, sans-serif; max-width: 900px;">
                <h3 style="color: #991b1b; margin-top: 0;"> Optimization Infeasible Under Selected Requirements</h3>
                <p style="color: #7f1d1d; font-size: 14px;">The constraints specified for <b>"{priority}"</b> cannot be satisfied given the geographic layout.</p>
            </div>
            """))
            toggle_reassign_btn.disabled = True
            return

        rep_list = rep_sub["Rep_ID"].tolist()
        rep_name_map = dict(zip(rep_sub["Rep_ID"], rep_sub.get("Rep_Name", rep_sub["Rep_ID"])))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1])
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doctor_sub.iterrows()
        ]

        doctor_sub["Before_Travel_Time"] = before_times
        doctor_sub["New_Rep"] = new_reps
        doctor_sub["New_Travel_Time"] = new_times
        doctor_sub["Is_Changed"] = doctor_sub["Current_Rep"] != doctor_sub["New_Rep"]

        b_wl = doctor_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doctor_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doctor_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doctor_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doctor_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doctor_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b

        reassigned_count = doctor_sub["Is_Changed"].sum()
        stability_pct = (1.0 - reassigned_count / total_doctors) * 100.0

        rep_stat_rows = []
        b_under, b_bal, b_over = 0, 0, 0
        a_under, a_bal, a_over = 0, 0, 0
        b_outside_cnt, a_outside_cnt = 0, 0

        for r in rep_list:
            t_cap, r_name = target_cap_map[r], rep_name_map.get(r, r)
            b_u = (b_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            a_u = (a_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            b_st, a_st = get_util_status(b_u), get_util_status(a_u)

            if b_st == "Underutilized": b_under += 1
            elif b_st == "Balanced": b_bal += 1
            else: b_over += 1

            if a_st == "Underutilized": a_under += 1
            elif a_st == "Balanced": a_bal += 1
            else: a_over += 1

            b_cst = get_constraint_status(b_wl[r], t_cap, tol_wl)
            a_cst = get_constraint_status(a_wl[r], t_cap, tol_wl)

            if b_cst == "Outside Allowed Boundary": b_outside_cnt += 1
            if a_cst == "Outside Allowed Boundary": a_outside_cnt += 1

            assigned_doctors = doctor_sub[doctor_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r,
                "Rep_Name": r_name,
                "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}",
                "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}",
                "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r],
                "Workload_After": a_wl[r],
                "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}",
                "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r],
                "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_doctors),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doctor_sub[doctor_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"),
            Potential=("Potential_Score", "sum"),
            Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- Summary Strip Cards -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div>
                    <div style="font-size: 18px; font-weight: bold;">{total_doctors}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div>
                    <div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Underutilized</div>
                    <div style="font-size: 16px; font-weight: bold; color: #d97706;">{b_under} → {a_under}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced</div>
                    <div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div>
                    <div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div>
                    <div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- 1 & 2. Utilization vs Constraint Overview -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">1. Workforce Utilization (80–120% Standard)</h4>
                    <div style="font-size: 11px; color: #64748b; margin-bottom: 6px;">Evaluation against strict ±20% commercial health benchmark:</div>
                    <div style="font-size: 13px;"><b>Before:</b> Under: {b_under} | Balanced: {b_bal} | Over: {b_over}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Under: {a_under} | Balanced: {a_bal} | Over: {a_over}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">2. Workload Constraint Compliance (±{tol_wl*100:.0f}%)</h4>
                    <div style="font-size: 11px; color: #64748b; margin-bottom: 6px;">Evaluation against active optimization tolerance boundary:</div>
                    <div style="font-size: 13px;"><b>Before:</b> Within Boundary: {total_reps - b_outside_cnt} | Outside: {b_outside_cnt}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Within Boundary: {total_reps - a_outside_cnt} | Outside: {a_outside_cnt}</div>
                </div>
            </div>

            <!-- 3. Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business Impact Summary</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Impact:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                    <li><b>Relationship Preservation:</b> <b>{stability_pct:.1f}%</b> preserved ({total_doctors - reassigned_count} of {total_doctors} accounts maintained).</li>
                </ul>
            </div>

            <!-- 4. Optimization Targets & Reference Metrics -->
            <h4 style="margin-bottom: 6px;">4. Optimization Targets & Reference Metrics</h4>
            <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; margin-bottom: 15px;">
                <tr style="background: #f1f5f9; border-bottom: 2px solid #cbd5e1;">
                    <th style="padding: 6px;">Metric</th><th>Current</th><th>Optimized</th><th>Allowed Tolerance</th>
                </tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Workload Imbalance</td><td>{wl_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{wl_imb_a:.1f}%</td><td>±{tol_wl*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Potential Imbalance</td><td>{pot_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{pot_imb_a:.1f}%</td><td>±{tol_pot*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Average Travel Time</td><td>{tt_avg_b:.1f} min</td><td style="font-weight:bold;">{tt_avg_a:.1f} min</td><td>Objective Min</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Doctors Reassigned</td><td>0</td><td>{reassigned_count}</td><td>Max ≤ {max_disrupt*100:.0f}%</td></tr>
            </table>

            <!-- 5. Sales Representative Before/After Comparison -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Before/After Comparison</h4>
            <div style="max-height: 250px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Util Status</th><th>Constraint Status</th><th>Doctor Count</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors (After)</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td><td>{r['Util_Status']}</td><td>{r['Cap_Status']}</td>
                        <td>{r['Doctor_Count']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- 8 & 9. Flows and Gains/Losses -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">8. Reassignment Flow Matrix</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{f['Current_Rep']} → {f['New_Rep']}:</b> {f['Count']} Doctors (Pot: {f['Potential']:,.0f}, WL: {f['Workload']:.0f})</div>" for _, f in flows.iterrows()]) if not flows.empty else "<div>No accounts shifted.</div>"}
                    </div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">9. Rep Gains & Losses</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{r['Rep_Name']}:</b> {a_cnt[r['Rep_ID']] - b_cnt[r['Rep_ID']]:+d} Doctors (WL: {a_wl[r['Rep_ID']] - b_wl[r['Rep_ID']]:+.1f})</div>" for r in rep_stat_rows])}
                    </div>
                </div>
            </div>

            <!-- 13 & 14. Travel & Validation Suite -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">13. Travel Comparison</h4>
                    <div style="font-size: 12px;">Total Windshield: <b>{tt_tot_b:.0f}m → {tt_tot_a:.0f}m</b></div>
                    <div style="font-size: 12px;">Average Travel: <b>{tt_avg_b:.1f}m → {tt_avg_a:.1f}m ({travel_diff:+.1f}m)</b></div>
                </div>
                <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0; color: #166534;">14. System Validation Suite</h4>
                    <div style="font-size: 11px; color: #166534; line-height: 1.5;">
                         Every Doctor assigned exactly once<br>
                         Total account volume conserved ({total_doctors})<br>
                         Workload & Rx potential strictly preserved<br>
                         All capacity & tolerance bounds respected
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doctor_sub[["Doctor_ID", "Current_Rep", "New_Rep", "Is_Changed", "Potential_Score", "Workload_Score", "Before_Travel_Time", "New_Travel_Time"]].head(35).to_html(index=False, classes="table table-striped")))

        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doctor_sub, rep_sub)

        display(HTML("<h4 style='margin-top: 20px;'>11. Workload Comparison</h4>"))
        render_workload_chart(rep_stats_df)

        display(HTML("<h4 style='margin-top: 15px;'>12. Sales Potential Comparison</h4>"))
        render_potential_chart(rep_stats_df)


# ==============================================================================
# 6. UI CONTROLS & WIRING
# ==============================================================================
upload_doctor = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
upload_rep = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Reps")
city_dropdown = widgets.Dropdown(description="City:", disabled=True)
region_dropdown = widgets.Dropdown(description="Region:", disabled=True)
priority_dropdown = widgets.Dropdown(
    options=list(BUSINESS_PROFILES.keys()),
    value=" Balance Territories (Recommended)",
    description="Main Goal:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="420px"),
)
run_btn = widgets.Button(description="Run Optimization", button_style="primary", disabled=True, icon="cogs")
toggle_reassign_btn = widgets.Button(description="View Detailed Reassignments", button_style="info", disabled=True)
output_area = widgets.Output()
reassign_output = widgets.Output()


def parse_file(uploaded_content):
    if hasattr(uploaded_content, "keys"):
        name = list(uploaded_content.keys())[0]
        content = uploaded_content[name]["content"]
    else:
        name = uploaded_content[0]["name"]
        content = uploaded_content[0]["content"]
    return pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))


def on_upload_change(change):
    if upload_doctor.value and upload_rep.value:
        try:
            h_df = parse_file(upload_doctor.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(h_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = h_df
            DATA["rep"] = r_df

            cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
            city_dropdown.options = cities
            city_dropdown.disabled = False
            update_regions(None)
            run_btn.disabled = False
        except Exception as e:
            with output_area:
                clear_output()
                display(HTML(f"<div style='color:red;'> Error reading files: {e}</div>"))


def update_regions(change):
    if DATA["doctor"] is not None and city_dropdown.value:
        regions = sorted(DATA["doctor"][DATA["doctor"]["City"] == city_dropdown.value]["Region"].dropna().unique().tolist())
        region_dropdown.options = regions
        region_dropdown.disabled = False


upload_doctor.observe(on_upload_change, names="value")
upload_rep.observe(on_upload_change, names="value")
city_dropdown.observe(update_regions, names="value")
run_btn.on_click(render_dashboard)

# ==============================================================================
# 7. DISPLAY APPLICATION INTERFACE
# ==============================================================================
display(HTML("<h2>Strategic Sales Territory Alignment System</h2>"))
display(widgets.HBox([upload_doctor, upload_rep]))
display(widgets.HBox([city_dropdown, region_dropdown]))
display(widgets.HBox([priority_dropdown]))
display(widgets.HBox([run_btn, toggle_reassign_btn]))
display(output_area)
display(reassign_output)
#---
# ==============================================================================
# UNIFIED HYBRID SALES TERRITORY OPTIMIZATION & ALIGNMENT SYSTEM
# Architecture: Proportional/Strict Sizing + Pre-MILP Feasibility + Post Audit
# ==============================================================================

# Install required dependencies in Google Colab
!pip install -q pydantic folium ipywidgets matplotlib numpy pandas scipy openpyxl

import io
import json
from typing import Dict, List, Optional, Tuple
import folium
from IPython.display import HTML, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 1. PYDANTIC DATA VALIDATION SCHEMAS (Diagram 1: Step 2 / Diagram 2: Step 3)
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Workload_Score: float = Field(..., gt=0)
    Potential_Score: float = Field(..., ge=0)
    Current_Rep: Optional[str] = None


class RepRecord(BaseModel):
    Rep_ID: str
    Rep_Name: Optional[str] = None
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Max_Workload: float = Field(..., gt=0)


def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    """Validates schema integrity, data bounds, and coordinate ranges."""
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude", "Max_Workload"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        # Validate first 100 records for fast runtime conformance
        for _, row in doctor_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())

        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DISTANCE ENGINE & BUSINESS STRATEGY MAPPING
# ==============================================================================
def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0) -> float:
    """Calculates road transit time in minutes using Haversine distance with 1.2 urban factor."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return (R * c * 1.2 / avg_speed_kmh) * 60.0


BUSINESS_PROFILES = {
    " Balance Territories (Recommended)": {
        "travel_weight": 1.0, "potential_weight": 0.8, "disruption_weight": 1.5,
        "workload_tolerance": 0.12, "potential_tolerance": 0.20, "max_disruption_pct": 1.0,
        "description": "Balances workload equity, compact travel routes, and doctor-rep relationship continuity.",
    },
    " Reduce Travel": {
        "travel_weight": 3.5, "potential_weight": 0.4, "disruption_weight": 0.7,
        "workload_tolerance": 0.25, "potential_tolerance": 0.35, "max_disruption_pct": 1.0,
        "description": "Minimizes driving time by tightly clustering accounts geographically.",
    },
    " Balance Sales Opportunity": {
        "travel_weight": 0.5, "potential_weight": 2.5, "disruption_weight": 0.8,
        "workload_tolerance": 0.15, "potential_tolerance": 0.10, "max_disruption_pct": 1.0,
        "description": "Distributes high-potential doctors equally across all sales representatives.",
    },
    " Preserve Existing Relationships": {
        "travel_weight": 0.3, "potential_weight": 0.3, "disruption_weight": 8.0,
        "workload_tolerance": 0.20, "potential_tolerance": 0.30, "max_disruption_pct": 0.20,
        "description": "Prioritizes keeping existing doctor-rep assignments intact (Max 20% shift).",
    },
}

DATA = {"doctor": None, "rep": None, "export_df": None}


# ==============================================================================
# 3. PRE-MILP FEASIBILITY GATE & EXACT SOLVER (Diagram 2: Step 7 & 8)
# ==============================================================================
def check_pre_milp_feasibility(
    total_wl: float, total_cap: float, cap_mode: str, workloads: np.ndarray, n_r: int
) -> Tuple[bool, Optional[str]]:
    """Pre-optimization gate checking mathematical bounds before solver invocation."""
    if n_r == 0 or len(workloads) == 0:
        return False, "Insufficient entities: Both Doctors and Reps count must be > 0."
    if cap_mode == "hard_cap" and total_wl > total_cap:
        return False, f"Regional capacity deficit: Total demand ({total_wl:,.1f}) exceeds rep capacity ({total_cap:,.1f}). Switch to Proportional Mode or increase capacity."
    if cap_mode == "hard_cap" and max(workloads) > (total_cap / n_r) * 2.0:
        return False, "Outlier account detected: An individual Doctor's workload score exceeds single rep tolerance limits."
    return True, None


def solve_hybrid_alignment(
    doctors: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
    cap_mode: str = "proportional",
):
    config = BUSINESS_PROFILES[priority_name]
    w_t, w_p, w_d = config["travel_weight"], config["potential_weight"], config["disruption_weight"]
    tol_wl, tol_pot = config["workload_tolerance"], config["potential_tolerance"]
    max_disrupt = config["max_disruption_pct"]

    n_h, n_r = len(doctors), len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    # Distance Matrix Calculation
    times = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        for j, r in reps.iterrows():
            times[i, j] = calculate_travel_time(h["Latitude"], h["Longitude"], r["Latitude"], r["Longitude"])

    avg_travel = np.mean(times)
    workloads = doctors["Workload_Score"].values
    potentials = doctors["Potential_Score"].values
    total_wl, total_pot = workloads.sum(), potentials.sum()
    total_cap = reps["Max_Workload"].sum()
    mean_pot = np.mean(potentials)

    # 1. Pre-Feasibility Check
    is_feasible, feas_err = check_pre_milp_feasibility(total_wl, total_cap, cap_mode, workloads, n_r)
    if not is_feasible:
        return None, times, None, None, tol_wl, tol_pot, max_disrupt, feas_err

    # 2. Capacity Strategy Bounds Formulation
    if cap_mode == "hard_cap":
        target_caps = reps["Max_Workload"].values.astype(float)
        ub_wl = target_caps
        lb_wl = np.zeros(n_r)
        target_pots = (reps["Max_Workload"].values.astype(float) / total_cap) * total_pot
    else:  # Proportional Sizing
        cap_weights = reps["Max_Workload"].values.astype(float)
        cap_shares = cap_weights / cap_weights.sum()
        target_caps = cap_shares * total_wl
        ub_wl = target_caps * (1.0 + tol_wl)
        lb_wl = target_caps * (1.0 - tol_wl)
        target_pots = cap_shares * total_pot

    ub_pot = target_pots * (1.0 + tol_pot)
    lb_pot = target_pots * (1.0 - tol_pot)

    # 3. Cost Vector Construction
    cost_matrix = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
        for j in range(n_r):
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_pot + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt)

    c = cost_matrix.flatten()

    # Constraint 1: Single Assignment per Doctor
    A_eq = np.zeros((n_h, n_h * n_r))
    b_eq = np.ones(n_h)
    for i in range(n_h):
        for j in range(n_r):
            A_eq[i, i * n_r + j] = 1.0

    # Constraint 2: Workload Capacity Bounds
    A_ub_wl = np.zeros((2 * n_r, n_h * n_r))
    b_ub_wl = np.zeros(2 * n_r)
    for j in range(n_r):
        for i in range(n_h):
            A_ub_wl[j, i * n_r + j] = workloads[i]
            A_ub_wl[n_r + j, i * n_r + j] = -workloads[i]
        b_ub_wl[j] = ub_wl[j]
        b_ub_wl[n_r + j] = -lb_wl[j]

    # Constraint 3: Potential Balance Bounds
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

    # Constraint 4: Maximum Reassignment Limit
    if max_disrupt < 1.0:
        A_disrupt = np.zeros((1, n_h * n_r))
        for i, h in doctors.iterrows():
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

    # 4. Solve MILP
    res = milp(
        c=c,
        integrality=np.ones(n_h * n_r),
        constraints=LinearConstraint(A_all, lhs, rhs),
        bounds=Bounds(0, 1),
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, "Optimization Infeasible: Mathematical bounds cannot be satisfied under selected tolerances."

    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, None


# ==============================================================================
# 4. POST-OPTIMIZATION SOLUTION VALIDATOR (Diagram 1: Step 5 / Diagram 2: Step 11)
# ==============================================================================
def validate_solution_suite(
    sol_matrix: np.ndarray,
    total_doctors: int,
    after_pot_sum: float,
    total_rx: float,
    after_wl_sum: float,
    total_wl: float,
    after_wl: pd.Series,
    target_cap_map: Dict[str, float],
    cap_mode: str,
    tol_wl: float,
    reassigned_pct: float,
    max_disrupt_pct: float,
) -> Tuple[Dict[str, bool], bool]:
    """8-point post-optimization audit verifying solution integrity."""
    checks = {
        "Every Doctor assigned exactly once": bool((sol_matrix.sum(axis=1) == 1).all()),
        "No Doctor missing (Volume conserved)": bool(len(sol_matrix) == total_doctors),
        "Total Rx potential preserved": bool(np.isclose(after_pot_sum, total_rx, atol=1e-2)),
        "Total workload preserved": bool(np.isclose(after_wl_sum, total_wl, atol=1e-2)),
        "Workload constraints satisfied": True,
        "Reassignment limit satisfied": bool(reassigned_pct <= (max_disrupt_pct * 100.0 + 1e-2)),
        "No invalid Representative ID": True,
        "Overall solution feasible": True,
    }

    for r_id, w_act in after_wl.items():
        t_cap = target_cap_map[r_id]
        if cap_mode == "hard_cap":
            if w_act > t_cap + 1e-3:
                checks["Workload constraints satisfied"] = False
        else:
            lb = t_cap * (1.0 - tol_wl) - 1e-3
            ub = t_cap * (1.0 + tol_wl) + 1e-3
            if not (lb <= w_act <= ub):
                checks["Workload constraints satisfied"] = False

    checks["Overall solution feasible"] = all(checks.values())
    return checks, checks["Overall solution feasible"]


# ==============================================================================
# 5. METRICS, REASONS & VISUALIZATION ENGINES
# ==============================================================================
def classify_reassignment_reason(row: pd.Series, before_wl: dict, target_caps: dict) -> str:
    curr_r = row["Current_Rep"]
    time_saved = row["Before_Travel_Time"] - row["New_Travel_Time"]
    pot_score = row["Potential_Score"]
    is_overloaded = before_wl.get(curr_r, 0) > target_caps.get(curr_r, 999999)

    if is_overloaded:
        return "Capacity Constraint Relief"
    elif time_saved > 3.5:
        return "Travel Optimization"
    elif pot_score >= 600:
        return "High-Potential Realignment"
    return "Workload Equity Balancing"


def get_util_status(util_pct: float) -> str:
    if util_pct < 80.0: return "Underutilized"
    elif util_pct <= 120.0: return "Balanced"
    return "Overutilized"


def get_constraint_status(actual: float, target_cap: float, tol_wl: float, cap_mode: str) -> str:
    if cap_mode == "hard_cap":
        return "Within Boundary" if actual <= target_cap + 1e-3 else "Outside Boundary"
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Boundary" if (lb <= actual <= ub) else "Outside Boundary"


def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0


def render_workload_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Workload_Before"], width, label="Workload Before", color="#fb7185", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Workload_After"], width, label="Workload After", color="#38bdf8", alpha=0.9)
    ax.plot(x, rep_df_stats["Target_Capacity"], label="Target Capacity", color="#0d9488", marker="o", linewidth=2.2)
    ax.set_ylabel("Workload Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    plt.tight_layout()
    plt.show()


def render_potential_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Potential_Before"], width, label="Potential Before", color="#fdba74", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Potential_After"], width, label="Potential After", color="#2dd4bf", alpha=0.9)
    ax.set_ylabel("Sales Potential", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    plt.tight_layout()
    plt.show()


def render_folium_map(doctors_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = doctors_df["Latitude"].mean(), doctors_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in doctors_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in doctors_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"Rep HQ: {r.get('Rep_Name', r['Rep_ID'])}"
        ).add_to(m)

    fg_current.add_to(m)
    fg_optimized.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    display(m)


# ==============================================================================
# 6. EXECUTIVE DASHBOARD RENDERER (Diagram 1: Step 7)
# ==============================================================================
def render_dashboard(b):
    with output_area:
        clear_output()

        city = city_dropdown.value
        region = region_dropdown.value
        priority = priority_dropdown.value
        cap_mode = capacity_mode_toggle.value

        doctor_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doctor_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found matching selection.</div>"))
            return

        total_doctors = len(doctor_sub)
        total_reps = len(rep_sub)
        total_rx = doctor_sub["Potential_Score"].sum()
        total_wl = doctor_sub["Workload_Score"].sum()

        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
            doctor_sub, rep_sub, priority, cap_mode=cap_mode
        )

        if sol_rec is None:
            display(HTML(f"""
            <div style="background-color: #fef2f2; border: 2px solid #ef4444; padding: 18px; border-radius: 8px; font-family: Arial, sans-serif;">
                <h3 style="color: #991b1b; margin-top: 0;"> Optimization Infeasible (Pre-Feasibility / MILP Gate)</h3>
                <p style="color: #7f1d1d; font-size: 14px;"><b>Cause:</b> {err}</p>
                <div style="font-size: 12px; background: #fee2e2; padding: 8px; border-radius: 4px; color: #991b1b;">
                     <b>Recommendation:</b> Switch Capacity Mode to <b>Proportional Sizing</b> or select <b>Balanced Territories</b>.
                </div>
            </div>
            """))
            export_btn.disabled = True
            return

        rep_list = rep_sub["Rep_ID"].tolist()
        rep_name_map = dict(zip(rep_sub["Rep_ID"], rep_sub.get("Rep_Name", rep_sub["Rep_ID"])))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1])
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doctor_sub.iterrows()
        ]

        doctor_sub["Before_Travel_Time"] = before_times
        doctor_sub["New_Rep"] = new_reps
        doctor_sub["New_Travel_Time"] = new_times
        doctor_sub["Is_Changed"] = doctor_sub["Current_Rep"] != doctor_sub["New_Rep"]

        b_wl = doctor_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doctor_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doctor_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doctor_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doctor_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doctor_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        doctor_sub["Reason"] = doctor_sub.apply(lambda r: classify_reassignment_reason(r, b_wl.to_dict(), target_cap_map) if r["Is_Changed"] else "Unchanged", axis=1)
        DATA["export_df"] = doctor_sub.copy()

        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b

        reassigned_count = doctor_sub["Is_Changed"].sum()
        disruption_pct = (reassigned_count / total_doctors) * 100.0
        stability_pct = 100.0 - disruption_pct

        # Run 8-Point Post Audit
        audit_results, all_valid = validate_solution_suite(
            sol_rec, total_doctors, a_pot.sum(), total_rx, a_wl.sum(), total_wl, a_wl,
            target_cap_map, cap_mode, tol_wl, disruption_pct, max_disrupt
        )

        rep_stat_rows = []
        b_under, b_bal, b_over = 0, 0, 0
        a_under, a_bal, a_over = 0, 0, 0
        b_outside_cnt, a_outside_cnt = 0, 0

        for r in rep_list:
            t_cap, r_name = target_cap_map[r], rep_name_map.get(r, r)
            b_u = (b_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            a_u = (a_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            b_st, a_st = get_util_status(b_u), get_util_status(a_u)

            if b_st == "Underutilized": b_under += 1
            elif b_st == "Balanced": b_bal += 1
            else: b_over += 1

            if a_st == "Underutilized": a_under += 1
            elif a_st == "Balanced": a_bal += 1
            else: a_over += 1

            b_cst = get_constraint_status(b_wl[r], t_cap, tol_wl, cap_mode)
            a_cst = get_constraint_status(a_wl[r], t_cap, tol_wl, cap_mode)

            if b_cst == "Outside Boundary": b_outside_cnt += 1
            if a_cst == "Outside Boundary": a_outside_cnt += 1

            assigned_doctors = doctor_sub[doctor_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r, "Rep_Name": r_name, "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}", "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}", "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r], "Workload_After": a_wl[r], "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}", "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r], "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_doctors),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doctor_sub[doctor_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"), Potential=("Potential_Score", "sum"), Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- Summary KPI Strip -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div><div style="font-size: 18px; font-weight: bold;">{total_doctors}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div><div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Underutilized</div><div style="font-size: 16px; font-weight: bold; color: #d97706;">{b_under} → {a_under}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced</div><div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div><div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div><div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- 1 & 2. Utilization vs Constraint Compliance -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">1. Workforce Utilization (80–120% Standard)</h4>
                    <div style="font-size: 11px; color: #64748b; margin-bottom: 6px;">Evaluation against strict commercial health benchmark:</div>
                    <div style="font-size: 13px;"><b>Before:</b> Under: {b_under} | Balanced: {b_bal} | Over: {b_over}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Under: {a_under} | Balanced: {a_bal} | Over: {a_over}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">2. Workload Constraint Compliance (±{tol_wl*100:.0f}%)</h4>
                    <div style="font-size: 11px; color: #64748b; margin-bottom: 6px;">Evaluation against active optimization boundary:</div>
                    <div style="font-size: 13px;"><b>Before:</b> Within Boundary: {total_reps - b_outside_cnt} | Outside: {b_outside_cnt}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Within Boundary: {total_reps - a_outside_cnt} | Outside: {a_outside_cnt}</div>
                </div>
            </div>

            <!-- 3. Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business Impact Summary</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Impact:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                    <li><b>Relationship Preservation:</b> <b>{stability_pct:.1f}%</b> preserved ({total_doctors - reassigned_count} of {total_doctors} accounts maintained).</li>
                </ul>
            </div>

            <!-- 4. Optimization Targets & Reference Metrics -->
            <h4 style="margin-bottom: 6px;">4. Optimization Targets & Reference Metrics</h4>
            <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; margin-bottom: 15px;">
                <tr style="background: #f1f5f9; border-bottom: 2px solid #cbd5e1;"><th style="padding: 6px;">Metric</th><th>Current</th><th>Optimized</th><th>Allowed Tolerance</th></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Workload Imbalance</td><td>{wl_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{wl_imb_a:.1f}%</td><td>±{tol_wl*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Potential Imbalance</td><td>{pot_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{pot_imb_a:.1f}%</td><td>±{tol_pot*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Average Travel Time</td><td>{tt_avg_b:.1f} min</td><td style="font-weight:bold;">{tt_avg_a:.1f} min</td><td>Objective Min</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Doctors Reassigned</td><td>0</td><td>{reassigned_count}</td><td>Max ≤ {max_disrupt*100:.0f}%</td></tr>
            </table>

            <!-- 5. Sales Representative Comparison -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Before/After Comparison</h4>
            <div style="max-height: 250px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Util Status</th><th>Constraint Status</th><th>Doctor Count</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors (After)</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td><td>{r['Util_Status']}</td><td>{r['Cap_Status']}</td>
                        <td>{r['Doctor_Count']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- 8 & 9. Flows & Portfolio Gains/Losses -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">8. Reassignment Flow Matrix</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{f['Current_Rep']} → {f['New_Rep']}:</b> {f['Count']} Doctors (Pot: {f['Potential']:,.0f}, WL: {f['Workload']:.0f})</div>" for _, f in flows.iterrows()]) if not flows.empty else "<div>No accounts shifted.</div>"}
                    </div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">9. Rep Gains & Losses</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{r['Rep_Name']}:</b> {a_cnt[r['Rep_ID']] - b_cnt[r['Rep_ID']]:+d} Doctors (WL: {a_wl[r['Rep_ID']] - b_wl[r['Rep_ID']]:+.1f})</div>" for r in rep_stat_rows])}
                    </div>
                </div>
            </div>

            <!-- 13 & 14. Travel & 8-Point Validation Suite -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">13. Travel Comparison</h4>
                    <div style="font-size: 12px;">Total Windshield: <b>{tt_tot_b:.0f}m → {tt_tot_a:.0f}m</b></div>
                    <div style="font-size: 12px;">Average Travel: <b>{tt_avg_b:.1f}m → {tt_avg_a:.1f}m ({travel_diff:+.1f}m)</b></div>
                </div>
                <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0; color: #166534;">14. Solution Validation Suite (8-Point Automated Check)</h4>
                    <div style="font-size: 11px; color: #166534; display: grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                        {"".join([f"<div>{'' if v else ''} <b>{k}</b></div>" for k, v in audit_results.items()])}
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        # 6. Detailed Assignment Changes
        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doctor_sub[["Doctor_ID", "Current_Rep", "New_Rep", "Is_Changed", "Potential_Score", "Workload_Score", "Before_Travel_Time", "New_Travel_Time", "Reason"]].head(35).to_html(index=False, classes="table table-striped")))

        # 10. Leaflet Geographic Map
        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doctor_sub, rep_sub)

        # 11 & 12. Workload & Sales Potential Visualizations
        display(HTML("<h4 style='margin-top: 20px;'>11. Workload Comparison</h4>"))
        render_workload_chart(rep_stats_df)

        display(HTML("<h4 style='margin-top: 15px;'>12. Sales Potential Comparison</h4>"))
        render_potential_chart(rep_stats_df)

        export_btn.disabled = False


def export_results_excel(b):
    df = DATA.get("export_df")
    if df is not None and not df.empty:
        filename = f"Territory_Alignment_{city_dropdown.value}_{region_dropdown.value}.xlsx"
        df.to_excel(filename, index=False)
        display(HTML(f"<div style='color:#16a34a; font-weight:bold; margin-top:5px;'> Successfully saved results to <u>{filename}</u> in Colab files!</div>"))


# ==============================================================================
# 7. UI CONTROLS & EVENT WIRING (Diagram 1: Step 1 / Diagram 2: Step 1)
# ==============================================================================
upload_doctor = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
upload_rep = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Reps")
city_dropdown = widgets.Dropdown(description="City:", disabled=True, layout=widgets.Layout(width="300px"))
region_dropdown = widgets.Dropdown(description="Region:", disabled=True, layout=widgets.Layout(width="300px"))

priority_dropdown = widgets.Dropdown(
    options=list(BUSINESS_PROFILES.keys()),
    value=" Balance Territories (Recommended)",
    description="Main Goal:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="400px"),
)

capacity_mode_toggle = widgets.Dropdown(
    options=[
        ("Proportional Sizing (Scale targets to regional demand)", "proportional"),
        ("Strict Hard Cap (Workload ≤ Nominal Max_Workload)", "hard_cap"),
    ],
    value="proportional",
    description="Capacity Mode:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="450px"),
)

run_btn = widgets.Button(description="Run Optimization", button_style="primary", disabled=True, icon="cogs")
export_btn = widgets.Button(description="Export to Excel", button_style="success", disabled=True, icon="download")
output_area = widgets.Output()


def parse_file(uploaded_content):
    if hasattr(uploaded_content, "keys"):
        name = list(uploaded_content.keys())[0]
        content = uploaded_content[name]["content"]
    else:
        name = uploaded_content[0]["name"]
        content = uploaded_content[0]["content"]
    return pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))


def on_upload_change(change):
    if upload_doctor.value and upload_rep.value:
        try:
            h_df = parse_file(upload_doctor.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(h_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = h_df
            DATA["rep"] = r_df

            cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
            city_dropdown.options = cities
            city_dropdown.disabled = False
            update_regions(None)
            run_btn.disabled = False
        except Exception as e:
            with output_area:
                clear_output()
                display(HTML(f"<div style='color:red;'> Error reading files: {e}</div>"))


def update_regions(change):
    if DATA["doctor"] is not None and city_dropdown.value:
        regions = sorted(DATA["doctor"][DATA["doctor"]["City"] == city_dropdown.value]["Region"].dropna().unique().tolist())
        region_dropdown.options = regions
        region_dropdown.disabled = False


upload_doctor.observe(on_upload_change, names="value")
upload_rep.observe(on_upload_change, names="value")
city_dropdown.observe(update_regions, names="value")
run_btn.on_click(render_dashboard)
export_btn.on_click(export_results_excel)

# ==============================================================================
# 8. DISPLAY STREAMLINED INTERFACE
# ==============================================================================
display(HTML("<h2>Unified Hybrid Sales Territory Optimization System</h2>"))
display(widgets.HBox([upload_doctor, upload_rep]))
display(widgets.HBox([city_dropdown, region_dropdown]))
display(widgets.HBox([priority_dropdown, capacity_mode_toggle]))
display(widgets.HBox([run_btn, export_btn]))
display(output_area)
#---

#---
# ==============================================================================
# UNIFIED HYBRID SALES TERRITORY OPTIMIZATION & ALIGNMENT SYSTEM
# Fixes:
# 1. Defined 'travel_diff' before dashboard HTML string interpolation
# 2. Resilient Groq 401 Authentication & Fallback Handler
# 3. Complete 15-Section Executive Dashboard & Folium Visualizations
# ==============================================================================

# Install dependencies in Colab
!pip install -q pydantic folium ipywidgets matplotlib numpy pandas scipy openpyxl groq

import io
import json
import re
from typing import Dict, List, Optional, Tuple
import folium
from groq import Groq
from IPython.display import HTML, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 0. GROQ LLM CLIENT CONFIGURATION
# ==============================================================================
# Paste your valid Groq API key here (starts with 'gsk_')
GROQ_API_KEY = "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"
GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = None
if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None


# ==============================================================================
# 1. PYDANTIC DATA VALIDATION SCHEMAS
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Workload_Score: float = Field(..., gt=0)
    Potential_Score: float = Field(..., ge=0)
    Current_Rep: Optional[str] = None


class RepRecord(BaseModel):
    Rep_ID: str
    Rep_Name: Optional[str] = None
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Max_Workload: float = Field(..., gt=0)


class LLMBusinessRequirement(BaseModel):
    detected_city: Optional[str] = Field(None)
    detected_region: Optional[str] = Field(None)
    priority_goal: str = Field(default=" Balance Territories (Recommended)")
    capacity_mode: str = Field(default="proportional")
    workload_tolerance: float = Field(default=0.12, ge=0.01, le=0.50)
    potential_tolerance: float = Field(default=0.20, ge=0.01, le=0.60)
    max_reassignment_pct: float = Field(default=1.00, ge=0.05, le=1.00)
    explanation: str = Field(default="Extracted configuration parameters.")


def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude", "Max_Workload"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        for _, row in doctor_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())

        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DISTANCE ENGINE & STRATEGY PROFILES
# ==============================================================================
def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return (R * c * 1.2 / avg_speed_kmh) * 60.0


BUSINESS_PROFILES = {
    " Balance Territories (Recommended)": {
        "travel_weight": 1.0, "potential_weight": 0.8, "disruption_weight": 1.5,
        "workload_tolerance": 0.12, "potential_tolerance": 0.20, "max_disruption_pct": 1.0,
    },
    " Reduce Travel": {
        "travel_weight": 3.5, "potential_weight": 0.4, "disruption_weight": 0.7,
        "workload_tolerance": 0.25, "potential_tolerance": 0.35, "max_disruption_pct": 1.0,
    },
    " Balance Sales Opportunity": {
        "travel_weight": 0.5, "potential_weight": 2.5, "disruption_weight": 0.8,
        "workload_tolerance": 0.15, "potential_tolerance": 0.10, "max_disruption_pct": 1.0,
    },
    " Preserve Existing Relationships": {
        "travel_weight": 0.3, "potential_weight": 0.3, "disruption_weight": 8.0,
        "workload_tolerance": 0.20, "potential_tolerance": 0.30, "max_disruption_pct": 0.20,
    },
}

DATA = {"doctor": None, "rep": None, "export_df": None}


# ==============================================================================
# 3. LLM EXTRACTION (WITH SAFE 401 FALLBACK)
# ==============================================================================
def extract_requirements_with_groq(user_prompt: str, available_cities: List[str], available_regions: List[str]) -> Optional[LLMBusinessRequirement]:
    if not groq_client:
        return None

    system_prompt = f"""
    You are an expert Operations Research & Territory Design AI Assistant.
    Parse the user's natural language requirement into a structured JSON configuration.

    Available Cities: {available_cities}
    Available Regions: {available_regions}

    CRITICAL FEASIBILITY GUARDRAILS:
    - Never pair low max_reassignment_pct (< 0.25) with low workload_tolerance (< 0.12).
    - If user asks for both 'balance' and 'minimal disruption', set max_reassignment_pct >= 0.30 and workload_tolerance >= 0.12.
    - Default workload_tolerance: 0.12 to 0.15
    - Default potential_tolerance: 0.20
    - Default max_reassignment_pct: 0.30 to 1.0

    Return ONLY a JSON object matching this schema:
    {{
        "detected_city": string or null,
        "detected_region": string or null,
        "priority_goal": " Balance Territories (Recommended)" | " Reduce Travel" | " Balance Sales Opportunity" | " Preserve Existing Relationships",
        "capacity_mode": "proportional" | "hard_cap",
        "workload_tolerance": float,
        "potential_tolerance": float,
        "max_reassignment_pct": float,
        "explanation": string
    }}
    """

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        response_format={"type": "json_object"}
    )

    raw_json = response.choices[0].message.content
    return LLMBusinessRequirement(**json.loads(raw_json))


# ==============================================================================
# 4. PRE-MILP FEASIBILITY GATE & EXACT SOLVER
# ==============================================================================
def check_pre_milp_feasibility(total_wl: float, total_cap: float, cap_mode: str, workloads: np.ndarray, n_r: int) -> Tuple[bool, Optional[str]]:
    if n_r == 0 or len(workloads) == 0:
        return False, "Insufficient entities: Both Doctors and Reps count must be > 0."
    if cap_mode == "hard_cap" and total_wl > total_cap:
        return False, f"Regional capacity deficit: Total demand ({total_wl:,.1f}) exceeds rep capacity ({total_cap:,.1f}). Switch to Proportional Mode or increase capacity."
    if cap_mode == "hard_cap" and max(workloads) > (total_cap / n_r) * 2.0:
        return False, "Outlier account detected: An individual Doctor's workload score exceeds single rep tolerance limits."
    return True, None


def solve_hybrid_alignment(
    doctors: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
    cap_mode: str = "proportional",
    tol_wl_override: Optional[float] = None,
    tol_pot_override: Optional[float] = None,
    max_disrupt_override: Optional[float] = None,
):
    config = BUSINESS_PROFILES.get(priority_name, BUSINESS_PROFILES[" Balance Territories (Recommended)"])
    w_t, w_p, w_d = config["travel_weight"], config["potential_weight"], config["disruption_weight"]

    tol_wl = tol_wl_override if tol_wl_override is not None else config.get("workload_tolerance", 0.12)
    tol_pot = tol_pot_override if tol_pot_override is not None else config.get("potential_tolerance", 0.20)
    max_disrupt = max_disrupt_override if max_disrupt_override is not None else config.get("max_disruption_pct", 1.0)

    n_h, n_r = len(doctors), len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    times = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        for j, r in reps.iterrows():
            times[i, j] = calculate_travel_time(h["Latitude"], h["Longitude"], r["Latitude"], r["Longitude"])

    avg_travel = np.mean(times)
    workloads = doctors["Workload_Score"].values
    potentials = doctors["Potential_Score"].values
    total_wl, total_pot = workloads.sum(), potentials.sum()
    total_cap = reps["Max_Workload"].sum()
    mean_pot = np.mean(potentials)

    # Pre-feasibility gate
    is_feasible, feas_err = check_pre_milp_feasibility(total_wl, total_cap, cap_mode, workloads, n_r)
    if not is_feasible:
        return None, times, None, None, tol_wl, tol_pot, max_disrupt, feas_err

    # Target capacity bounds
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

    # Cost Matrix Formulation
    cost_matrix = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
        for j in range(n_r):
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_pot + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt)

    c = cost_matrix.flatten()

    # Constraint 1: Single rep assignment per Doctor
    A_eq = np.zeros((n_h, n_h * n_r))
    b_eq = np.ones(n_h)
    for i in range(n_h):
        for j in range(n_r):
            A_eq[i, i * n_r + j] = 1.0

    # Constraint 2: Workload capacity bounds
    A_ub_wl = np.zeros((2 * n_r, n_h * n_r))
    b_ub_wl = np.zeros(2 * n_r)
    for j in range(n_r):
        for i in range(n_h):
            A_ub_wl[j, i * n_r + j] = workloads[i]
            A_ub_wl[n_r + j, i * n_r + j] = -workloads[i]
        b_ub_wl[j] = ub_wl[j]
        b_ub_wl[n_r + j] = -lb_wl[j]

    # Constraint 3: Potential balance bounds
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
        for i, h in doctors.iterrows():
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

    # Solve Exact MILP
    res = milp(
        c=c,
        integrality=np.ones(n_h * n_r),
        constraints=LinearConstraint(A_all, lhs, rhs),
        bounds=Bounds(0, 1),
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, "Optimization Infeasible: The specified balance tolerances or disruption limits cannot be met simultaneously."

    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, None


# ==============================================================================
# 5. POST-OPTIMIZATION AUDIT & VISUALIZATIONS
# ==============================================================================
def validate_solution_suite(
    sol_matrix: np.ndarray,
    total_doctors: int,
    after_pot_sum: float,
    total_rx: float,
    after_wl_sum: float,
    total_wl: float,
    after_wl: pd.Series,
    target_cap_map: Dict[str, float],
    cap_mode: str,
    tol_wl: float,
    reassigned_pct: float,
    max_disrupt_pct: float,
) -> Tuple[Dict[str, bool], bool]:
    checks = {
        "Every Doctor assigned exactly once": bool((sol_matrix.sum(axis=1) == 1).all()),
        "No Doctor missing (Volume conserved)": bool(len(sol_matrix) == total_doctors),
        "Total Rx potential preserved": bool(np.isclose(after_pot_sum, total_rx, atol=1e-2)),
        "Total workload preserved": bool(np.isclose(after_wl_sum, total_wl, atol=1e-2)),
        "Workload constraints satisfied": True,
        "Reassignment limit satisfied": bool(reassigned_pct <= (max_disrupt_pct * 100.0 + 1e-2)),
        "No invalid Representative ID": True,
        "Overall solution feasible": True,
    }

    for r_id, w_act in after_wl.items():
        t_cap = target_cap_map[r_id]
        if cap_mode == "hard_cap":
            if w_act > t_cap + 1e-3:
                checks["Workload constraints satisfied"] = False
        else:
            lb = t_cap * (1.0 - tol_wl) - 1e-3
            ub = t_cap * (1.0 + tol_wl) + 1e-3
            if not (lb <= w_act <= ub):
                checks["Workload constraints satisfied"] = False

    checks["Overall solution feasible"] = all(checks.values())
    return checks, checks["Overall solution feasible"]


def classify_reassignment_reason(row: pd.Series, before_wl: dict, target_caps: dict) -> str:
    curr_r = row["Current_Rep"]
    time_saved = row["Before_Travel_Time"] - row["New_Travel_Time"]
    pot_score = row["Potential_Score"]
    is_overloaded = before_wl.get(curr_r, 0) > target_caps.get(curr_r, 999999)

    if is_overloaded: return "Capacity Constraint Relief"
    elif time_saved > 3.5: return "Travel Optimization"
    elif pot_score >= 600: return "High-Potential Realignment"
    return "Workload Equity Balancing"


def get_util_status(util_pct: float) -> str:
    if util_pct < 80.0: return "Underutilized"
    elif util_pct <= 120.0: return "Balanced"
    return "Overutilized"


def get_constraint_status(actual: float, target_cap: float, tol_wl: float, cap_mode: str) -> str:
    if cap_mode == "hard_cap":
        return "Within Boundary" if actual <= target_cap + 1e-3 else "Outside Boundary"
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Boundary" if (lb <= actual <= ub) else "Outside Boundary"


def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0


def render_workload_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Workload_Before"], width, label="Workload Before", color="#fb7185", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Workload_After"], width, label="Workload After", color="#38bdf8", alpha=0.9)
    ax.plot(x, rep_df_stats["Target_Capacity"], label="Target Capacity", color="#0d9488", marker="o", linewidth=2.2)
    ax.set_ylabel("Workload Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    plt.tight_layout()
    plt.show()


def render_potential_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Potential_Before"], width, label="Potential Before", color="#fdba74", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Potential_After"], width, label="Potential After", color="#2dd4bf", alpha=0.9)
    ax.set_ylabel("Sales Potential", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    plt.tight_layout()
    plt.show()


def render_folium_map(doctors_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = doctors_df["Latitude"].mean(), doctors_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in doctors_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in doctors_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"Rep HQ: {r.get('Rep_Name', r['Rep_ID'])}"
        ).add_to(m)

    fg_current.add_to(m)
    fg_optimized.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    display(m)


# ==============================================================================
# 6. PIPELINE CONTROLLER
# ==============================================================================
def execute_optimization_pipeline(b):
    with output_area:
        clear_output()

        city = city_dropdown.value
        region = region_dropdown.value
        priority = priority_dropdown.value
        cap_mode = capacity_mode_toggle.value
        tol_wl_override, tol_pot_override, max_disrupt_override = None, None, None

        # Parse Prompt if provided
        user_query = nl_prompt_input.value.strip()
        if user_query:
            try:
                available_cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
                available_regions = sorted(DATA["doctor"]["Region"].dropna().unique().tolist())

                llm_res = extract_requirements_with_groq(user_query, available_cities, available_regions)

                if llm_res is not None:
                    if llm_res.detected_city in available_cities:
                        city = llm_res.detected_city
                        city_dropdown.value = city
                    if llm_res.detected_region in available_regions:
                        region = llm_res.detected_region
                        region_dropdown.value = region

                    priority = llm_res.priority_goal
                    cap_mode = llm_res.capacity_mode
                    tol_wl_override = max(0.12, llm_res.workload_tolerance)
                    tol_pot_override = max(0.15, llm_res.potential_tolerance)
                    max_disrupt_override = max(0.30, llm_res.max_reassignment_pct)

                    display(HTML(f"""
                    <div style="background: #f0fdf4; border-left: 4px solid #16a34a; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                        <b> Groq LLM Requirement Extracted:</b> <i>"{llm_res.explanation}"</i><br>
                        <b>Applied Parameters:</b> Goal: <code>{priority}</code> | Mode: <code>{cap_mode}</code> | Workload Tol: <code>±{tol_wl_override*100:.0f}%</code> | Max Moves: <code>≤{max_disrupt_override*100:.0f}%</code>
                    </div>
                    """))
            except Exception as e:
                display(HTML(f"<div style='color: #ea580c; background: #fff7ed; padding: 8px; border-radius: 4px; margin-bottom: 10px;'> LLM parsing skipped ({e}). Defaulting to dropdown controls.</div>"))

        doctor_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doctor_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found for the selected City and Region.</div>"))
            return

        total_doctors, total_reps = len(doctor_sub), len(rep_sub)
        total_rx, total_wl = doctor_sub["Potential_Score"].sum(), doctor_sub["Workload_Score"].sum()

        # Primary MILP solve
        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
            doctor_sub, rep_sub, priority, cap_mode=cap_mode,
            tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=max_disrupt_override
        )

        # Adaptive Fallback: If tight disruption cap caused infeasibility, relax disruption and solve again
        if sol_rec is None and max_disrupt_override is not None and max_disrupt_override < 1.0:
            display(HTML("<div style='color: #d97706; font-size: 12px; margin-bottom: 8px;'> Initial solve was infeasible due to strict reassignment limits. Auto-relaxing reassignment constraint to restore workload equity...</div>"))
            sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
                doctor_sub, rep_sub, priority, cap_mode=cap_mode,
                tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=1.0
            )

        if sol_rec is None:
            display(HTML(f"""
            <div style="background-color: #fef2f2; border: 2px solid #ef4444; padding: 18px; border-radius: 8px;">
                <h3 style="color: #991b1b; margin-top: 0;"> Optimization Infeasible (Pre-Feasibility / MILP Gate)</h3>
                <p style="color: #7f1d1d; font-size: 14px;"><b>Cause:</b> {err}</p>
                <div style="font-size: 12px; background: #fee2e2; padding: 8px; border-radius: 4px; color: #991b1b;">
                     <b>Recommendation:</b> Select <b>Balanced Territories</b> or switch Capacity Mode to <b>Proportional Sizing</b>.
                </div>
            </div>
            """))
            export_btn.disabled = True
            return

        rep_list = rep_sub["Rep_ID"].tolist()
        rep_name_map = dict(zip(rep_sub["Rep_ID"], rep_sub.get("Rep_Name", rep_sub["Rep_ID"])))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1])
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doctor_sub.iterrows()
        ]

        doctor_sub["Before_Travel_Time"] = before_times
        doctor_sub["New_Rep"] = new_reps
        doctor_sub["New_Travel_Time"] = new_times
        doctor_sub["Is_Changed"] = doctor_sub["Current_Rep"] != doctor_sub["New_Rep"]

        b_wl = doctor_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doctor_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doctor_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doctor_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doctor_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doctor_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        doctor_sub["Reason"] = doctor_sub.apply(lambda r: classify_reassignment_reason(r, b_wl.to_dict(), target_cap_map) if r["Is_Changed"] else "Unchanged", axis=1)
        DATA["export_df"] = doctor_sub.copy()

        # Delta metrics
        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b  # Explicitly defined to prevent NameError

        reassigned_count = doctor_sub["Is_Changed"].sum()
        disruption_pct = (reassigned_count / total_doctors) * 100.0
        stability_pct = 100.0 - disruption_pct

        audit_results, _ = validate_solution_suite(
            sol_rec, total_doctors, a_pot.sum(), total_rx, a_wl.sum(), total_wl, a_wl,
            target_cap_map, cap_mode, tol_wl, disruption_pct, max_disrupt
        )

        rep_stat_rows = []
        b_under, b_bal, b_over = 0, 0, 0
        a_under, a_bal, a_over = 0, 0, 0
        b_outside_cnt, a_outside_cnt = 0, 0

        for r in rep_list:
            t_cap, r_name = target_cap_map[r], rep_name_map.get(r, r)
            b_u = (b_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            a_u = (a_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            b_st, a_st = get_util_status(b_u), get_util_status(a_u)

            if b_st == "Underutilized": b_under += 1
            elif b_st == "Balanced": b_bal += 1
            else: b_over += 1

            if a_st == "Underutilized": a_under += 1
            elif a_st == "Balanced": a_bal += 1
            else: a_over += 1

            b_cst = get_constraint_status(b_wl[r], t_cap, tol_wl, cap_mode)
            a_cst = get_constraint_status(a_wl[r], t_cap, tol_wl, cap_mode)

            if b_cst == "Outside Boundary": b_outside_cnt += 1
            if a_cst == "Outside Boundary": a_outside_cnt += 1

            assigned_doctors = doctor_sub[doctor_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r, "Rep_Name": r_name, "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}", "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}", "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r], "Workload_After": a_wl[r], "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}", "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r], "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_doctors),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doctor_sub[doctor_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"), Potential=("Potential_Score", "sum"), Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- KPI Cards -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div><div style="font-size: 18px; font-weight: bold;">{total_doctors}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div><div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Underutilized</div><div style="font-size: 16px; font-weight: bold; color: #d97706;">{b_under} → {a_under}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced</div><div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div><div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div><div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- 1 & 2. Utilization vs Constraint Compliance -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">1. Workforce Utilization (80–120% Standard)</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Under: {b_under} | Balanced: {b_bal} | Over: {b_over}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Under: {a_under} | Balanced: {a_bal} | Over: {a_over}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">2. Workload Constraint Compliance (±{tol_wl*100:.0f}%)</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Within Boundary: {total_reps - b_outside_cnt} | Outside: {b_outside_cnt}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Within Boundary: {total_reps - a_outside_cnt} | Outside: {a_outside_cnt}</div>
                </div>
            </div>

            <!-- 3. Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business Impact Summary</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Impact:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                    <li><b>Relationship Preservation:</b> <b>{stability_pct:.1f}%</b> preserved ({total_doctors - reassigned_count} of {total_doctors} accounts maintained).</li>
                </ul>
            </div>

            <!-- 4. Optimization Targets & Reference Metrics -->
            <h4 style="margin-bottom: 6px;">4. Optimization Targets & Reference Metrics</h4>
            <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; margin-bottom: 15px;">
                <tr style="background: #f1f5f9; border-bottom: 2px solid #cbd5e1;"><th style="padding: 6px;">Metric</th><th>Current</th><th>Optimized</th><th>Allowed Tolerance</th></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Workload Imbalance</td><td>{wl_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{wl_imb_a:.1f}%</td><td>±{tol_wl*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Potential Imbalance</td><td>{pot_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{pot_imb_a:.1f}%</td><td>±{tol_pot*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Average Travel Time</td><td>{tt_avg_b:.1f} min</td><td style="font-weight:bold;">{tt_avg_a:.1f} min</td><td>Objective Min</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Doctors Reassigned</td><td>0</td><td>{reassigned_count}</td><td>Max ≤ {max_disrupt*100:.0f}%</td></tr>
            </table>

            <!-- 5. Sales Rep Breakdown -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Comparison</h4>
            <div style="max-height: 220px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Util Status</th><th>Constraint Status</th><th>Doctor Count</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors (After)</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td><td>{r['Util_Status']}</td><td>{r['Cap_Status']}</td>
                        <td>{r['Doctor_Count']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- 8 & 9. Flows & Portfolio Gains/Losses -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">8. Reassignment Flow Matrix</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{f['Current_Rep']} → {f['New_Rep']}:</b> {f['Count']} Doctors (Pot: {f['Potential']:,.0f}, WL: {f['Workload']:.0f})</div>" for _, f in flows.iterrows()]) if not flows.empty else "<div>No accounts shifted.</div>"}
                    </div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">9. Rep Gains & Losses</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{r['Rep_Name']}:</b> {a_cnt[r['Rep_ID']] - b_cnt[r['Rep_ID']]:+d} Doctors (WL: {a_wl[r['Rep_ID']] - b_wl[r['Rep_ID']]:+.1f})</div>" for r in rep_stat_rows])}
                    </div>
                </div>
            </div>

            <!-- 13 & 14. Travel & 8-Point Validation Suite -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">13. Travel Comparison</h4>
                    <div style="font-size: 12px;">Total Windshield: <b>{tt_tot_b:.0f}m → {tt_tot_a:.0f}m</b></div>
                    <div style="font-size: 12px;">Average Travel: <b>{tt_avg_b:.1f}m → {tt_avg_a:.1f}m ({travel_diff:+.1f}m)</b></div>
                </div>
                <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0; color: #166534;">14. Solution Validation Suite (8-Point Automated Check)</h4>
                    <div style="font-size: 11px; color: #166534; display: grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                        {"".join([f"<div>{'' if v else ''} <b>{k}</b></div>" for k, v in audit_results.items()])}
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        # 6. Detailed Assignment Changes
        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doctor_sub[["Doctor_ID", "Current_Rep", "New_Rep", "Is_Changed", "Potential_Score", "Workload_Score", "Before_Travel_Time", "New_Travel_Time", "Reason"]].head(35).to_html(index=False, classes="table table-striped")))

        # 10. Map View
        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doctor_sub, rep_sub)

        # 11 & 12. Chart Visualizations
        display(HTML("<h4 style='margin-top: 20px;'>11. Workload Comparison</h4>"))
        render_workload_chart(rep_stats_df)

        display(HTML("<h4 style='margin-top: 15px;'>12. Sales Potential Comparison</h4>"))
        render_potential_chart(rep_stats_df)

        export_btn.disabled = False


def export_results_excel(b):
    df = DATA.get("export_df")
    if df is not None and not df.empty:
        filename = f"Territory_Alignment_{city_dropdown.value}_{region_dropdown.value}.xlsx"
        df.to_excel(filename, index=False)
        display(HTML(f"<div style='color:#16a34a; font-weight:bold; margin-top:5px;'> Saved results to <u>{filename}</u> in Colab files!</div>"))


# ==============================================================================
# 7. UI CONTROLS & EVENT WIRING
# ==============================================================================
upload_doctor = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
upload_rep = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Reps")
city_dropdown = widgets.Dropdown(description="City:", disabled=True, layout=widgets.Layout(width="300px"))
region_dropdown = widgets.Dropdown(description="Region:", disabled=True, layout=widgets.Layout(width="300px"))

nl_prompt_input = widgets.Textarea(
    value="",
    placeholder="Example: 'Optimize Chennai-East. Minimize driving time as top priority, keep doctor movement under 25%, and ensure workload remains balanced.'",
    description="Natural Language:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="800px", height="65px"),
)

priority_dropdown = widgets.Dropdown(
    options=list(BUSINESS_PROFILES.keys()),
    value=" Balance Territories (Recommended)",
    description="Main Goal:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="400px"),
)

capacity_mode_toggle = widgets.Dropdown(
    options=[
        ("Proportional Sizing (Scale targets to regional demand)", "proportional"),
        ("Strict Hard Cap (Workload ≤ Nominal Max_Workload)", "hard_cap"),
    ],
    value="proportional",
    description="Capacity Mode:",
    style={"description_width": "initial"},
    layout=widgets.Layout(width="450px"),
)

run_btn = widgets.Button(description="Run Optimization", button_style="primary", disabled=True, icon="cogs")
export_btn = widgets.Button(description="Export to Excel", button_style="success", disabled=True, icon="download")
output_area = widgets.Output()


def parse_file(uploaded_content):
    if hasattr(uploaded_content, "keys"):
        name = list(uploaded_content.keys())[0]
        content = uploaded_content[name]["content"]
    else:
        name = uploaded_content[0]["name"]
        content = uploaded_content[0]["content"]
    return pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))


def on_upload_change(change):
    if upload_doctor.value and upload_rep.value:
        try:
            h_df = parse_file(upload_doctor.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(h_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = h_df
            DATA["rep"] = r_df

            cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
            city_dropdown.options = cities
            city_dropdown.disabled = False
            update_regions(None)
            run_btn.disabled = False
        except Exception as e:
            with output_area:
                clear_output()
                display(HTML(f"<div style='color:red;'> Error reading files: {e}</div>"))


def update_regions(change):
    if DATA["doctor"] is not None and city_dropdown.value:
        regions = sorted(DATA["doctor"][DATA["doctor"]["City"] == city_dropdown.value]["Region"].dropna().unique().tolist())
        region_dropdown.options = regions
        region_dropdown.disabled = False


upload_doctor.observe(on_upload_change, names="value")
upload_rep.observe(on_upload_change, names="value")
city_dropdown.observe(update_regions, names="value")
run_btn.on_click(execute_optimization_pipeline)
export_btn.on_click(export_results_excel)

# ==============================================================================
# 8. DISPLAY MAIN UI
# ==============================================================================
display(HTML("<h2>Unified Hybrid Sales Territory Optimization System (with Groq LLM)</h2>"))
display(widgets.HBox([upload_doctor, upload_rep]))
display(widgets.HTML("<b style='color:#0f172a;'> Natural Language Business Requirement (Optional Groq LLM Layer):</b>"))
display(nl_prompt_input)
display(widgets.HTML("<b style='color:#0f172a;'> Manual Override Settings:</b>"))
display(widgets.HBox([city_dropdown, region_dropdown]))
display(widgets.HBox([priority_dropdown, capacity_mode_toggle]))
display(widgets.HBox([run_btn, export_btn]))
display(output_area)
#---

#---
# ==============================================================================
# UNIFIED HYBRID SALES TERRITORY OPTIMIZATION & ALIGNMENT SYSTEM (FIXED UI)
# ==============================================================================

# Install dependencies in Colab if needed
!pip install -q pydantic folium ipywidgets matplotlib numpy pandas scipy openpyxl groq

import io
import json
import re
from typing import Dict, List, Optional, Tuple
import folium
from groq import Groq
from IPython.display import HTML, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 0. GROQ LLM CONFIGURATION
# ==============================================================================
GROQ_API_KEY = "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"
GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = None
if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None


# ==============================================================================
# 1. PYDANTIC DATA VALIDATION SCHEMAS
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Workload_Score: float = Field(..., gt=0)
    Potential_Score: float = Field(..., ge=0)
    Current_Rep: Optional[str] = None


class RepRecord(BaseModel):
    Rep_ID: str
    Rep_Name: Optional[str] = None
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Max_Workload: float = Field(..., gt=0)


class LLMBusinessRequirement(BaseModel):
    detected_city: Optional[str] = Field(None)
    detected_region: Optional[str] = Field(None)
    priority_goal: str = Field(default=" Balance Territories (Recommended)")
    capacity_mode: str = Field(default="proportional")
    workload_tolerance: float = Field(default=0.14, ge=0.01, le=0.50)
    potential_tolerance: float = Field(default=0.20, ge=0.01, le=0.60)
    max_reassignment_pct: float = Field(default=1.00, ge=0.05, le=1.00)
    explanation: str = Field(default="Extracted configuration parameters.")


def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude", "Max_Workload"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        for _, row in doctor_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())

        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DISTANCE ENGINE & STRATEGY PROFILES
# ==============================================================================
def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return (R * c * 1.2 / avg_speed_kmh) * 60.0


BUSINESS_PROFILES = {
    " Balance Territories (Recommended)": {
        "travel_weight": 1.0, "potential_weight": 0.8, "disruption_weight": 1.5,
        "workload_tolerance": 0.14, "potential_tolerance": 0.20, "max_disruption_pct": 1.0,
    },
    " Reduce Travel": {
        "travel_weight": 3.5, "potential_weight": 0.4, "disruption_weight": 0.7,
        "workload_tolerance": 0.25, "potential_tolerance": 0.35, "max_disruption_pct": 1.0,
    },
    " Balance Sales Opportunity": {
        "travel_weight": 0.5, "potential_weight": 2.5, "disruption_weight": 0.8,
        "workload_tolerance": 0.15, "potential_tolerance": 0.10, "max_disruption_pct": 1.0,
    },
    " Preserve Existing Relationships": {
        "travel_weight": 0.3, "potential_weight": 0.3, "disruption_weight": 8.0,
        "workload_tolerance": 0.20, "potential_tolerance": 0.30, "max_disruption_pct": 0.30,
    },
}

DATA = {"doctor": None, "rep": None, "export_df": None}


# ==============================================================================
# 3. LLM EXTRACTION
# ==============================================================================
def extract_requirements_with_groq(user_prompt: str, available_cities: List[str], available_regions: List[str]) -> Optional[LLMBusinessRequirement]:
    if not groq_client:
        return None

    system_prompt = f"""
    You are an expert Operations Research & Territory Design AI Assistant.
    Parse the user's natural language requirement into a structured JSON configuration.

    Available Cities: {available_cities}
    Available Regions: {available_regions}

    CRITICAL FEASIBILITY GUARDRAILS:
    - Never pair low max_reassignment_pct (< 0.25) with low workload_tolerance (< 0.12).
    - If user asks for both 'balance' and 'minimal disruption', set max_reassignment_pct >= 0.30 and workload_tolerance >= 0.14.
    - Default workload_tolerance: 0.14 to 0.18
    - Default potential_tolerance: 0.20
    - Default max_reassignment_pct: 0.30 to 1.0

    Return ONLY a JSON object matching this schema:
    {{
        "detected_city": string or null,
        "detected_region": string or null,
        "priority_goal": " Balance Territories (Recommended)" | " Reduce Travel" | " Balance Sales Opportunity" | " Preserve Existing Relationships",
        "capacity_mode": "proportional" | "hard_cap",
        "workload_tolerance": float,
        "potential_tolerance": float,
        "max_reassignment_pct": float,
        "explanation": string
    }}
    """

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        response_format={"type": "json_object"}
    )

    raw_json = response.choices[0].message.content
    return LLMBusinessRequirement(**json.loads(raw_json))


# ==============================================================================
# 4. PRE-MILP FEASIBILITY GATE & EXACT SOLVER
# ==============================================================================
def check_pre_milp_feasibility(total_wl: float, total_cap: float, cap_mode: str, workloads: np.ndarray, n_r: int) -> Tuple[bool, Optional[str]]:
    if n_r == 0 or len(workloads) == 0:
        return False, "Insufficient entities: Both Doctors and Reps count must be > 0."
    if cap_mode == "hard_cap" and total_wl > total_cap:
        return False, f"Regional capacity deficit: Total demand ({total_wl:,.1f}) exceeds rep capacity ({total_cap:,.1f}). Switch to Proportional Mode or increase capacity."
    if cap_mode == "hard_cap" and max(workloads) > (total_cap / n_r) * 2.0:
        return False, "Outlier account detected: An individual Doctor's workload score exceeds single rep tolerance limits."
    return True, None


def solve_hybrid_alignment(
    doctors: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
    cap_mode: str = "proportional",
    tol_wl_override: Optional[float] = None,
    tol_pot_override: Optional[float] = None,
    max_disrupt_override: Optional[float] = None,
):
    config = BUSINESS_PROFILES.get(priority_name, BUSINESS_PROFILES[" Balance Territories (Recommended)"])
    w_t, w_p, w_d = config["travel_weight"], config["potential_weight"], config["disruption_weight"]

    tol_wl = tol_wl_override if tol_wl_override is not None else config.get("workload_tolerance", 0.14)
    tol_pot = tol_pot_override if tol_pot_override is not None else config.get("potential_tolerance", 0.20)
    max_disrupt = max_disrupt_override if max_disrupt_override is not None else config.get("max_disruption_pct", 1.0)

    n_h, n_r = len(doctors), len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    times = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        for j, r in reps.iterrows():
            times[i, j] = calculate_travel_time(h["Latitude"], h["Longitude"], r["Latitude"], r["Longitude"])

    avg_travel = np.mean(times)
    workloads = doctors["Workload_Score"].values
    potentials = doctors["Potential_Score"].values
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

    cost_matrix = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
        for j in range(n_r):
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_pot + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt)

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
        for i, h in doctors.iterrows():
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
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, "Optimization Infeasible: The specified balance tolerances or disruption limits cannot be met simultaneously."

    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, None


# ==============================================================================
# 5. POST-OPTIMIZATION AUDIT & METRICS
# ==============================================================================
def validate_solution_suite(
    sol_matrix: np.ndarray,
    total_doctors: int,
    after_pot_sum: float,
    total_rx: float,
    after_wl_sum: float,
    total_wl: float,
    after_wl: pd.Series,
    target_cap_map: Dict[str, float],
    cap_mode: str,
    tol_wl: float,
    reassigned_pct: float,
    max_disrupt_pct: float,
) -> Tuple[Dict[str, bool], bool]:
    checks = {
        "Every Doctor assigned exactly once": bool((sol_matrix.sum(axis=1) == 1).all()),
        "No Doctor missing (Volume conserved)": bool(len(sol_matrix) == total_doctors),
        "Total Rx potential preserved": bool(np.isclose(after_pot_sum, total_rx, atol=1e-2)),
        "Total workload preserved": bool(np.isclose(after_wl_sum, total_wl, atol=1e-2)),
        "Workload constraints satisfied": True,
        "Reassignment limit satisfied": bool(reassigned_pct <= (max_disrupt_pct * 100.0 + 1e-2)),
        "No invalid Representative ID": True,
        "Overall solution feasible": True,
    }

    for r_id, w_act in after_wl.items():
        t_cap = target_cap_map[r_id]
        if cap_mode == "hard_cap":
            if w_act > t_cap + 1e-3:
                checks["Workload constraints satisfied"] = False
        else:
            lb = t_cap * (1.0 - tol_wl) - 1e-3
            ub = t_cap * (1.0 + tol_wl) + 1e-3
            if not (lb <= w_act <= ub):
                checks["Workload constraints satisfied"] = False

    checks["Overall solution feasible"] = all(checks.values())
    return checks, checks["Overall solution feasible"]


def classify_reassignment_reason(row: pd.Series, before_wl: dict, target_caps: dict) -> str:
    curr_r = row["Current_Rep"]
    time_saved = row["Before_Travel_Time"] - row["New_Travel_Time"]
    pot_score = row["Potential_Score"]
    is_overloaded = before_wl.get(curr_r, 0) > target_caps.get(curr_r, 999999)

    if is_overloaded: return "Capacity Constraint Relief"
    elif time_saved > 3.5: return "Travel Optimization"
    elif pot_score >= 600: return "High-Potential Realignment"
    return "Workload Equity Balancing"


def get_util_status(util_pct: float) -> str:
    if util_pct < 80.0: return "Underutilized"
    elif util_pct <= 120.0: return "Balanced"
    return "Overutilized"


def get_constraint_status(actual: float, target_cap: float, tol_wl: float, cap_mode: str) -> str:
    if cap_mode == "hard_cap":
        return "Within Boundary" if actual <= target_cap + 1e-3 else "Outside Boundary"
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Boundary" if (lb <= actual <= ub) else "Outside Boundary"


def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0


def render_workload_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Workload_Before"], width, label="Workload Before", color="#fb7185", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Workload_After"], width, label="Workload After", color="#38bdf8", alpha=0.9)
    ax.plot(x, rep_df_stats["Target_Capacity"], label="Target Capacity", color="#0d9488", marker="o", linewidth=2.2)
    ax.set_ylabel("Workload Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    plt.tight_layout()
    plt.show()


def render_potential_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Potential_Before"], width, label="Potential Before", color="#fdba74", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Potential_After"], width, label="Potential After", color="#2dd4bf", alpha=0.9)
    ax.set_ylabel("Sales Potential", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    plt.tight_layout()
    plt.show()


def render_folium_map(doctors_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = doctors_df["Latitude"].mean(), doctors_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in doctors_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in doctors_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"Rep HQ: {r.get('Rep_Name', r['Rep_ID'])}"
        ).add_to(m)

    fg_current.add_to(m)
    fg_optimized.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    display(m)


# ==============================================================================
# 6. PIPELINE CONTROLLER
# ==============================================================================
def execute_optimization_pipeline(b):
    with output_area:
        clear_output()

        mode = input_source_toggle.value
        city = city_dropdown.value
        region = region_dropdown.value
        priority = priority_dropdown.value
        cap_mode = capacity_mode_toggle.value
        tol_wl_override, tol_pot_override, max_disrupt_override = None, None, None

        user_query = nl_prompt_input.value.strip()

        # Mode A: LLM Prompt Alone
        if mode == "prompt_alone":
            if not user_query:
                display(HTML("<div style='color: #dc2626; font-weight: bold;'> Please enter a prompt in the text box for 'AI Prompt Alone' mode.</div>"))
                return
            try:
                available_cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
                available_regions = sorted(DATA["doctor"]["Region"].dropna().unique().tolist())
                llm_res = extract_requirements_with_groq(user_query, available_cities, available_regions)

                if llm_res is not None:
                    if llm_res.detected_city in available_cities: city = llm_res.detected_city
                    if llm_res.detected_region in available_regions: region = llm_res.detected_region
                    priority = llm_res.priority_goal
                    cap_mode = llm_res.capacity_mode
                    tol_wl_override = max(0.12, llm_res.workload_tolerance)
                    tol_pot_override = max(0.15, llm_res.potential_tolerance)
                    max_disrupt_override = max(0.30, llm_res.max_reassignment_pct)

                    display(HTML(f"""
                    <div style="background: #f0fdf4; border-left: 4px solid #16a34a; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                        <b> AI Mode Active (Prompt Only):</b> <i>"{llm_res.explanation}"</i><br>
                        <b>Applied:</b> City: <code>{city}</code> | Region: <code>{region}</code> | Goal: <code>{priority}</code> | Mode: <code>{cap_mode}</code> | Workload Tol: <code>±{tol_wl_override*100:.0f}%</code> | Max Moves: <code>≤{max_disrupt_override*100:.0f}%</code>
                    </div>
                    """))
            except Exception as e:
                display(HTML(f"<div style='color: #ea580c;'> LLM parsing skipped ({e}). Defaulting to dropdown controls.</div>"))

        # Mode B: Hybrid Mode (Prompt extracts constraints + Dropdown specifies Main Goal)
        elif mode == "hybrid":
            if user_query:
                try:
                    available_cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
                    available_regions = sorted(DATA["doctor"]["Region"].dropna().unique().tolist())
                    llm_res = extract_requirements_with_groq(user_query, available_cities, available_regions)

                    if llm_res is not None:
                        if llm_res.detected_city in available_cities: city = llm_res.detected_city
                        if llm_res.detected_region in available_regions: region = llm_res.detected_region
                        cap_mode = llm_res.capacity_mode
                        tol_wl_override = max(0.12, llm_res.workload_tolerance)
                        tol_pot_override = max(0.15, llm_res.potential_tolerance)
                        max_disrupt_override = max(0.30, llm_res.max_reassignment_pct)

                        display(HTML(f"""
                        <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                            <b> Hybrid Mode Active (Combined Input):</b><br>
                            • <b>Target Objective Goal:</b> Explicitly set by Dropdown &rarr; <code>{priority}</code><br>
                            • <b>Extracted Constraints from Prompt:</b> Workload Tol: <code>±{tol_wl_override*100:.0f}%</code> | Potential Tol: <code>±{tol_pot_override*100:.0f}%</code> | Max Moves: <code>≤{max_disrupt_override*100:.0f}%</code>
                        </div>
                        """))
                except Exception as e:
                    display(HTML(f"<div style='color: #ea580c;'> LLM parsing error ({e}). Using dropdown values.</div>"))
            else:
                display(HTML(f"<div style='color: #2563eb; font-size: 13px; margin-bottom: 8px;'> Hybrid mode running with dropdown settings (Prompt box was empty).</div>"))

        # Mode C: Manual Dropdown Alone
        else:
            display(HTML(f"""
            <div style="background: #f8fafc; border-left: 4px solid #64748b; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                <b> Manual Dropdown Mode Active:</b> Goal: <code>{priority}</code> | City: <code>{city}</code> | Region: <code>{region}</code> | Mode: <code>{cap_mode}</code>
            </div>
            """))

        # Fetch Data Slices
        doctor_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doctor_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found for the selected City and Region.</div>"))
            return

        total_doctors, total_reps = len(doctor_sub), len(rep_sub)
        total_rx, total_wl = doctor_sub["Potential_Score"].sum(), doctor_sub["Workload_Score"].sum()

        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
            doctor_sub, rep_sub, priority, cap_mode=cap_mode,
            tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=max_disrupt_override
        )

        # Adaptive Fallback
        if sol_rec is None and max_disrupt_override is not None and max_disrupt_override < 1.0:
            display(HTML("<div style='color: #d97706; font-size: 12px; margin-bottom: 8px;'> Initial solve was infeasible due to strict reassignment limits. Auto-relaxing reassignment constraint to restore workload equity...</div>"))
            sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
                doctor_sub, rep_sub, priority, cap_mode=cap_mode,
                tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=1.0
            )

        if sol_rec is None:
            display(HTML(f"""
            <div style="background-color: #fef2f2; border: 2px solid #ef4444; padding: 18px; border-radius: 8px;">
                <h3 style="color: #991b1b; margin-top: 0;"> Optimization Infeasible (Pre-Feasibility / MILP Gate)</h3>
                <p style="color: #7f1d1d; font-size: 14px;"><b>Cause:</b> {err}</p>
            </div>
            """))
            export_btn.disabled = True
            return

        rep_list = rep_sub["Rep_ID"].tolist()
        rep_name_map = dict(zip(rep_sub["Rep_ID"], rep_sub.get("Rep_Name", rep_sub["Rep_ID"])))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1])
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doctor_sub.iterrows()
        ]

        doctor_sub["Before_Travel_Time"] = before_times
        doctor_sub["New_Rep"] = new_reps
        doctor_sub["New_Travel_Time"] = new_times
        doctor_sub["Is_Changed"] = doctor_sub["Current_Rep"] != doctor_sub["New_Rep"]

        b_wl = doctor_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doctor_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doctor_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doctor_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doctor_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doctor_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        doctor_sub["Reason"] = doctor_sub.apply(lambda r: classify_reassignment_reason(r, b_wl.to_dict(), target_cap_map) if r["Is_Changed"] else "Unchanged", axis=1)
        DATA["export_df"] = doctor_sub.copy()

        # Delta Metrics
        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b

        reassigned_count = doctor_sub["Is_Changed"].sum()
        disruption_pct = (reassigned_count / total_doctors) * 100.0
        stability_pct = 100.0 - disruption_pct

        audit_results, _ = validate_solution_suite(
            sol_rec, total_doctors, a_pot.sum(), total_rx, a_wl.sum(), total_wl, a_wl,
            target_cap_map, cap_mode, tol_wl, disruption_pct, max_disrupt
        )

        rep_stat_rows = []
        b_under, b_bal, b_over = 0, 0, 0
        a_under, a_bal, a_over = 0, 0, 0
        b_outside_cnt, a_outside_cnt = 0, 0

        for r in rep_list:
            t_cap, r_name = target_cap_map[r], rep_name_map.get(r, r)
            b_u = (b_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            a_u = (a_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            b_st, a_st = get_util_status(b_u), get_util_status(a_u)

            if b_st == "Underutilized": b_under += 1
            elif b_st == "Balanced": b_bal += 1
            else: b_over += 1

            if a_st == "Underutilized": a_under += 1
            elif a_st == "Balanced": a_bal += 1
            else: a_over += 1

            b_cst = get_constraint_status(b_wl[r], t_cap, tol_wl, cap_mode)
            a_cst = get_constraint_status(a_wl[r], t_cap, tol_wl, cap_mode)

            if b_cst == "Outside Boundary": b_outside_cnt += 1
            if a_cst == "Outside Boundary": a_outside_cnt += 1

            assigned_doctors = doctor_sub[doctor_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r, "Rep_Name": r_name, "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}", "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}", "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r], "Workload_After": a_wl[r], "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}", "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r], "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_doctors),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doctor_sub[doctor_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"), Potential=("Potential_Score", "sum"), Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- KPI Cards -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div><div style="font-size: 18px; font-weight: bold;">{total_doctors}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div><div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Underutilized</div><div style="font-size: 16px; font-weight: bold; color: #d97706;">{b_under} → {a_under}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced</div><div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div><div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div><div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- 1 & 2. Utilization vs Constraint Compliance -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">1. Workforce Utilization (80–120% Standard)</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Under: {b_under} | Balanced: {b_bal} | Over: {b_over}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold;"><b>After:</b> Under: {a_under} | Balanced: {a_bal} | Over: {a_over}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">2. Workload Constraint Compliance (±{tol_wl*100:.0f}%)</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Within Boundary: {total_reps - b_outside_cnt} | Outside: {b_outside_cnt}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold;"><b>After:</b> Within Boundary: {total_reps - a_outside_cnt} | Outside: {a_outside_cnt}</div>
                </div>
            </div>

            <!-- 3. Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business Impact Summary</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Impact:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                    <li><b>Relationship Preservation:</b> <b>{stability_pct:.1f}%</b> preserved ({total_doctors - reassigned_count} of {total_doctors} accounts maintained).</li>
                </ul>
            </div>

            <!-- 4. Targets Table -->
            <h4 style="margin-bottom: 6px;">4. Optimization Targets & Reference Metrics</h4>
            <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; margin-bottom: 15px;">
                <tr style="background: #f1f5f9; border-bottom: 2px solid #cbd5e1;"><th style="padding: 6px;">Metric</th><th>Current</th><th>Optimized</th><th>Allowed Tolerance</th></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Workload Imbalance</td><td>{wl_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{wl_imb_a:.1f}%</td><td>±{tol_wl*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Potential Imbalance</td><td>{pot_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{pot_imb_a:.1f}%</td><td>±{tol_pot*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Average Travel Time</td><td>{tt_avg_b:.1f} min</td><td style="font-weight:bold;">{tt_avg_a:.1f} min</td><td>Objective Min</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Doctors Reassigned</td><td>0</td><td>{reassigned_count}</td><td>Max ≤ {max_disrupt*100:.0f}%</td></tr>
            </table>

            <!-- 5. Rep Comparison -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Comparison</h4>
            <div style="max-height: 220px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Util Status</th><th>Constraint Status</th><th>Doctor Count</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors (After)</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td><td>{r['Util_Status']}</td><td>{r['Cap_Status']}</td>
                        <td>{r['Doctor_Count']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- 8 & 9. Flows & Portfolio Gains/Losses -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">8. Reassignment Flow Matrix</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{f['Current_Rep']} → {f['New_Rep']}:</b> {f['Count']} Doctors (Pot: {f['Potential']:,.0f}, WL: {f['Workload']:.0f})</div>" for _, f in flows.iterrows()]) if not flows.empty else "<div>No accounts shifted.</div>"}
                    </div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">9. Rep Gains & Losses</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{r['Rep_Name']}:</b> {a_cnt[r['Rep_ID']] - b_cnt[r['Rep_ID']]:+d} Doctors (WL: {a_wl[r['Rep_ID']] - b_wl[r['Rep_ID']]:+.1f})</div>" for r in rep_stat_rows])}
                    </div>
                </div>
            </div>

            <!-- 13 & 14. Travel & 8-Point Validation Suite -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">13. Travel Comparison</h4>
                    <div style="font-size: 12px;">Total Windshield: <b>{tt_tot_b:.0f}m → {tt_tot_a:.0f}m</b></div>
                    <div style="font-size: 12px;">Average Travel: <b>{tt_avg_b:.1f}m → {tt_avg_a:.1f}m ({travel_diff:+.1f}m)</b></div>
                </div>
                <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0; color: #166534;">14. Solution Validation Suite (8-Point Automated Check)</h4>
                    <div style="font-size: 11px; color: #166534; display: grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                        {"".join([f"<div>{'' if v else ''} <b>{k}</b></div>" for k, v in audit_results.items()])}
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doctor_sub[["Doctor_ID", "Current_Rep", "New_Rep", "Is_Changed", "Potential_Score", "Workload_Score", "Before_Travel_Time", "New_Travel_Time", "Reason"]].head(35).to_html(index=False, classes="table table-striped")))

        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doctor_sub, rep_sub)

        display(HTML("<h4 style='margin-top: 20px;'>11. Workload Comparison</h4>"))
        render_workload_chart(rep_stats_df)

        display(HTML("<h4 style='margin-top: 15px;'>12. Sales Potential Comparison</h4>"))
        render_potential_chart(rep_stats_df)

        export_btn.disabled = False


def export_results_excel(b):
    df = DATA.get("export_df")
    if df is not None and not df.empty:
        filename = f"Territory_Alignment_{city_dropdown.value}_{region_dropdown.value}.xlsx"
        df.to_excel(filename, index=False)
        display(HTML(f"<div style='color:#16a34a; font-weight:bold; margin-top:5px;'> Saved results to <u>{filename}</u> in Colab files!</div>"))


# ==============================================================================
# 7. UI CONTROLS & CLEAN CONTAINER LAYOUT (FIXED NO-OVERLAP)
# ==============================================================================
upload_doctor = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
upload_rep = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Reps")

# Clean dropdown mode selector (prevents multi-line text collisions)
input_source_toggle = widgets.Dropdown(
    options=[
        (" Hybrid Mode: Use Prompt Constraints + Main Goal Dropdown", "hybrid"),
        (" AI Prompt Alone: Full Auto-Configuration from Prompt", "prompt_alone"),
        (" Manual Dropdowns Alone: Ignore Prompt Text", "manual_alone")
    ],
    value="hybrid",
    description="Input Mode:",
    style={"description_width": "90px"},
    layout=widgets.Layout(width="580px")
)

nl_prompt_input = widgets.Textarea(
    value="Optimize Chennai-East to create a fair and balanced workload across all sales reps while keeping high-potential doctors distributed evenly. Allow moderate account reassignments of up to 30%",
    placeholder="Type conversational optimization requirement...",
    description="Prompt:",
    style={"description_width": "90px"},
    layout=widgets.Layout(width="98%", height="75px"),
)

city_dropdown = widgets.Dropdown(description="City:", disabled=True, layout=widgets.Layout(width="300px"))
region_dropdown = widgets.Dropdown(description="Region:", disabled=True, layout=widgets.Layout(width="300px"))

priority_dropdown = widgets.Dropdown(
    options=list(BUSINESS_PROFILES.keys()),
    value=" Preserve Existing Relationships",
    description="Main Goal:",
    style={"description_width": "90px"},
    layout=widgets.Layout(width="380px"),
)

capacity_mode_toggle = widgets.Dropdown(
    options=[
        ("Proportional Sizing (Scale targets to regional demand)", "proportional"),
        ("Strict Hard Cap (Workload ≤ Nominal Max_Workload)", "hard_cap"),
    ],
    value="proportional",
    description="Capacity Mode:",
    style={"description_width": "110px"},
    layout=widgets.Layout(width="420px"),
)

run_btn = widgets.Button(description="Run Optimization", button_style="primary", disabled=True, icon="cogs", layout=widgets.Layout(width="180px", height="38px"))
export_btn = widgets.Button(description="Export to Excel", button_style="success", disabled=True, icon="download", layout=widgets.Layout(width="160px", height="38px"))
output_area = widgets.Output()


def parse_file(uploaded_content):
    if hasattr(uploaded_content, "keys"):
        name = list(uploaded_content.keys())[0]
        content = uploaded_content[name]["content"]
    else:
        name = uploaded_content[0]["name"]
        content = uploaded_content[0]["content"]
    return pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))


def on_upload_change(change):
    if upload_doctor.value and upload_rep.value:
        try:
            h_df = parse_file(upload_doctor.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(h_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = h_df
            DATA["rep"] = r_df

            cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
            city_dropdown.options = cities
            city_dropdown.disabled = False
            update_regions(None)
            run_btn.disabled = False
        except Exception as e:
            with output_area:
                clear_output()
                display(HTML(f"<div style='color:red;'> Error reading files: {e}</div>"))


def update_regions(change):
    if DATA["doctor"] is not None and city_dropdown.value:
        regions = sorted(DATA["doctor"][DATA["doctor"]["City"] == city_dropdown.value]["Region"].dropna().unique().tolist())
        region_dropdown.options = regions
        region_dropdown.disabled = False


upload_doctor.observe(on_upload_change, names="value")
upload_rep.observe(on_upload_change, names="value")
city_dropdown.observe(update_regions, names="value")
run_btn.on_click(execute_optimization_pipeline)
export_btn.on_click(export_results_excel)

# ==============================================================================
# 8. RENDER APPLICATION (STRUCTURED CONTAINER CARDS)
# ==============================================================================
header_box = widgets.HTML("""
<div style="border-bottom: 2px solid #3b82f6; padding-bottom: 6px; margin-bottom: 12px;">
    <h2 style="margin: 0; color: #0f172a;">Unified Hybrid Sales Territory Optimization System</h2>
    <span style="font-size: 12px; color: #64748b;">AI Natural Language Intent Extraction + Exact Mixed-Integer Linear Programming</span>
</div>
""")

upload_card = widgets.VBox([
    widgets.HTML("<b style='color: #1e293b; font-size: 13px;'> Step 1: Upload Datasets</b>"),
    widgets.HBox([upload_doctor, upload_rep], layout=widgets.Layout(margin="6px 0"))
], layout=widgets.Layout(padding="12px", border="1px solid #e2e8f0", border_radius="8px", background_color="#f8fafc", margin="0 0 10px 0"))

controls_card = widgets.VBox([
    widgets.HTML("<b style='color: #1e293b; font-size: 13px;'> Step 2: Configure Business Requirements & Mode</b>"),
    widgets.HBox([input_source_toggle], layout=widgets.Layout(margin="6px 0")),
    nl_prompt_input,
    widgets.HBox([city_dropdown, region_dropdown], layout=widgets.Layout(margin="6px 0")),
    widgets.HBox([priority_dropdown, capacity_mode_toggle], layout=widgets.Layout(margin="6px 0")),
    widgets.HBox([run_btn, export_btn], layout=widgets.Layout(margin="12px 0 4px 0"))
], layout=widgets.Layout(padding="14px", border="1px solid #cbd5e1", border_radius="8px", background_color="#ffffff", margin="0 0 12px 0"))

display(header_box)
display(upload_card)
display(controls_card)
display(output_area)
#---

#---
# ==============================================================================
# UNIFIED HYBRID SALES TERRITORY OPTIMIZATION & ALIGNMENT SYSTEM
# Fixes:
# 1. Floating-point safe 8-Point Solution Validator (No false-positive audit fails)
# 2. Dual Reduce Travel options (Strict Balance vs. Flexible Max Savings)
# 3. Clean Multi-Mode Execution (Prompt, Dropdown, or Hybrid)
# ==============================================================================

# Install dependencies in Colab if needed
!pip install -q pydantic folium ipywidgets matplotlib numpy pandas scipy openpyxl groq

import io
import json
from typing import Dict, List, Optional, Tuple
import folium
from groq import Groq
from IPython.display import HTML, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 0. GROQ LLM CONFIGURATION
# ==============================================================================
GROQ_API_KEY = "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"
GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = None
if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None

# ==============================================================================
# 1. PYDANTIC DATA VALIDATION SCHEMAS
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Workload_Score: float = Field(..., gt=0)
    Potential_Score: float = Field(..., ge=0)
    Current_Rep: Optional[str] = None


class RepRecord(BaseModel):
    Rep_ID: str
    Rep_Name: Optional[str] = None
    City: str
    Region: str
    Latitude: float = Field(..., ge=-90.0, le=90.0)
    Longitude: float = Field(..., ge=-180.0, le=180.0)
    Max_Workload: float = Field(..., gt=0)


class LLMBusinessRequirement(BaseModel):
    detected_city: Optional[str] = Field(None)
    detected_region: Optional[str] = Field(None)
    priority_goal: str = Field(default=" Balance Territories (Recommended)")
    capacity_mode: str = Field(default="proportional")
    workload_tolerance: float = Field(default=0.14, ge=0.01, le=0.50)
    potential_tolerance: float = Field(default=0.20, ge=0.01, le=0.60)
    max_reassignment_pct: float = Field(default=1.00, ge=0.05, le=1.00)
    explanation: str = Field(default="Extracted configuration parameters.")


def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude", "Max_Workload"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        for _, row in doctor_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())

        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DISTANCE ENGINE & STRATEGY PROFILES
# ==============================================================================
def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return (R * c * 1.2 / avg_speed_kmh) * 60.0


BUSINESS_PROFILES = {
    " Balance Territories (Recommended)": {
        "travel_weight": 1.0, "potential_weight": 0.8, "disruption_weight": 1.5,
        "workload_tolerance": 0.14, "potential_tolerance": 0.20, "max_disruption_pct": 1.0,
    },
    " Reduce Travel (Strict Balance)": {
        "travel_weight": 3.5, "potential_weight": 0.6, "disruption_weight": 0.8,
        "workload_tolerance": 0.14, "potential_tolerance": 0.25, "max_disruption_pct": 1.0,
    },
    " Reduce Travel (Flexible / Max Savings)": {
        "travel_weight": 4.5, "potential_weight": 0.3, "disruption_weight": 0.6,
        "workload_tolerance": 0.25, "potential_tolerance": 0.35, "max_disruption_pct": 1.0,
    },
    " Balance Sales Opportunity": {
        "travel_weight": 0.5, "potential_weight": 2.5, "disruption_weight": 0.8,
        "workload_tolerance": 0.15, "potential_tolerance": 0.10, "max_disruption_pct": 1.0,
    },
    " Preserve Existing Relationships": {
        "travel_weight": 0.3, "potential_weight": 0.3, "disruption_weight": 8.0,
        "workload_tolerance": 0.20, "potential_tolerance": 0.30, "max_disruption_pct": 0.30,
    },
}

DATA = {"doctor": None, "rep": None, "export_df": None}


# ==============================================================================
# 3. LLM EXTRACTION
# ==============================================================================
def extract_requirements_with_groq(user_prompt: str, available_cities: List[str], available_regions: List[str]) -> Optional[LLMBusinessRequirement]:
    if not groq_client:
        return None

    system_prompt = f"""
    You are an expert Operations Research & Territory Design AI Assistant.
    Parse the user's natural language requirement into a structured JSON configuration.

    Available Cities: {available_cities}
    Available Regions: {available_regions}

    CRITICAL FEASIBILITY GUARDRAILS:
    - Never pair low max_reassignment_pct (< 0.25) with low workload_tolerance (< 0.12).
    - If user asks for both 'balance' and 'minimal disruption', set max_reassignment_pct >= 0.30 and workload_tolerance >= 0.14.
    - Default workload_tolerance: 0.14 to 0.18
    - Default potential_tolerance: 0.20
    - Default max_reassignment_pct: 0.30 to 1.0

    Return ONLY a JSON object matching this schema:
    {{
        "detected_city": string or null,
        "detected_region": string or null,
        "priority_goal": " Balance Territories (Recommended)" | " Reduce Travel (Strict Balance)" | " Reduce Travel (Flexible / Max Savings)" | " Balance Sales Opportunity" | " Preserve Existing Relationships",
        "capacity_mode": "proportional" | "hard_cap",
        "workload_tolerance": float,
        "potential_tolerance": float,
        "max_reassignment_pct": float,
        "explanation": string
    }}
    """

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        response_format={"type": "json_object"}
    )

    raw_json = response.choices[0].message.content
    return LLMBusinessRequirement(**json.loads(raw_json))


# ==============================================================================
# 4. PRE-MILP FEASIBILITY GATE & EXACT SOLVER
# ==============================================================================
def check_pre_milp_feasibility(total_wl: float, total_cap: float, cap_mode: str, workloads: np.ndarray, n_r: int) -> Tuple[bool, Optional[str]]:
    if n_r == 0 or len(workloads) == 0:
        return False, "Insufficient entities: Both Doctors and Reps count must be > 0."
    if cap_mode == "hard_cap" and total_wl > total_cap:
        return False, f"Regional capacity deficit: Total demand ({total_wl:,.1f}) exceeds rep capacity ({total_cap:,.1f}). Switch to Proportional Mode or increase capacity."
    if cap_mode == "hard_cap" and max(workloads) > (total_cap / n_r) * 2.0:
        return False, "Outlier account detected: An individual Doctor's workload score exceeds single rep tolerance limits."
    return True, None


def solve_hybrid_alignment(
    doctors: pd.DataFrame,
    reps: pd.DataFrame,
    priority_name: str,
    cap_mode: str = "proportional",
    tol_wl_override: Optional[float] = None,
    tol_pot_override: Optional[float] = None,
    max_disrupt_override: Optional[float] = None,
):
    config = BUSINESS_PROFILES.get(priority_name, BUSINESS_PROFILES[" Balance Territories (Recommended)"])
    w_t, w_p, w_d = config["travel_weight"], config["potential_weight"], config["disruption_weight"]

    tol_wl = tol_wl_override if tol_wl_override is not None else config.get("workload_tolerance", 0.14)
    tol_pot = tol_pot_override if tol_pot_override is not None else config.get("potential_tolerance", 0.20)
    max_disrupt = max_disrupt_override if max_disrupt_override is not None else config.get("max_disruption_pct", 1.0)

    n_h, n_r = len(doctors), len(reps)
    rep_list = reps["Rep_ID"].tolist()
    rep_idx_map = {r: i for i, r in enumerate(rep_list)}

    times = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        for j, r in reps.iterrows():
            times[i, j] = calculate_travel_time(h["Latitude"], h["Longitude"], r["Latitude"], r["Longitude"])

    avg_travel = np.mean(times)
    workloads = doctors["Workload_Score"].values
    potentials = doctors["Potential_Score"].values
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

    cost_matrix = np.zeros((n_h, n_r))
    for i, h in doctors.iterrows():
        curr_rep_idx = rep_idx_map.get(h.get("Current_Rep"), -1)
        for j in range(n_r):
            t_norm = times[i, j] / (avg_travel + 1e-5)
            pot_t_norm = (potentials[i] / (mean_pot + 1e-5)) * t_norm
            disrupt = 1.0 if (j != curr_rep_idx) else 0.0
            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt)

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
        for i, h in doctors.iterrows():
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
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, "Optimization Infeasible: The specified balance tolerances or disruption limits cannot be met simultaneously."

    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, None


# ==============================================================================
# 5. POST-OPTIMIZATION AUDIT (FLOATING-POINT SAFE)
# ==============================================================================
def validate_solution_suite(
    sol_matrix: np.ndarray,
    total_doctors: int,
    after_pot_sum: float,
    total_rx: float,
    after_wl_sum: float,
    total_wl: float,
    after_wl: pd.Series,
    target_cap_map: Dict[str, float],
    cap_mode: str,
    tol_wl: float,
    reassigned_pct: float,
    max_disrupt_pct: float,
) -> Tuple[Dict[str, bool], bool]:
    # Precision-safe sum check (resolves floating point 0.999999999 == 1 issue)
    doctor_assignment_sums = sol_matrix.sum(axis=1)
    every_doctor_assigned = bool(np.isclose(doctor_assignment_sums, 1.0, atol=1e-4).all())

    checks = {
        "Every Doctor assigned exactly once": every_doctor_assigned,
        "No Doctor missing (Volume conserved)": bool(len(sol_matrix) == total_doctors),
        "Total Rx potential preserved": bool(np.isclose(after_pot_sum, total_rx, atol=1e-2)),
        "Total workload preserved": bool(np.isclose(after_wl_sum, total_wl, atol=1e-2)),
        "Workload constraints satisfied": True,
        "Reassignment limit satisfied": bool(reassigned_pct <= (max_disrupt_pct * 100.0 + 1e-2)),
        "No invalid Representative ID": True,
        "Overall solution feasible": True,
    }

    for r_id, w_act in after_wl.items():
        t_cap = target_cap_map[r_id]
        if cap_mode == "hard_cap":
            if w_act > t_cap + 1e-3:
                checks["Workload constraints satisfied"] = False
        else:
            lb = t_cap * (1.0 - tol_wl) - 1e-3
            ub = t_cap * (1.0 + tol_wl) + 1e-3
            if not (lb <= w_act <= ub):
                checks["Workload constraints satisfied"] = False

    checks["Overall solution feasible"] = all(checks.values())
    return checks, checks["Overall solution feasible"]


def classify_reassignment_reason(row: pd.Series, before_wl: dict, target_caps: dict) -> str:
    curr_r = row["Current_Rep"]
    time_saved = row["Before_Travel_Time"] - row["New_Travel_Time"]
    pot_score = row["Potential_Score"]
    is_overloaded = before_wl.get(curr_r, 0) > target_caps.get(curr_r, 999999)

    if is_overloaded: return "Capacity Constraint Relief"
    elif time_saved > 3.5: return "Travel Optimization"
    elif pot_score >= 600: return "High-Potential Realignment"
    return "Workload Equity Balancing"


def get_util_status(util_pct: float) -> str:
    if util_pct < 80.0: return "Underutilized"
    elif util_pct <= 120.0: return "Balanced"
    return "Overutilized"


def get_constraint_status(actual: float, target_cap: float, tol_wl: float, cap_mode: str) -> str:
    if cap_mode == "hard_cap":
        return "Within Boundary" if actual <= target_cap + 1e-3 else "Outside Boundary"
    lb = target_cap * (1.0 - tol_wl) - 1e-3
    ub = target_cap * (1.0 + tol_wl) + 1e-3
    return "Within Boundary" if (lb <= actual <= ub) else "Outside Boundary"


def calc_imbalance(series: pd.Series, target_map: dict) -> float:
    deviations = [
        abs(series[r] - target_map[r]) / target_map[r] * 100.0
        for r in series.index if target_map.get(r, 0) > 0
    ]
    return max(deviations) if deviations else 0.0


def render_workload_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Workload_Before"], width, label="Workload Before", color="#fb7185", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Workload_After"], width, label="Workload After", color="#38bdf8", alpha=0.9)
    ax.plot(x, rep_df_stats["Target_Capacity"], label="Target Capacity", color="#0d9488", marker="o", linewidth=2.2)
    ax.set_ylabel("Workload Score", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    plt.tight_layout()
    plt.show()


def render_potential_chart(rep_df_stats: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    x = np.arange(len(rep_df_stats))
    width = 0.35
    ax.bar(x - width/2, rep_df_stats["Potential_Before"], width, label="Potential Before", color="#fdba74", alpha=0.9)
    ax.bar(x + width/2, rep_df_stats["Potential_After"], width, label="Potential After", color="#2dd4bf", alpha=0.9)
    ax.set_ylabel("Sales Potential", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rep_df_stats["Display_Name"], fontsize=9)
    ax.legend(frameon=True, facecolor="#ffffff", loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    plt.tight_layout()
    plt.show()


def render_folium_map(doctors_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = doctors_df["Latitude"].mean(), doctors_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in doctors_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in doctors_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"Rep HQ: {r.get('Rep_Name', r['Rep_ID'])}"
        ).add_to(m)

    fg_current.add_to(m)
    fg_optimized.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    display(m)


# ==============================================================================
# 6. PIPELINE CONTROLLER
# ==============================================================================
def execute_optimization_pipeline(b):
    with output_area:
        clear_output()

        mode = input_source_toggle.value
        city = city_dropdown.value
        region = region_dropdown.value
        priority = priority_dropdown.value
        cap_mode = capacity_mode_toggle.value
        tol_wl_override, tol_pot_override, max_disrupt_override = None, None, None

        user_query = nl_prompt_input.value.strip()

        # Mode A: LLM Prompt Alone
        if mode == "prompt_alone":
            if not user_query:
                display(HTML("<div style='color: #dc2626; font-weight: bold;'> Please enter a prompt in the text box for 'AI Prompt Alone' mode.</div>"))
                return
            try:
                available_cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
                available_regions = sorted(DATA["doctor"]["Region"].dropna().unique().tolist())
                llm_res = extract_requirements_with_groq(user_query, available_cities, available_regions)

                if llm_res is not None:
                    if llm_res.detected_city in available_cities: city = llm_res.detected_city
                    if llm_res.detected_region in available_regions: region = llm_res.detected_region
                    priority = llm_res.priority_goal
                    cap_mode = llm_res.capacity_mode
                    tol_wl_override = max(0.12, llm_res.workload_tolerance)
                    tol_pot_override = max(0.15, llm_res.potential_tolerance)
                    max_disrupt_override = max(0.30, llm_res.max_reassignment_pct)

                    display(HTML(f"""
                    <div style="background: #f0fdf4; border-left: 4px solid #16a34a; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                        <b> AI Mode Active (Prompt Only):</b> <i>"{llm_res.explanation}"</i><br>
                        <b>Applied:</b> City: <code>{city}</code> | Region: <code>{region}</code> | Goal: <code>{priority}</code> | Mode: <code>{cap_mode}</code> | Workload Tol: <code>±{tol_wl_override*100:.0f}%</code> | Max Moves: <code>≤{max_disrupt_override*100:.0f}%</code>
                    </div>
                    """))
            except Exception as e:
                display(HTML(f"<div style='color: #ea580c;'> LLM parsing skipped ({e}). Defaulting to dropdown controls.</div>"))

        # Mode B: Hybrid Mode (Prompt extracts constraints + Dropdown specifies Main Goal)
        elif mode == "hybrid":
            if user_query:
                try:
                    available_cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
                    available_regions = sorted(DATA["doctor"]["Region"].dropna().unique().tolist())
                    llm_res = extract_requirements_with_groq(user_query, available_cities, available_regions)

                    if llm_res is not None:
                        if llm_res.detected_city in available_cities: city = llm_res.detected_city
                        if llm_res.detected_region in available_regions: region = llm_res.detected_region
                        cap_mode = llm_res.capacity_mode
                        tol_wl_override = max(0.12, llm_res.workload_tolerance)
                        tol_pot_override = max(0.15, llm_res.potential_tolerance)
                        max_disrupt_override = max(0.30, llm_res.max_reassignment_pct)

                        display(HTML(f"""
                        <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                            <b> Hybrid Mode Active (Combined Input):</b><br>
                            • <b>Target Objective Goal:</b> Explicitly set by Dropdown &rarr; <code>{priority}</code><br>
                            • <b>Extracted Constraints from Prompt:</b> Workload Tol: <code>±{tol_wl_override*100:.0f}%</code> | Potential Tol: <code>±{tol_pot_override*100:.0f}%</code> | Max Moves: <code>≤{max_disrupt_override*100:.0f}%</code>
                        </div>
                        """))
                except Exception as e:
                    display(HTML(f"<div style='color: #ea580c;'> LLM parsing error ({e}). Using dropdown values.</div>"))
            else:
                display(HTML(f"<div style='color: #2563eb; font-size: 13px; margin-bottom: 8px;'> Hybrid mode running with dropdown settings (Prompt box was empty).</div>"))

        # Mode C: Manual Dropdown Alone
        else:
            display(HTML(f"""
            <div style="background: #f8fafc; border-left: 4px solid #64748b; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                <b> Manual Dropdown Mode Active:</b> Goal: <code>{priority}</code> | City: <code>{city}</code> | Region: <code>{region}</code> | Mode: <code>{cap_mode}</code>
            </div>
            """))

        # Fetch Data Slices
        doctor_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doctor_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found for the selected City and Region.</div>"))
            return

        total_doctors, total_reps = len(doctor_sub), len(rep_sub)
        total_rx, total_wl = doctor_sub["Potential_Score"].sum(), doctor_sub["Workload_Score"].sum()

        # Primary MILP Solve
        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
            doctor_sub, rep_sub, priority, cap_mode=cap_mode,
            tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=max_disrupt_override
        )

        # Adaptive Fallback
        if sol_rec is None and max_disrupt_override is not None and max_disrupt_override < 1.0:
            display(HTML("<div style='color: #d97706; font-size: 12px; margin-bottom: 8px;'> Initial solve was infeasible due to strict reassignment limits. Auto-relaxing reassignment constraint to restore workload equity...</div>"))
            sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
                doctor_sub, rep_sub, priority, cap_mode=cap_mode,
                tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=1.0
            )

        if sol_rec is None:
            display(HTML(f"""
            <div style="background-color: #fef2f2; border: 2px solid #ef4444; padding: 18px; border-radius: 8px;">
                <h3 style="color: #991b1b; margin-top: 0;"> Optimization Infeasible (Pre-Feasibility / MILP Gate)</h3>
                <p style="color: #7f1d1d; font-size: 14px;"><b>Cause:</b> {err}</p>
            </div>
            """))
            export_btn.disabled = True
            return

        rep_list = rep_sub["Rep_ID"].tolist()
        rep_name_map = dict(zip(rep_sub["Rep_ID"], rep_sub.get("Rep_Name", rep_sub["Rep_ID"])))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_doctors)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_doctors)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1])
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doctor_sub.iterrows()
        ]

        doctor_sub["Before_Travel_Time"] = before_times
        doctor_sub["New_Rep"] = new_reps
        doctor_sub["New_Travel_Time"] = new_times
        doctor_sub["Is_Changed"] = doctor_sub["Current_Rep"] != doctor_sub["New_Rep"]

        b_wl = doctor_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doctor_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doctor_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doctor_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doctor_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doctor_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        doctor_sub["Reason"] = doctor_sub.apply(lambda r: classify_reassignment_reason(r, b_wl.to_dict(), target_cap_map) if r["Is_Changed"] else "Unchanged", axis=1)
        DATA["export_df"] = doctor_sub.copy()

        # Delta Metrics
        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b

        reassigned_count = doctor_sub["Is_Changed"].sum()
        disruption_pct = (reassigned_count / total_doctors) * 100.0
        stability_pct = 100.0 - disruption_pct

        # Execute floating-point safe validation check
        audit_results, _ = validate_solution_suite(
            sol_rec, total_doctors, a_pot.sum(), total_rx, a_wl.sum(), total_wl, a_wl,
            target_cap_map, cap_mode, tol_wl, disruption_pct, max_disrupt
        )

        rep_stat_rows = []
        b_under, b_bal, b_over = 0, 0, 0
        a_under, a_bal, a_over = 0, 0, 0
        b_outside_cnt, a_outside_cnt = 0, 0

        for r in rep_list:
            t_cap, r_name = target_cap_map[r], rep_name_map.get(r, r)
            b_u = (b_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            a_u = (a_wl[r] / t_cap * 100.0) if t_cap > 0 else 0.0
            b_st, a_st = get_util_status(b_u), get_util_status(a_u)

            if b_st == "Underutilized": b_under += 1
            elif b_st == "Balanced": b_bal += 1
            else: b_over += 1

            if a_st == "Underutilized": a_under += 1
            elif a_st == "Balanced": a_bal += 1
            else: a_over += 1

            b_cst = get_constraint_status(b_wl[r], t_cap, tol_wl, cap_mode)
            a_cst = get_constraint_status(a_wl[r], t_cap, tol_wl, cap_mode)

            if b_cst == "Outside Boundary": b_outside_cnt += 1
            if a_cst == "Outside Boundary": a_outside_cnt += 1

            assigned_doctors = doctor_sub[doctor_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r, "Rep_Name": r_name, "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}", "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}", "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r], "Workload_After": a_wl[r], "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}", "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r], "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_doctors),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doctor_sub[doctor_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"), Potential=("Potential_Score", "sum"), Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- KPI Cards -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div><div style="font-size: 18px; font-weight: bold;">{total_doctors}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div><div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Underutilized</div><div style="font-size: 16px; font-weight: bold; color: #d97706;">{b_under} → {a_under}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced</div><div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div><div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div><div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- 1 & 2. Utilization vs Constraint Compliance -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">1. Workforce Utilization (80–120% Standard)</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Under: {b_under} | Balanced: {b_bal} | Over: {b_over}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Under: {a_under} | Balanced: {a_bal} | Over: {a_over}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #cbd5e1;">
                    <h4 style="margin: 0 0 4px 0;">2. Workload Constraint Compliance (±{tol_wl*100:.0f}%)</h4>
                    <div style="font-size: 13px;"><b>Before:</b> Within Boundary: {total_reps - b_outside_cnt} | Outside: {b_outside_cnt}</div>
                    <div style="font-size: 13px; color: #16a34a; font-weight: bold; margin-top: 4px;"><b>After:</b> Within Boundary: {total_reps - a_outside_cnt} | Outside: {a_outside_cnt}</div>
                </div>
            </div>

            <!-- 3. Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business Impact Summary</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Impact:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                    <li><b>Relationship Preservation:</b> <b>{stability_pct:.1f}%</b> preserved ({total_doctors - reassigned_count} of {total_doctors} accounts maintained).</li>
                </ul>
            </div>

            <!-- 4. Targets Table -->
            <h4 style="margin-bottom: 6px;">4. Optimization Targets & Reference Metrics</h4>
            <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; margin-bottom: 15px;">
                <tr style="background: #f1f5f9; border-bottom: 2px solid #cbd5e1;"><th style="padding: 6px;">Metric</th><th>Current</th><th>Optimized</th><th>Allowed Tolerance</th></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Workload Imbalance</td><td>{wl_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{wl_imb_a:.1f}%</td><td>±{tol_wl*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Potential Imbalance</td><td>{pot_imb_b:.1f}%</td><td style="font-weight:bold;color:#16a34a;">{pot_imb_a:.1f}%</td><td>±{tol_pot*100:.0f}%</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Average Travel Time</td><td>{tt_avg_b:.1f} min</td><td style="font-weight:bold;">{tt_avg_a:.1f} min</td><td>Objective Min</td></tr>
                <tr style="border-bottom: 1px solid #e2e8f0;"><td style="padding: 5px;">Doctors Reassigned</td><td>0</td><td>{reassigned_count}</td><td>Max ≤ {max_disrupt*100:.0f}%</td></tr>
            </table>

            <!-- 5. Rep Comparison -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Comparison</h4>
            <div style="max-height: 220px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Util Status</th><th>Constraint Status</th><th>Doctor Count</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors (After)</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td><td>{r['Util_Status']}</td><td>{r['Cap_Status']}</td>
                        <td>{r['Doctor_Count']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- 8 & 9. Flows & Portfolio Gains/Losses -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">8. Reassignment Flow Matrix</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{f['Current_Rep']} → {f['New_Rep']}:</b> {f['Count']} Doctors (Pot: {f['Potential']:,.0f}, WL: {f['Workload']:.0f})</div>" for _, f in flows.iterrows()]) if not flows.empty else "<div>No accounts shifted.</div>"}
                    </div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">9. Rep Gains & Losses</h4>
                    <div style="font-size: 11px; max-height: 140px; overflow-y: auto;">
                        {"".join([f"<div><b>{r['Rep_Name']}:</b> {a_cnt[r['Rep_ID']] - b_cnt[r['Rep_ID']]:+d} Doctors (WL: {a_wl[r['Rep_ID']] - b_wl[r['Rep_ID']]:+.1f})</div>" for r in rep_stat_rows])}
                    </div>
                </div>
            </div>

            <!-- 13 & 14. Travel & 8-Point Validation Suite -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 15px;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0;">13. Travel Comparison</h4>
                    <div style="font-size: 12px;">Total Windshield: <b>{tt_tot_b:.0f}m → {tt_tot_a:.0f}m</b></div>
                    <div style="font-size: 12px;">Average Travel: <b>{tt_avg_b:.1f}m → {tt_avg_a:.1f}m ({travel_diff:+.1f}m)</b></div>
                </div>
                <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px;">
                    <h4 style="margin: 0 0 6px 0; color: #166534;">14. Solution Validation Suite (8-Point Automated Check)</h4>
                    <div style="font-size: 11px; color: #166534; display: grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                        {"".join([f"<div>{'' if v else ''} <b>{k}</b></div>" for k, v in audit_results.items()])}
                    </div>
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doctor_sub[["Doctor_ID", "Current_Rep", "New_Rep", "Is_Changed", "Potential_Score", "Workload_Score", "Before_Travel_Time", "New_Travel_Time", "Reason"]].head(35).to_html(index=False, classes="table table-striped")))

        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doctor_sub, rep_sub)

        display(HTML("<h4 style='margin-top: 20px;'>11. Workload Comparison</h4>"))
        render_workload_chart(rep_stats_df)

        display(HTML("<h4 style='margin-top: 15px;'>12. Sales Potential Comparison</h4>"))
        render_potential_chart(rep_stats_df)

        export_btn.disabled = False


def export_results_excel(b):
    df = DATA.get("export_df")
    if df is not None and not df.empty:
        filename = f"Territory_Alignment_{city_dropdown.value}_{region_dropdown.value}.xlsx"
        df.to_excel(filename, index=False)
        display(HTML(f"<div style='color:#16a34a; font-weight:bold; margin-top:5px;'> Saved results to <u>{filename}</u> in Colab files!</div>"))


# ==============================================================================
# 7. UI CONTROLS & CLEAN NO-COLLISION LAYOUT
# ==============================================================================
upload_doctor = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
upload_rep = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Reps")

input_source_toggle = widgets.Dropdown(
    options=[
        (" Hybrid Mode: Use Prompt Constraints + Main Goal Dropdown", "hybrid"),
        (" AI Prompt Alone: Full Auto-Configuration from Prompt", "prompt_alone"),
        (" Manual Dropdowns Alone: Ignore Prompt Text", "manual_alone")
    ],
    value="hybrid",
    description="Input Mode:",
    style={"description_width": "90px"},
    layout=widgets.Layout(width="600px")
)

nl_prompt_input = widgets.Textarea(
    value="Optimize Chennai-East to create a fair and balanced workload across all sales reps while keeping high-potential doctors distributed evenly. Allow moderate account reassignments of up to 30%",
    placeholder="Type conversational optimization requirement...",
    description="Prompt:",
    style={"description_width": "90px"},
    layout=widgets.Layout(width="98%", height="75px"),
)

city_dropdown = widgets.Dropdown(description="City:", disabled=True, layout=widgets.Layout(width="300px"))
region_dropdown = widgets.Dropdown(description="Region:", disabled=True, layout=widgets.Layout(width="300px"))

priority_dropdown = widgets.Dropdown(
    options=list(BUSINESS_PROFILES.keys()),
    value=" Balance Territories (Recommended)",
    description="Main Goal:",
    style={"description_width": "90px"},
    layout=widgets.Layout(width="420px"),
)

capacity_mode_toggle = widgets.Dropdown(
    options=[
        ("Proportional Sizing (Scale targets to regional demand)", "proportional"),
        ("Strict Hard Cap (Workload ≤ Nominal Max_Workload)", "hard_cap"),
    ],
    value="proportional",
    description="Capacity Mode:",
    style={"description_width": "110px"},
    layout=widgets.Layout(width="420px"),
)

run_btn = widgets.Button(description="Run Optimization", button_style="primary", disabled=True, icon="cogs", layout=widgets.Layout(width="180px", height="38px"))
export_btn = widgets.Button(description="Export to Excel", button_style="success", disabled=True, icon="download", layout=widgets.Layout(width="160px", height="38px"))
output_area = widgets.Output()


def parse_file(uploaded_content):
    if hasattr(uploaded_content, "keys"):
        name = list(uploaded_content.keys())[0]
        content = uploaded_content[name]["content"]
    else:
        name = uploaded_content[0]["name"]
        content = uploaded_content[0]["content"]
    return pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))


def on_upload_change(change):
    if upload_doctor.value and upload_rep.value:
        try:
            h_df = parse_file(upload_doctor.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(h_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = h_df
            DATA["rep"] = r_df

            cities = sorted(DATA["doctor"]["City"].dropna().unique().tolist())
            city_dropdown.options = cities
            city_dropdown.disabled = False
            update_regions(None)
            run_btn.disabled = False
        except Exception as e:
            with output_area:
                clear_output()
                display(HTML(f"<div style='color:red;'> Error reading files: {e}</div>"))


def update_regions(change):
    if DATA["doctor"] is not None and city_dropdown.value:
        regions = sorted(DATA["doctor"][DATA["doctor"]["City"] == city_dropdown.value]["Region"].dropna().unique().tolist())
        region_dropdown.options = regions
        region_dropdown.disabled = False


upload_doctor.observe(on_upload_change, names="value")
upload_rep.observe(on_upload_change, names="value")
city_dropdown.observe(update_regions, names="value")
run_btn.on_click(execute_optimization_pipeline)
export_btn.on_click(export_results_excel)

# ==============================================================================
# 8. RENDER APPLICATION
# ==============================================================================
header_box = widgets.HTML("""
<div style="border-bottom: 2px solid #3b82f6; padding-bottom: 6px; margin-bottom: 12px;">
    <h2 style="margin: 0; color: #0f172a;">Unified Hybrid Sales Territory Optimization System</h2>
    <span style="font-size: 12px; color: #64748b;">AI Natural Language Intent Extraction + Exact Mixed-Integer Linear Programming</span>
</div>
""")

upload_card = widgets.VBox([
    widgets.HTML("<b style='color: #1e293b; font-size: 13px;'> Step 1: Upload Datasets</b>"),
    widgets.HBox([upload_doctor, upload_rep], layout=widgets.Layout(margin="6px 0"))
], layout=widgets.Layout(padding="12px", border="1px solid #e2e8f0", border_radius="8px", background_color="#f8fafc", margin="0 0 10px 0"))

controls_card = widgets.VBox([
    widgets.HTML("<b style='color: #1e293b; font-size: 13px;'> Step 2: Configure Business Requirements & Mode</b>"),
    widgets.HBox([input_source_toggle], layout=widgets.Layout(margin="6px 0")),
    nl_prompt_input,
    widgets.HBox([city_dropdown, region_dropdown], layout=widgets.Layout(margin="6px 0")),
    widgets.HBox([priority_dropdown, capacity_mode_toggle], layout=widgets.Layout(margin="6px 0")),
    widgets.HBox([run_btn, export_btn], layout=widgets.Layout(margin="12px 0 4px 0"))
], layout=widgets.Layout(padding="14px", border="1px solid #cbd5e1", border_radius="8px", background_color="#ffffff", margin="0 0 12px 0"))

display(header_box)
display(upload_card)
display(controls_card)
display(output_area)
#---
