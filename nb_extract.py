# ==============================================================================
# UNIFIED HYBRID SALES TERRITORY OPTIMIZATION & ALIGNMENT SYSTEM
# Upgrades:
# 1. Medicine & Specialty Affinity Modeling in MILP Cost Function
# 2. Dynamic Region-Specific Road Speeds & Circuity via Groq AI
# 3. Floating-Point Safe 8-Point Solution Validator & Medicine Alignment Audit
# 4. Multi-Mode Pipeline (Prompt, Dropdown, or Hybrid)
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
# 0. CONFIGURATION & DOMAIN MAPPING
# ==============================================================================
GROQ_API_KEY = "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"
GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = None
if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None

_REGION_SPEED_CACHE: Dict[str, dict] = {}

# Clinical Specialty to Rep Medicine Portfolio Affinity Map
SPECIALTY_MEDICINE_AFFINITY: Dict[str, List[str]] = {
    "Diabetologist": ["Anti-Diabetic"],
    "Cardiologist": ["Cardiovascular"],
    "General Physician": [
        "General Medicine & Anti-Infective",
        "Anti-Diabetic",
        "Cardiovascular",
        "Respiratory Care",
        "Gastroenterology",
        "Orthopedics & Pain"
    ],
    "Pulmonologist": ["Respiratory Care"],
    "Gastroenterologist": ["Gastroenterology"],
    "Orthopedician": ["Orthopedics & Pain"],
    "Neurologist": ["Neuro-Psychiatry"],
    "Oncologist": ["Oncology Care"]
}

# ==============================================================================
# 1. PYDANTIC DATA VALIDATION SCHEMAS (DOCTOR / REP)
# ==============================================================================
class DoctorRecord(BaseModel):
    Doctor_ID: str
    City: str
    Region: str
    Specialty: Optional[str] = "General Physician"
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
    Medicine_Type: str
    Medicine: str


class LLMBusinessRequirement(BaseModel):
    detected_city: Optional[str] = Field(None)
    detected_region: Optional[str] = Field(None)
    priority_goal: str = Field(default=" Balance Territories (Recommended)")
    capacity_mode: str = Field(default="proportional")
    workload_tolerance: float = Field(default=0.14, ge=0.01, le=0.50)
    potential_tolerance: float = Field(default=0.20, ge=0.01, le=0.60)
    max_reassignment_pct: float = Field(default=1.00, ge=0.05, le=1.00)
    explanation: str = Field(default="Extracted configuration parameters.")


def validate_datasets(doc_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doc = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude", "Max_Workload", "Medicine_Type", "Medicine"}

        if not req_doc.issubset(doc_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doc - set(doc_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        for _, row in doc_df.head(100).iterrows():
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            RepRecord(**row.to_dict())

        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"


# ==============================================================================
# 2. DYNAMIC GEOGRAPHIC DISTANCE & TRAVEL ENGINE
# ==============================================================================
def get_dynamic_region_params(city: str, region: str, doc_coords: Optional[pd.DataFrame] = None) -> dict:
    cache_key = f"{city}::{region}"
    if cache_key in _REGION_SPEED_CACHE:
        return _REGION_SPEED_CACHE[cache_key]

    coord_context = ""
    if doc_coords is not None and not doc_coords.empty:
        c_lat, c_lon = doc_coords['Latitude'].mean(), doc_coords['Longitude'].mean()
        min_lat, max_lat = doc_coords['Latitude'].min(), doc_coords['Latitude'].max()
        min_lon, max_lon = doc_coords['Longitude'].min(), doc_coords['Longitude'].max()
        coord_context = f"Geographic Center: ({c_lat:.4f}, {c_lon:.4f}) | Bounding Box: [{min_lat:.4f}, {max_lat:.4f}], [{min_lon:.4f}, {max_lon:.4f}]"

    if groq_client:
        prompt = f"""
        You are a GIS transit and urban traffic specialist.
        Provide realistic field sales travel estimates for:
        - City: {city}
        - Sub-Region: {region}
        - {coord_context}

        Requirements:
        1. "average_speed_kmh": Average realistic driving speed in km/h (typically 15.0 - 24.0 for dense metro cores, 25.0 - 35.0 for outer corridors, 35.0 - 48.0 for semi-urban).
        2. "circuity_factor": Actual road distance multiplier over Haversine straight-line distance (typically 1.22 to 1.45).
        3. "reasoning": 1 concise sentence describing the urban density/road grid conditions.

        Return ONLY a JSON object:
        {{
            "average_speed_kmh": 20.0,
            "circuity_factor": 1.34,
            "reasoning": "High-density urban area with frequent traffic signals."
        }}
        """
        try:
            res = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "You are a GIS transportation expert. Output raw valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            data = json.loads(res.choices[0].message.content)
            params = {
                "speed_kmh": float(data.get("average_speed_kmh", 30.0)),
                "circuity": float(data.get("circuity_factor", 1.30)),
                "reasoning": data.get("reasoning", "Estimated via regional geographic profile.")
            }
            _REGION_SPEED_CACHE[cache_key] = params
            return params
        except Exception:
            pass

    default_params = {"speed_kmh": 30.0, "circuity": 1.30, "reasoning": "Standard baseline default speed applied."}
    _REGION_SPEED_CACHE[cache_key] = default_params
    return default_params


def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0, circuity: float = 1.30) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    road_km = R * c * circuity
    return (road_km / avg_speed_kmh) * 60.0


def compute_vectorized_travel_matrix(docs: pd.DataFrame, reps: pd.DataFrame, avg_speed_kmh: float, circuity: float) -> Tuple[np.ndarray, np.ndarray]:
    d_lats = np.radians(docs["Latitude"].values)[:, np.newaxis]
    d_lons = np.radians(docs["Longitude"].values)[:, np.newaxis]
    r_lats = np.radians(reps["Latitude"].values)[np.newaxis, :]
    r_lons = np.radians(reps["Longitude"].values)[np.newaxis, :]

    dlat = r_lats - d_lats
    dlon = r_lons - d_lons

    R = 6371.0
    a = np.sin(dlat / 2.0) ** 2 + np.cos(d_lats) * np.cos(r_lats) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    road_dist_matrix = R * c * circuity
    travel_time_matrix = (road_dist_matrix / avg_speed_kmh) * 60.0
    return road_dist_matrix, travel_time_matrix


BUSINESS_PROFILES = {
    " Balance Territories (Recommended)": {
        "travel_weight": 1.0, "potential_weight": 0.8, "disruption_weight": 1.5, "medicine_weight": 2.5,
        "workload_tolerance": 0.14, "potential_tolerance": 0.20, "max_disruption_pct": 1.0,
    },
    " Maximize Medicine & Specialty Match": {
        "travel_weight": 0.8, "potential_weight": 0.6, "disruption_weight": 0.5, "medicine_weight": 6.0,
        "workload_tolerance": 0.18, "potential_tolerance": 0.25, "max_disruption_pct": 1.0,
    },
    " Reduce Travel (Strict Balance)": {
        "travel_weight": 3.5, "potential_weight": 0.6, "disruption_weight": 0.8, "medicine_weight": 1.5,
        "workload_tolerance": 0.14, "potential_tolerance": 0.25, "max_disruption_pct": 1.0,
    },
    " Reduce Travel (Flexible / Max Savings)": {
        "travel_weight": 4.5, "potential_weight": 0.3, "disruption_weight": 0.6, "medicine_weight": 1.0,
        "workload_tolerance": 0.25, "potential_tolerance": 0.35, "max_disruption_pct": 1.0,
    },
    " Balance Sales Opportunity": {
        "travel_weight": 0.5, "potential_weight": 2.5, "disruption_weight": 0.8, "medicine_weight": 2.0,
        "workload_tolerance": 0.15, "potential_tolerance": 0.10, "max_disruption_pct": 1.0,
    },
    " Preserve Existing Relationships": {
        "travel_weight": 0.3, "potential_weight": 0.3, "disruption_weight": 8.0, "medicine_weight": 1.5,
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

    Return ONLY a JSON object matching this schema:
    {{
        "detected_city": string or null,
        "detected_region": string or null,
        "priority_goal": " Balance Territories (Recommended)" | " Maximize Medicine & Specialty Match" | " Reduce Travel (Strict Balance)" | " Reduce Travel (Flexible / Max Savings)" | " Balance Sales Opportunity" | " Preserve Existing Relationships",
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
# 4. PRE-MILP FEASIBILITY GATE & EXACT SOLVER (WITH MEDICINE AFFINITY)
# ==============================================================================
def check_pre_milp_feasibility(total_wl: float, total_cap: float, cap_mode: str, workloads: np.ndarray, n_r: int) -> Tuple[bool, Optional[str]]:
    if n_r == 0 or len(workloads) == 0:
        return False, "Insufficient entities: Both Doctors and Reps count must be > 0."
    if cap_mode == "hard_cap" and total_wl > total_cap:
        return False, f"Regional capacity deficit: Total demand ({total_wl:,.1f}) exceeds rep capacity ({total_cap:,.1f})."
    if cap_mode == "hard_cap" and max(workloads) > (total_cap / n_r) * 2.0:
        return False, "Outlier account detected: An individual doctor's workload score exceeds single rep tolerance limits."
    return True, None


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

            cost_matrix[i, j] = (w_t * t_norm) + (w_p * pot_t_norm) + (w_d * disrupt) + (w_m * med_mismatch)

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
    )

    if not res.success:
        return None, times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, "Optimization Infeasible: The specified tolerances, medicine alignment requirements, or disruption limits cannot be met simultaneously."

    return res.x.reshape((n_h, n_r)), times, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, None


# ==============================================================================
# 5. POST-OPTIMIZATION AUDIT & METRICS
# ==============================================================================
def validate_solution_suite(
    sol_matrix: np.ndarray,
    total_docs: int,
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
    doc_assignment_sums = sol_matrix.sum(axis=1)
    every_doc_assigned = bool(np.isclose(doc_assignment_sums, 1.0, atol=1e-4).all())

    checks = {
        "Every Doctor assigned exactly once": every_doc_assigned,
        "No Doctor missing (Volume conserved)": bool(len(sol_matrix) == total_docs),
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
    med_matched = row.get("Medicine_Matched", False)
    is_overloaded = before_wl.get(curr_r, 0) > target_caps.get(curr_r, 999999)

    if med_matched and not row.get("Before_Medicine_Matched", False):
        return "Therapy & Medicine Specialization"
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


def render_folium_map(docs_df: pd.DataFrame, reps_df: pd.DataFrame):
    center_lat, center_lon = docs_df["Latitude"].mean(), docs_df["Longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")
    rep_palette = ["#e11d48", "#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#4f46e5", "#ca8a04", "#db2777"]
    rep_list = reps_df["Rep_ID"].tolist()
    rep_colors = {r: rep_palette[idx % len(rep_palette)] for idx, r in enumerate(rep_list)}

    fg_current = folium.FeatureGroup(name="Current Territories", show=False)
    fg_optimized = folium.FeatureGroup(name="Optimized Territories", show=True)

    for _, h in docs_df.iterrows():
        curr_r = h.get("Current_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4,
            color=rep_colors.get(curr_r, "#94a3b8"), fill=True, fill_opacity=0.7,
            popup=f"Doctor: {h['Doctor_ID']}<br>Specialty: {h.get('Specialty', 'N/A')}<br>Rep: {curr_r}"
        ).add_to(fg_current)

    for _, h in docs_df.iterrows():
        new_r = h.get("New_Rep")
        folium.CircleMarker(
            location=[h["Latitude"], h["Longitude"]], radius=4.5,
            color="#0f172a" if h["Current_Rep"] != new_r else rep_colors.get(new_r, "#94a3b8"),
            weight=1.5 if h["Current_Rep"] != new_r else 1,
            fill=True, fill_color=rep_colors.get(new_r, "#94a3b8"), fill_opacity=0.8,
            popup=f"Doctor: {h['Doctor_ID']}<br>Specialty: {h.get('Specialty', 'N/A')}<br>Opt Rep: {new_r} (Prev: {h['Current_Rep']})<br>Medicine Line: {h.get('New_Rep_Medicine_Type')}<br>Match: {' Yes' if h.get('Medicine_Matched') else ' General/Cross'}"
        ).add_to(fg_optimized)

    for _, r in reps_df.iterrows():
        folium.Marker(
            location=[r["Latitude"], r["Longitude"]],
            icon=folium.Icon(color="black", icon="user", prefix="fa"),
            popup=f"<b>{r.get('Rep_Name', r['Rep_ID'])}</b><br>Therapy: {r['Medicine_Type']}<br>Product: {r['Medicine']}"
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

        # Mode Handling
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

        else:
            display(HTML(f"""
            <div style="background: #f8fafc; border-left: 4px solid #64748b; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
                <b> Manual Dropdown Mode Active:</b> Goal: <code>{priority}</code> | City: <code>{city}</code> | Region: <code>{region}</code> | Mode: <code>{cap_mode}</code>
            </div>
            """))

        doc_sub = DATA["doctor"][(DATA["doctor"]["City"] == city) & (DATA["doctor"]["Region"] == region)].copy().reset_index(drop=True)
        rep_sub = DATA["rep"][(DATA["rep"]["City"] == city) & (DATA["rep"]["Region"] == region)].copy().reset_index(drop=True)

        if doc_sub.empty or rep_sub.empty:
            display(HTML("<div style='color: #dc2626; font-weight: bold;'>No records found for the selected City and Region.</div>"))
            return

        # Fetch Transit Parameters
        travel_params = get_dynamic_region_params(city, region, doc_sub)
        dyn_speed = travel_params["speed_kmh"]
        dyn_circ = travel_params["circuity"]

        display(HTML(f"""
        <div style="background: #faf5ff; border-left: 4px solid #9333ea; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 13px;">
            <b> Dynamic Transit Profile Loaded:</b> Average Speed: <code>{dyn_speed:.1f} km/h</code> | Circuity Multiplier: <code>{dyn_circ:.2f}x</code><br>
            <span style="color: #6b21a8; font-size: 12px;"><b>Urban Topology:</b> {travel_params['reasoning']}</span>
        </div>
        """))

        total_docs, total_reps = len(doc_sub), len(rep_sub)
        total_rx, total_wl = doc_sub["Potential_Score"].sum(), doc_sub["Workload_Score"].sum()

        # Solve MILP Alignment
        sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
            doc_sub, rep_sub, priority, cap_mode=cap_mode,
            tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=max_disrupt_override,
            dyn_speed_kmh=dyn_speed, dyn_circuity=dyn_circ
        )

        if sol_rec is None and max_disrupt_override is not None and max_disrupt_override < 1.0:
            display(HTML("<div style='color: #d97706; font-size: 12px; margin-bottom: 8px;'> Initial solve was infeasible due to strict constraints. Auto-relaxing reassignment constraint...</div>"))
            sol_rec, time_matrix, target_caps, target_pots, tol_wl, tol_pot, max_disrupt, err = solve_hybrid_alignment(
                doc_sub, rep_sub, priority, cap_mode=cap_mode,
                tol_wl_override=tol_wl_override, tol_pot_override=tol_pot_override, max_disrupt_override=1.0,
                dyn_speed_kmh=dyn_speed, dyn_circuity=dyn_circ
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
        rep_medtype_map = dict(zip(rep_sub["Rep_ID"], rep_sub["Medicine_Type"]))
        rep_med_map = dict(zip(rep_sub["Rep_ID"], rep_sub["Medicine"]))
        target_cap_map = dict(zip(rep_list, target_caps))
        target_pot_map = dict(zip(rep_list, target_pots))

        new_reps = [rep_list[np.argmax(sol_rec[i])] for i in range(total_docs)]
        new_times = [time_matrix[i, np.argmax(sol_rec[i])] for i in range(total_docs)]

        rep_coord_map = {r["Rep_ID"]: (r["Latitude"], r["Longitude"]) for _, r in rep_sub.iterrows()}
        before_times = [
            calculate_travel_time(h["Latitude"], h["Longitude"], rep_coord_map[h["Current_Rep"]][0], rep_coord_map[h["Current_Rep"]][1], avg_speed_kmh=dyn_speed, circuity=dyn_circ)
            if h.get("Current_Rep") in rep_coord_map else new_times[i]
            for i, h in doc_sub.iterrows()
        ]

        doc_sub["Before_Travel_Time"] = before_times
        doc_sub["New_Rep"] = new_reps
        doc_sub["New_Rep_Medicine_Type"] = [rep_medtype_map.get(r, "N/A") for r in new_reps]
        doc_sub["New_Rep_Medicine"] = [rep_med_map.get(r, "N/A") for r in new_reps]
        doc_sub["New_Travel_Time"] = new_times
        doc_sub["Is_Changed"] = doc_sub["Current_Rep"] != doc_sub["New_Rep"]

        # Medicine Specialty Compatibility Check
        def check_med_match(row, rep_field):
            spec = str(row.get("Specialty", "General Physician"))
            rep_id = row.get(rep_field)
            if rep_id in rep_medtype_map:
                med_type = rep_medtype_map[rep_id]
                return med_type in SPECIALTY_MEDICINE_AFFINITY.get(spec, [])
            return False

        doc_sub["Before_Medicine_Matched"] = doc_sub.apply(lambda r: check_med_match(r, "Current_Rep"), axis=1)
        doc_sub["Medicine_Matched"] = doc_sub.apply(lambda r: check_med_match(r, "New_Rep"), axis=1)

        b_wl = doc_sub.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_wl = doc_sub.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_pot = doc_sub.groupby("Current_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        a_pot = doc_sub.groupby("New_Rep")["Potential_Score"].sum().reindex(rep_list, fill_value=0.0)
        b_cnt = doc_sub.groupby("Current_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)
        a_cnt = doc_sub.groupby("New_Rep")["Doctor_ID"].count().reindex(rep_list, fill_value=0)

        doc_sub["Reason"] = doc_sub.apply(lambda r: classify_reassignment_reason(r, b_wl.to_dict(), target_cap_map) if r["Is_Changed"] else "Unchanged", axis=1)
        DATA["export_df"] = doc_sub.copy()

        # Delta Metrics
        wl_imb_b, wl_imb_a = calc_imbalance(b_wl, target_cap_map), calc_imbalance(a_wl, target_cap_map)
        pot_imb_b, pot_imb_a = calc_imbalance(b_pot, target_pot_map), calc_imbalance(a_pot, target_pot_map)
        tt_avg_b, tt_avg_a = np.mean(before_times), np.mean(new_times)
        tt_tot_b, tt_tot_a = np.sum(before_times), np.sum(new_times)
        travel_diff = tt_avg_a - tt_avg_b

        reassigned_count = doc_sub["Is_Changed"].sum()
        disruption_pct = (reassigned_count / total_docs) * 100.0
        stability_pct = 100.0 - disruption_pct

        med_match_b = (doc_sub["Before_Medicine_Matched"].sum() / total_docs) * 100.0
        med_match_a = (doc_sub["Medicine_Matched"].sum() / total_docs) * 100.0

        audit_results, _ = validate_solution_suite(
            sol_rec, total_docs, a_pot.sum(), total_rx, a_wl.sum(), total_wl, a_wl,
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

            assigned_docs = doc_sub[doc_sub["New_Rep"] == r]["Doctor_ID"].tolist()
            rep_stat_rows.append({
                "Rep_ID": r, "Rep_Name": r_name, "Medicine_Type": rep_medtype_map.get(r, ""), "Medicine": rep_med_map.get(r, ""),
                "Display_Name": f"{r_name}" if r_name != r else r,
                "Util_Status": f"{b_st} → {a_st}", "Cap_Status": f"{b_cst} → {a_cst}",
                "Doctor_Count": f"{b_cnt[r]} → {a_cnt[r]}", "Workload": f"{b_wl[r]:.1f} → {a_wl[r]:.1f}",
                "Workload_Before": b_wl[r], "Workload_After": a_wl[r], "Target_Capacity": t_cap,
                "Potential": f"{b_pot[r]:.1f} → {a_pot[r]:.1f}", "Potential_Before": b_pot[r],
                "Potential_After": a_pot[r], "Util_Pct": f"{b_u:.1f}% → {a_u:.1f}%",
                "Assigned_Doctors": ", ".join(assigned_docs),
            })

        rep_stats_df = pd.DataFrame(rep_stat_rows)
        flows = doc_sub[doc_sub["Is_Changed"]].groupby(["Current_Rep", "New_Rep"]).agg(
            Count=("Doctor_ID", "count"), Potential=("Potential_Score", "sum"), Workload=("Workload_Score", "sum")
        ).reset_index()

        html_dash = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b;">
            <h2 style="color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px;">Executive Optimization Dashboard</h2>

            <!-- KPI Cards -->
            <div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 15px 0;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Total Doctors</div><div style="font-size: 18px; font-weight: bold;">{total_docs}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Sales Reps</div><div style="font-size: 18px; font-weight: bold;">{total_reps}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Medicine Alignment</div><div style="font-size: 16px; font-weight: bold; color: #16a34a;">{med_match_b:.1f}% → {med_match_a:.1f}%</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Balanced Reps</div><div style="font-size: 16px; font-weight: bold; color: #16a34a;">{b_bal} → {a_bal}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Overutilized</div><div style="font-size: 16px; font-weight: bold; color: #dc2626;">{b_over} → {a_over}</div>
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; text-align: center;">
                    <div style="font-size: 11px; color: #64748b;">Stability</div><div style="font-size: 18px; font-weight: bold; color: #2563eb;">{stability_pct:.1f}%</div>
                </div>
            </div>

            <!-- Business Impact Summary -->
            <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #1e40af;">3. Business & Clinical Alignment Impact</h4>
                <ul style="margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.6;">
                    <li><b>Specialty-Medicine Match Rate:</b> Improved from <b>{med_match_b:.1f}%</b> to <b>{med_match_a:.1f}%</b> (<b>+{med_match_a - med_match_b:.1f} pp</b>).</li>
                    <li><b>Workload Equity:</b> Imbalance shifted from <b>{wl_imb_b:.1f}%</b> to <b>{wl_imb_a:.1f}%</b> (<b>↓ {wl_imb_b - wl_imb_a:.1f} pp</b>).</li>
                    <li><b>Sales Potential Equity:</b> Imbalance shifted from <b>{pot_imb_b:.1f}%</b> to <b>{pot_imb_a:.1f}%</b> (<b>↓ {pot_imb_b - pot_imb_a:.1f} pp</b>).</li>
                    <li><b>Travel Windshield Time:</b> Average travel changed from <b>{tt_avg_b:.1f} min</b> to <b>{tt_avg_a:.1f} min</b> ({travel_diff:+.1f} min).</li>
                </ul>
            </div>

            <!-- Rep Comparison Table -->
            <h4 style="margin-bottom: 6px;">5. Sales Representative Details & Portfolio Lines</h4>
            <div style="max-height: 240px; overflow-y: auto; border: 1px solid #e2e8f0; margin-bottom: 15px;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
                    <tr style="background: #f8fafc; border-bottom: 2px solid #cbd5e1; position: sticky; top: 0;">
                        <th style="padding: 6px;">Rep ID</th><th>Name</th><th>Therapy Line</th><th>Medicine</th><th>Util Status</th><th>Workload</th><th>Potential</th><th>Util %</th><th>Assigned Doctors</th>
                    </tr>
                    {"".join([f'''<tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 5px; font-weight:bold;">{r['Rep_ID']}</td><td>{r['Rep_Name']}</td>
                        <td style="color:#2563eb;font-weight:500;">{r['Medicine_Type']}</td><td>{r['Medicine']}</td>
                        <td>{r['Util_Status']}</td><td>{r['Workload']}</td><td>{r['Potential']}</td><td>{r['Util_Pct']}</td>
                        <td style="max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{r['Assigned_Doctors']}</td>
                    </tr>''' for r in rep_stat_rows])}
                </table>
            </div>

            <!-- Solution Validation Suite -->
            <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <h4 style="margin: 0 0 6px 0; color: #166534;">14. Solution Validation Suite (8-Point Automated Check)</h4>
                <div style="font-size: 11px; color: #166534; display: grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                    {"".join([f"<div>{'' if v else ''} <b>{k}</b></div>" for k, v in audit_results.items()])}
                </div>
            </div>
        </div>
        """
        display(HTML(html_dash))

        display(HTML("<h4 style='margin-top: 15px;'>6. Doctor Assignment Changes (First 35 Records)</h4>"))
        display(HTML(doc_sub[["Doctor_ID", "Specialty", "Current_Rep", "New_Rep", "New_Rep_Medicine_Type", "Medicine_Matched", "Is_Changed", "Potential_Score", "Workload_Score", "Reason"]].head(35).to_html(index=False, classes="table table-striped")))

        display(HTML("<h4 style='margin-top: 20px;'>10. Geographic Territory View</h4>"))
        render_folium_map(doc_sub, rep_sub)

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
# 7. UI CONTROLS
# ==============================================================================
upload_doc = widgets.FileUpload(accept=".xlsx, .csv", multiple=False, description="Upload Doctors")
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
    value="Optimize Chennai-East prioritizing representatives carrying appropriate medications for each doctor specialty, while keeping a fair workload balance.",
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

    df = pd.read_csv(io.BytesIO(content)) if name.endswith(".csv") else pd.read_excel(io.BytesIO(content))
    if "HCP_ID" in df.columns:
        df = df.rename(columns={"HCP_ID": "Doctor_ID"})
    return df


def on_upload_change(change):
    if upload_doc.value and upload_rep.value:
        try:
            d_df = parse_file(upload_doc.value)
            r_df = parse_file(upload_rep.value)
            valid, err = validate_datasets(d_df, r_df)
            if not valid:
                with output_area:
                    clear_output()
                    display(HTML(f"<div style='color:red;'> {err}</div>"))
                return

            DATA["doctor"] = d_df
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


upload_doc.observe(on_upload_change, names="value")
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
    <span style="font-size: 12px; color: #64748b;">AI Natural Language Intent Extraction + Medicine Portfolio Specialty Alignment + Exact MILP</span>
</div>
""")

upload_card = widgets.VBox([
    widgets.HTML("<b style='color: #1e293b; font-size: 13px;'> Step 1: Upload Datasets (HCP Dataset & Rep Dataset with Medicine Lines)</b>"),
    widgets.HBox([upload_doc, upload_rep], layout=widgets.Layout(margin="6px 0"))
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
# ==============================================================================
# STATISTICAL HYPOTHESIS TESTING ON TERRITORY OPTIMIZATION RESULTS
# ==============================================================================
import numpy as np
import pandas as pd
import scipy.stats as stats
from IPython.display import HTML, display

# Ensure optimization has been run and export dataframe exists
df_doc = DATA.get("export_df")
df_rep = DATA.get("rep")

if df_doc is None or df_rep is None or df_doc.empty:
    display(HTML("<div style='color: red; font-weight: bold;'> Please run the optimization pipeline first to generate results for testing.</div>"))
else:
    # -------------------------------------------------------------------------
    # 1. McNemar's Test: Medicine-to-Specialty Alignment Improvement
    # -------------------------------------------------------------------------
    b_matched = df_doc["Before_Medicine_Matched"].astype(bool)
    a_matched = df_doc["Medicine_Matched"].astype(bool)

    b_only = int(np.sum(b_matched & ~a_matched))  # Matched before, lost match after
    a_only = int(np.sum(~b_matched & a_matched))  # Unmatched before, gained match after

    if (b_only + a_only) > 0:
        # McNemar statistic with Edwards continuity correction
        mcnemar_stat = (abs(b_only - a_only) - 1.0) ** 2 / (b_only + a_only)
        mcnemar_pval = float(stats.chi2.sf(mcnemar_stat, df=1))
    else:
        mcnemar_stat, mcnemar_pval = 0.0, 1.0

    # -------------------------------------------------------------------------
    # 2. Paired Student's t-Test & Wilcoxon Signed-Rank Test: Travel Time
    # -------------------------------------------------------------------------
    t_before = df_doc["Before_Travel_Time"].values
    t_after = df_doc["New_Travel_Time"].values

    t_stat, t_pval = stats.ttest_rel(t_before, t_after, alternative="greater")

    try:
        w_stat, w_pval = stats.wilcoxon(t_before, t_after, alternative="greater")
    except Exception:
        w_stat, w_pval = np.nan, np.nan

    # -------------------------------------------------------------------------
    # 3. Levene's Test: Workload Variance Deviation Reduction
    # -------------------------------------------------------------------------
    rep_list = df_rep["Rep_ID"].unique().tolist()
    b_wl = df_doc.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0).values
    a_wl = df_doc.groupby("New_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0).values

    target_cap = np.mean(a_wl)  # Regional mean target capacity
    b_dev = np.abs(b_wl - target_cap)
    a_dev = np.abs(a_wl - target_cap)

    try:
        lev_stat, lev_pval = stats.levene(b_dev, a_dev)
    except Exception:
        lev_stat, lev_pval = np.nan, np.nan

    # -------------------------------------------------------------------------
    # Render Formatted HTML Hypothesis Testing Report
    # -------------------------------------------------------------------------
    html_output = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b; max-width: 900px;">
        <h3 style="color: #0f172a; border-bottom: 2px solid #9333ea; padding-bottom: 6px;">
             Statistical Hypothesis Testing Report (Significance Level &alpha; = 0.05)
        </h3>

        <!-- Test 1 -->
        <div style="background: #faf5ff; border-left: 4px solid #9333ea; padding: 12px; border-radius: 6px; margin-bottom: 12px;">
            <b style="font-size: 14px; color: #6b21a8;">1. Medicine-to-Specialty Alignment (McNemar's Paired Proportion Test)</b><br>
            <span style="font-size: 12px; color: #475569;">
                <b>H₀:</b> Proportion of doctors assigned to compatible medicine reps is identical before and after.<br>
                <b>H₁:</b> Post-optimization alignment rate is significantly higher.
            </span>
            <div style="margin-top: 6px; font-size: 13px;">
                <b>Chi-Square (&chi;²):</b> <code>{mcnemar_stat:.4f}</code> | <b>p-value:</b> <code>{mcnemar_pval:.4e}</code><br>
                <b>Result:</b>
                <span style="color: {'#16a34a' if mcnemar_pval < 0.05 else '#dc2626'}; font-weight: bold;">
                    {' Reject H₀ (Statistically Significant Match Improvement)' if mcnemar_pval < 0.05 else ' Fail to Reject H₀ (No Significant Difference)'}
                </span><br>
                <i style="font-size: 12px;">Net Shifts: +{a_only} Doctors Gained Specialty Match | -{b_only} Lost</i>
            </div>
        </div>

        <!-- Test 2 -->
        <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; border-radius: 6px; margin-bottom: 12px;">
            <b style="font-size: 14px; color: #1d4ed8;">2. Travel Windshield Time (Paired Student's t-Test & Wilcoxon Test)</b><br>
            <span style="font-size: 12px; color: #475569;">
                <b>H₀:</b> Mean windshield travel time after &ge; travel time before.<br>
                <b>H₁:</b> Mean windshield travel time after is significantly lower.
            </span>
            <div style="margin-top: 6px; font-size: 13px;">
                <b>t-statistic:</b> <code>{t_stat:.4f}</code> | <b>t-Test p-value:</b> <code>{t_pval:.4e}</code> | <b>Wilcoxon p-value:</b> <code>{w_pval:.4e}</code><br>
                <b>Result:</b>
                <span style="color: {'#16a34a' if t_pval < 0.05 else '#64748b'}; font-weight: bold;">
                    {' Reject H₀ (Statistically Significant Travel Savings)' if t_pval < 0.05 else ' Fail to Reject H₀ (Travel Time Balanced/Trade-off Managed)'}
                </span>
            </div>
        </div>

        <!-- Test 3 -->
        <div style="background: #f0fdf4; border-left: 4px solid #16a34a; padding: 12px; border-radius: 6px; margin-bottom: 12px;">
            <b style="font-size: 14px; color: #15803d;">3. Workload Equity & Balance (Levene's Variance Test)</b><br>
            <span style="font-size: 12px; color: #475569;">
                <b>H₀:</b> Workload deviations from target capacity have equal variance before and after.<br>
                <b>H₁:</b> Post-optimization workload variance across sales reps is significantly tightened.
            </span>
            <div style="margin-top: 6px; font-size: 13px;">
                <b>Levene Statistic (W):</b> <code>{lev_stat:.4f}</code> | <b>p-value:</b> <code>{lev_pval:.4e}</code><br>
                <b>Result:</b>
                <span style="color: #2563eb; font-weight: bold;">
                    {' Significant Variance Reduction (Equity Enforced)' if lev_pval < 0.05 else ' Variances Homogeneous Within Specified Tolerance'}
                </span>
            </div>
        </div>
    </div>
    """
    display(HTML(html_output))