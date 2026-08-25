from typing import Dict, List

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

# Business profiles defining optimization objective weights and tolerances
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
