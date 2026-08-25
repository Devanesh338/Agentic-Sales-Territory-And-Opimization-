import pytest
import pandas as pd
import numpy as np
from optimizer.solver import optimize_region

def create_sample_docs(n, current_reps=None):
    docs = []
    for i in range(n):
        docs.append({
            "Doctor_ID": f"DOC{i}",
            "City": "TestCity",
            "Region": "TestRegion",
            "Specialty": "General Physician",
            "Latitude": 10.0 + i * 0.1,
            "Longitude": 20.0 + i * 0.1,
            "Workload_Score": 10.0,
            "Potential_Score": 100.0,
            "Current_Rep": current_reps[i] if current_reps else None
        })
    return pd.DataFrame(docs)

def create_sample_reps(n, max_workload=50.0):
    reps = []
    for i in range(n):
        reps.append({
            "Rep_ID": f"REP{i}",
            "Rep_Name": f"Rep {i}",
            "City": "TestCity",
            "Region": "TestRegion",
            "Latitude": 10.0 + i * 0.1,
            "Longitude": 20.0 + i * 0.1,
            "Max_Workload": max_workload,
            "Medicine_Type": "General Medicine & Anti-Infective",
            "Medicine": "MedA"
        })
    return pd.DataFrame(reps)

def test_docs_less_than_reps():
    docs = create_sample_docs(2, current_reps=["REP0", "REP1"])
    reps = create_sample_reps(4)
    res = optimize_region(docs, reps, " Balance Territories (Recommended)")
    assert res["status"] == "success", res.get("error", "Unknown error")
    assert len(res["assignments"]) == 2

def test_one_doc_many_reps():
    docs = create_sample_docs(1, current_reps=["REP0"])
    reps = create_sample_reps(5)
    res = optimize_region(docs, reps, " Balance Territories (Recommended)")
    assert res["status"] == "success", res.get("error", "Unknown error")

def test_zero_workload_tolerance():
    docs = create_sample_docs(3, current_reps=["REP0", "REP1", "REP2"])
    reps = create_sample_reps(3)
    reps.loc[0, "Max_Workload"] = 10
    reps.loc[1, "Max_Workload"] = 20
    reps.loc[2, "Max_Workload"] = 30
    res = optimize_region(docs, reps, " Balance Territories (Recommended)", tol_wl_override=0.0)
    assert res["status"] == "failed"
    assert "Optimization Infeasible" in res["error"]

def test_duplicate_ids():
    docs = create_sample_docs(2)
    docs.loc[1, "Doctor_ID"] = "DOC0"
    reps = create_sample_reps(2)
    res = optimize_region(docs, reps, " Balance Territories (Recommended)")
    assert res["status"] == "failed"
    assert "Duplicate Doctor_ID" in res["error"]

def test_invalid_current_rep():
    docs = create_sample_docs(2, current_reps=["REP0", "INVALID_REP"])
    reps = create_sample_reps(2)
    res = optimize_region(docs, reps, " Balance Territories (Recommended)")
    assert res["status"] == "failed"
    assert "invalid Current_Rep" in res["error"]

def test_zero_disruption():
    docs = create_sample_docs(2, current_reps=["REP0", "REP1"])
    docs.loc[0, "Workload_Score"] = 100
    docs.loc[1, "Workload_Score"] = 10
    reps = create_sample_reps(2, max_workload=150)
    reps.loc[0, "Max_Workload"] = 50
    reps.loc[1, "Max_Workload"] = 150
    res = optimize_region(docs, reps, " Preserve Existing Relationships", max_disrupt_override=0.0, cap_mode="hard_cap")
    assert res["status"] == "failed"
    assert "Zero disruption is required" in res["error"]

def test_optimal_assignment():
    docs = create_sample_docs(2, current_reps=["REP0", "REP1"])
    reps = create_sample_reps(2)
    res = optimize_region(docs, reps, " Preserve Existing Relationships")
    assert res["status"] == "success", res.get("error", "Unknown error")
    reassignments = sum(1 for a in res["assignments"] if a["Current_Rep"] != a["Optimized_Rep"])
    assert reassignments == 0

def test_zero_capacity_rep():
    docs = create_sample_docs(2, current_reps=["REP0", "REP1"])
    reps = create_sample_reps(2)
    reps.loc[1, "Max_Workload"] = 0.0
    res = optimize_region(docs, reps, " Balance Territories (Recommended)")
    assert res["status"] == "success"
    rep1_assignments = [a for a in res["assignments"] if a["Optimized_Rep"] == "REP1"]
    assert len(rep1_assignments) == 0
