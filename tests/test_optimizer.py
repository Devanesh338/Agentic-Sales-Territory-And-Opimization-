import pandas as pd
import json
import os
import sys

# Ensure the optimizer package can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from optimizer.solver import optimize_region
from optimizer.solver import optimize_region
from optimizer.validation import validate_solution_suite
from database.db import get_region_data

def run_test():
    try:
        # Create small dummy dataset to ensure test runs without external dependencies
        print("Creating dummy dataset...")
        doctor_sub = pd.DataFrame({
            "Doctor_ID": [f"Doctor{i}" for i in range(10)],
            "City": ["NYC"]*10,
            "Region": ["East"]*10,
            "Latitude": [40.7128]*10,
            "Longitude": [-74.0060]*10,
            "Workload_Score": [10.0]*10,
            "Potential_Score": [5.0]*10,
            "Current_Rep": ["REP1"]*10,
            "Specialty": ["General Physician"]*10
        })
        rep_sub = pd.DataFrame({
            "Rep_ID": ["REP1", "REP2"],
            "City": ["NYC"]*2,
            "Region": ["East"]*2,
            "Latitude": [40.7128, 40.7300],
            "Longitude": [-74.0060, -73.9900],
            "Max_Workload": [50.0, 50.0],
            "Medicine_Type": ["General Medicine & Anti-Infective", "Anti-Diabetic"],
            "Medicine": ["Amoxicillin", "Metformin"]
        })

        print("Running optimizer...")
        result = optimize_region(doctor_sub, rep_sub, " Balance Territories (Recommended)")
        
        print(f"Status: {result['status']}")
        if result["status"] == "success":
            print(f"Generated {len(result['assignments'])} assignments")
            
            print("Running validation...")
            checks, is_valid = validate_solution_suite(result["assignments"], 10, 50.0, 100.0, result, rep_sub)
            
            validation_result = {
                "valid": is_valid,
                "checks": checks
            }
            
            print(f"Validation Valid: {validation_result['valid']}")
            print(f"Validation Checks: {validation_result['checks']}")
            
            if not validation_result['valid']:
                print(f"Validation failed")
            
            # Check JSON serialization
            try:
                json.dumps(result)
                json.dumps(validation_result)
                print("JSON serialization passed")
            except TypeError as e:
                print(f"JSON serialization failed: {e}")
                
        else:
            print(f"Optimizer failed: {result['error']}")
            
    except Exception as e:
        print(f"Test failed with exception: {e}")

def test_e2e_specialty():
    print("\n--- Running End-to-End Specialty Test for Chennai-East ---")
    data = get_region_data("Chennai-East")
    if not data:
        print("Chennai-East data not found in DB. Did you re-seed?")
        return
    
    doc_df = pd.DataFrame(data["doctors"])
    rep_df = pd.DataFrame(data["reps"])
    
    print(f"Docs: {len(doc_df)}, Reps: {len(rep_df)}")
    
    # Ensure Medicine_Type is present
    assert "Medicine_Type" in rep_df.columns, "Medicine_Type missing from Reps!"
    assert rep_df["Medicine_Type"].notnull().any(), "No Medicine_Type values found!"
    
    result = optimize_region(doc_df, rep_df, " Maximize Medicine & Specialty Match", "proportional")
    
    assert result["status"] == "success", "Optimization failed!"
    
    assignments = result.get("assignments", [])
    assert len(assignments) == len(doc_df), "Not all doctors were assigned!"
    
    before_matches = sum(1 for a in assignments if a.get("Before_Medicine_Matched", False))
    after_matches = sum(1 for a in assignments if a.get("Medicine_Matched", False))
    
    print(f"Specialty Match Before: {before_matches}/{len(assignments)}")
    print(f"Specialty Match After: {after_matches}/{len(assignments)}")
    print("Test passed!\n")

if __name__ == "__main__":
    run_test()
    test_e2e_specialty()
