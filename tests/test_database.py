import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from database.db import (
    initialize_database,
    load_source_data,
    get_region_data,
    save_optimization_result,
    get_latest_optimization_result,
    DB_PATH
)

def test_database():
    # Remove existing db if it exists for a clean test
    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
        except PermissionError:
            print("DB locked by server, skipping remove.")
        
    doctor_path = "data/source/Expanded_HCP_Dataset_5000 (1).xlsx"
    rep_path = "data/source/Expanded_Sales_Representatives_With_Medicines.xlsx"
    
    print("Loading data...")
    doctor_count, rep_count, regions = load_source_data(doctor_path, rep_path)
    print(f"Loaded Doctors: {doctor_count}")
    print(f"Loaded Reps: {rep_count}")
    print(f"Available Regions: {regions}")
    
    assert doctor_count > 0, "No Doctors loaded"
    assert rep_count > 0, "No Reps loaded"
    assert len(regions) > 0, "No regions found"
    
    region_to_query = regions[0]
    region_data = get_region_data(region_to_query)
    
    assert region_data is not None, "Region data should not be None"
    assert region_data["region"] == region_to_query
    assert region_data["doctor_count"] > 0
    assert region_data["representative_count"] > 0
    
    print(f"\nRegion {region_to_query} Summary:")
    print(f"Doctors: {region_data['doctor_count']}")
    print(f"Reps: {region_data['representative_count']}")
    print(f"Total Workload: {region_data['total_workload']:.2f}")
    print(f"Total Potential: {region_data['total_potential']:.2f}")
    print(f"Avg Workload: {region_data['average_workload']:.2f}")
    print(f"Avg Potential: {region_data['average_potential']:.2f}")
    if region_data['average_travel_time'] is not None:
        print(f"Avg Travel Time: {region_data['average_travel_time']:.2f}")
    
    dummy_result = {
        "status": "success",
        "assignments": [{"Doctor_ID": "HCP0001", "Optimized_Rep": "REP001"}]
    }
    run_id = save_optimization_result(dummy_result, region_to_query, "Balanced")
    assert run_id is not None
    
    saved_result = get_latest_optimization_result(region_to_query)
    assert saved_result is not None
    assert saved_result["run_id"] == run_id
    assert saved_result["result_json"]["status"] == "success"
    
    print("\nAll database tests passed successfully.")

if __name__ == "__main__":
    test_database()
