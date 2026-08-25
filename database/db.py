import sqlite3
import json
import pandas as pd
import uuid
import os
from .models import SCHEMA_SQL

# Use an absolute path or relative to project root
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "territory.db")

# Logic for get_connection
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# Logic for initialize_database
def initialize_database():
    with get_connection() as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()

# Logic for insert_doctor_data
def insert_doctor_data(doctor_df: pd.DataFrame):
    with get_connection() as conn:
        doctor_df = doctor_df.where(pd.notnull(doctor_df), None)
        cursor = conn.cursor()
        for _, row in doctor_df.iterrows():
            cursor.execute("""
                INSERT OR REPLACE INTO doctor_data 
                (Doctor_ID, City, Region, Specialty, Latitude, Longitude, Workload_Score, Potential_Score, Current_Rep)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row['Doctor_ID'], row.get('City'), row.get('Region'), row.get('Specialty', 'General Physician'),
                row['Latitude'], row['Longitude'], row.get('Workload_Score'), 
                row.get('Potential_Score'), row.get('Current_Rep')
            ))
        conn.commit()

# Logic for insert_rep_data
def insert_rep_data(rep_df: pd.DataFrame):
    with get_connection() as conn:
        rep_df = rep_df.where(pd.notnull(rep_df), None)
        cursor = conn.cursor()
        for _, row in rep_df.iterrows():
            cursor.execute("""
                INSERT OR REPLACE INTO rep_data 
                (Rep_ID, City, Region, Latitude, Longitude, Max_Workload, Medicine_Type, Medicine)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row['Rep_ID'], row.get('City'), row.get('Region'), 
                row['Latitude'], row['Longitude'], row.get('Max_Workload'),
                row.get('Medicine_Type'), row.get('Medicine')
            ))
        conn.commit()

# Logic for insert_current_assignments
def insert_current_assignments(doctor_df: pd.DataFrame):
    with get_connection() as conn:
        cursor = conn.cursor()
        for _, row in doctor_df.iterrows():
            if pd.notnull(row.get('Current_Rep')):
                cursor.execute("""
                    INSERT OR REPLACE INTO current_assignments (Doctor_ID, Rep_ID, Region)
                    VALUES (?, ?, ?)
                """, (row['Doctor_ID'], row['Current_Rep'], row.get('Region')))
        conn.commit()

# Logic for insert_travel_data
def insert_travel_data(doctor_df: pd.DataFrame):
    # Travel data in the source file applies to the current assignment
    with get_connection() as conn:
        cursor = conn.cursor()
        for _, row in doctor_df.iterrows():
            if pd.notnull(row.get('Current_Rep')) and pd.notnull(row.get('Travel_Time_Min')):
                cursor.execute("""
                    INSERT OR REPLACE INTO travel_data (Doctor_ID, Rep_ID, Travel_Time)
                    VALUES (?, ?, ?)
                """, (row['Doctor_ID'], row['Current_Rep'], row['Travel_Time_Min']))
        conn.commit()

# Logic for save_optimization_result
def save_optimization_result(result: dict, region: str, objective: str):
    run_id = str(uuid.uuid4())
    status = result.get('status', 'failed')
    result_json = json.dumps(result)
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO optimization_results (run_id, region, objective, status, result_json)
            VALUES (?, ?, ?, ?, ?)
        """, (run_id, region, objective, status, result_json))
        conn.commit()
    return run_id

# Logic for apply_optimization_result
def apply_optimization_result(assignments):
    """
    Apply validated optimization assignments to the live database.

    Updates:
      - doctor_data.Current_Rep
      - current_assignments.Rep_ID

    assignments:
      List of dictionaries containing:
      Doctor_ID, Optimized_Rep, Region
    """

    with get_connection() as conn:
        cursor = conn.cursor()

        for assignment in assignments:
            doctor_id = assignment["Doctor_ID"]
            new_rep = assignment["Optimized_Rep"]
            region = assignment.get("Region")

            # Update main Doctor table
            cursor.execute("""
                UPDATE doctor_data
                SET Current_Rep = ?
                WHERE Doctor_ID = ?
            """, (new_rep, doctor_id))

            # Update current assignment table
            cursor.execute("""
                INSERT OR REPLACE INTO current_assignments
                (Doctor_ID, Rep_ID, Region)
                VALUES (?, ?, ?)
            """, (doctor_id, new_rep, region))

        conn.commit()

    return True

# Logic for get_latest_optimization_result
def get_latest_optimization_result(region: str):
    with get_connection() as conn:
        row = conn.execute("""
            SELECT * FROM optimization_results 
            WHERE region = ? 
            ORDER BY created_at DESC LIMIT 1
        """, (region,)).fetchone()
        
        if row:
            d = dict(row)
            d['result_json'] = json.loads(d['result_json'])
            return d
        return None

# Logic for get_region_data
def get_region_data(region: str):
    with get_connection() as conn:
        doctor_rows = conn.execute("SELECT * FROM doctor_data WHERE Region = ?", (region,)).fetchall()
        rep_rows = conn.execute("SELECT * FROM rep_data WHERE Region = ?", (region,)).fetchall()
        
        if not doctor_rows and not rep_rows:
            return None
            
        doctors = [dict(r) for r in doctor_rows]
        reps = [dict(r) for r in rep_rows]
        
        doctor_count = len(doctors)
        rep_count = len(reps)
        
        total_wl = sum(h['Workload_Score'] for h in doctors if h['Workload_Score'])
        total_pot = sum(h['Potential_Score'] for h in doctors if h['Potential_Score'])
        
        avg_wl = total_wl / doctor_count if doctor_count > 0 else 0
        avg_pot = total_pot / doctor_count if doctor_count > 0 else 0
        
        travel_rows = conn.execute("""
            SELECT t.Travel_Time FROM travel_data t
            JOIN doctor_data h ON t.Doctor_ID = h.Doctor_ID
            WHERE h.Region = ?
        """, (region,)).fetchall()
        
        avg_travel = None
        if travel_rows:
            times = [r['Travel_Time'] for r in travel_rows if r['Travel_Time'] is not None]
            if times:
                avg_travel = sum(times) / len(times)
                
        return {
            "region": region,
            "doctor_count": doctor_count,
            "representative_count": rep_count,
            "total_workload": total_wl,
            "total_potential": total_pot,
            "average_workload": avg_wl,
            "average_potential": avg_pot,
            "average_travel_time": avg_travel,
            "doctors": doctors,
            "reps": reps
        }

# Logic for load_source_data
def load_source_data(doctor_path: str, rep_path: str):
    initialize_database()
    doctor_df = pd.read_excel(doctor_path)
    rep_df = pd.read_excel(rep_path)
    
    insert_doctor_data(doctor_df)
    insert_rep_data(rep_df)
    insert_current_assignments(doctor_df)
    insert_travel_data(doctor_df)
    
    return len(doctor_df), len(rep_df), doctor_df['Region'].dropna().unique().tolist()
