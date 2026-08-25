SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS doctor_data (
    Doctor_ID TEXT PRIMARY KEY,
    City TEXT,
    Region TEXT,
    Specialty TEXT,
    Latitude REAL,
    Longitude REAL,
    Workload_Score REAL,
    Potential_Score REAL,
    Current_Rep TEXT
);

CREATE TABLE IF NOT EXISTS rep_data (
    Rep_ID TEXT PRIMARY KEY,
    City TEXT,
    Region TEXT,
    Latitude REAL,
    Longitude REAL,
    Max_Workload REAL,
    Medicine_Type TEXT,
    Medicine TEXT
);

CREATE TABLE IF NOT EXISTS current_assignments (
    Doctor_ID TEXT,
    Rep_ID TEXT,
    Region TEXT,
    PRIMARY KEY (Doctor_ID, Rep_ID)
);

CREATE TABLE IF NOT EXISTS travel_data (
    Doctor_ID TEXT,
    Rep_ID TEXT,
    Travel_Time REAL,
    PRIMARY KEY (Doctor_ID, Rep_ID)
);

CREATE TABLE IF NOT EXISTS optimization_results (
    run_id TEXT PRIMARY KEY,
    region TEXT,
    objective TEXT,
    status TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    result_json TEXT
);
"""
