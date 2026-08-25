import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from typing import Tuple, Optional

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
    Max_Workload: float = Field(..., ge=0)
    Medicine_Type: str
    Medicine: str

# Logic for validate_datasets
def validate_datasets(doctor_df: pd.DataFrame, rep_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    try:
        req_doctor = {"Doctor_ID", "City", "Region", "Latitude", "Longitude", "Workload_Score", "Potential_Score"}
        req_rep = {"Rep_ID", "City", "Region", "Latitude", "Longitude", "Max_Workload", "Medicine_Type", "Medicine"}

        if not req_doctor.issubset(doctor_df.columns):
            return False, f"Doctor dataset missing required columns: {req_doctor - set(doctor_df.columns)}"
        if not req_rep.issubset(rep_df.columns):
            return False, f"Sales Rep dataset missing required columns: {req_rep - set(rep_df.columns)}"

        if doctor_df["Doctor_ID"].duplicated().any():
            return False, "Duplicate Doctor_ID found."
        if rep_df["Rep_ID"].duplicated().any():
            return False, "Duplicate Rep_ID found."
            
        if "Current_Rep" in doctor_df.columns:
            valid_reps = set(rep_df["Rep_ID"])
            for idx, row in doctor_df.iterrows():
                curr_rep = row.get("Current_Rep")
                if pd.isna(curr_rep) or not curr_rep:
                    return False, f"Doctor {row.get('Doctor_ID')} has missing or null Current_Rep."
                if curr_rep not in valid_reps:
                    return False, f"Doctor {row.get('Doctor_ID')} has invalid Current_Rep: {curr_rep}."

        for _, row in doctor_df.head(100).iterrows():
            if row.isnull().any():
                return False, f"Missing or NaN values found in Doctor record: {row.get('Doctor_ID')}"
            DoctorRecord(**row.to_dict())
        for _, row in rep_df.head(100).iterrows():
            if row.isnull().any():
                return False, f"Missing or NaN values found in Rep record: {row.get('Rep_ID')}"
            RepRecord(**row.to_dict())
            
        return True, None
    except ValidationError as ve:
        return False, f"Pydantic Validation Error: {ve.errors()[0]['msg']}"
    except Exception as e:
        return False, f"Data Error: {str(e)}"
