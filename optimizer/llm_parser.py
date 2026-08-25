import os
import json
from typing import List, Optional
from pydantic import BaseModel, Field
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = None
if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None

class LLMBusinessRequirement(BaseModel):
    detected_city: Optional[str] = Field(None)
    detected_region: Optional[str] = Field(None)
    priority_goal: str = Field(default=" Balance Territories (Recommended)")
    capacity_mode: str = Field(default="proportional")
    workload_tolerance: float = Field(default=0.14, ge=0.01, le=0.50)
    potential_tolerance: float = Field(default=0.20, ge=0.01, le=0.60)
    max_reassignment_pct: float = Field(default=1.00, ge=0.05, le=1.00)
    explanation: str = Field(default="Extracted configuration parameters.")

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

    try:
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
    except Exception as e:
        print(f"Error during LLM extraction: {e}")
        return None
