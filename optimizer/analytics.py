import numpy as np
import pandas as pd
import scipy.stats as stats
from typing import Dict, Any

def run_statistical_tests(assignments: list, reps: pd.DataFrame) -> Dict[str, Any]:
    if not assignments:
        return {}
        
    df = pd.DataFrame(assignments)
    results = {}
    
    # 1. McNemar's Test: Medicine-to-Specialty Alignment
    b_matched = df.get("Before_Medicine_Matched", pd.Series([False]*len(df))).astype(bool)
    a_matched = df.get("Medicine_Matched", pd.Series([False]*len(df))).astype(bool)

    b_only = int(np.sum(b_matched & ~a_matched))  # Matched before, lost match after
    a_only = int(np.sum(~b_matched & a_matched))  # Unmatched before, gained match after

    if (b_only + a_only) > 0:
        mcnemar_stat = (abs(b_only - a_only) - 1.0) ** 2 / (b_only + a_only)
        mcnemar_pval = float(stats.chi2.sf(mcnemar_stat, df=1))
    else:
        mcnemar_stat, mcnemar_pval = 0.0, 1.0
        
    results["McNemar"] = {
        "statistic": mcnemar_stat,
        "p_value": mcnemar_pval,
        "significant": mcnemar_pval < 0.05,
        "net_gain": a_only - b_only
    }
    
    # 2. Paired Student's t-Test & Wilcoxon: Travel Time
    if "Before_Travel_Time" in df.columns and "New_Travel_Time" in df.columns:
        t_before = df["Before_Travel_Time"].values
        t_after = df["New_Travel_Time"].values
        
        try:
            t_stat, t_pval = stats.ttest_rel(t_before, t_after, alternative="greater")
            if np.isnan(t_pval): t_pval = 1.0
        except Exception:
            t_stat, t_pval = 0.0, 1.0
            
        try:
            w_stat, w_pval = stats.wilcoxon(t_before, t_after, alternative="greater")
        except Exception:
            w_stat, w_pval = 0.0, 1.0
            
        results["Travel_TTest"] = {
            "statistic": float(t_stat) if not np.isnan(t_stat) else 0.0,
            "p_value": float(t_pval) if not np.isnan(t_pval) else 1.0,
            "significant": bool(t_pval < 0.05)
        }
        results["Travel_Wilcoxon"] = {
            "statistic": float(w_stat) if not np.isnan(w_stat) else 0.0,
            "p_value": float(w_pval) if not np.isnan(w_pval) else 1.0,
            "significant": bool(w_pval < 0.05)
        }
        
    # 3. Levene's Test: Workload Variance
    if "Current_Rep" in df.columns and "Optimized_Rep" in df.columns and "Workload_Score" in df.columns:
        rep_list = reps["Rep_ID"].unique().tolist()
        b_wl = df.groupby("Current_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0).values
        a_wl = df.groupby("Optimized_Rep")["Workload_Score"].sum().reindex(rep_list, fill_value=0.0).values

        target_cap = np.mean(a_wl) if len(a_wl) > 0 else 0
        b_dev = np.abs(b_wl - target_cap)
        a_dev = np.abs(a_wl - target_cap)

        try:
            # Check if arrays are not empty and have some variance
            if len(b_dev) > 0 and len(a_dev) > 0 and (np.var(b_dev) > 0 or np.var(a_dev) > 0):
                lev_stat, lev_pval = stats.levene(b_dev, a_dev)
                if np.isnan(lev_pval): lev_pval = 1.0
            else:
                lev_stat, lev_pval = 0.0, 1.0
        except Exception:
            lev_stat, lev_pval = 0.0, 1.0
            
        results["Levene_Workload"] = {
            "statistic": float(lev_stat) if not np.isnan(lev_stat) else 0.0,
            "p_value": float(lev_pval) if not np.isnan(lev_pval) else 1.0,
            "significant": bool(lev_pval < 0.05)
        }

    return results
