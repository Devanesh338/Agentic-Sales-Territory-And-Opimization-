import os
import sys
import pytest
import importlib.util

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import local mcp/server.py avoiding name collision with the pip 'mcp' package
spec = importlib.util.spec_from_file_location("local_mcp_server", os.path.join(os.path.dirname(__file__), '..', 'mcp', 'server.py'))
local_server = importlib.util.module_from_spec(spec)
sys.modules["local_mcp_server"] = local_server
spec.loader.exec_module(local_server)

get_region_data = local_server.get_region_data
optimize_region = local_server.optimize_region
get_optimization_result = local_server.get_optimization_result

def test_mcp_get_region_data():
    res = get_region_data("Chennai-North")
    assert "error" not in res
    assert res["region"] == "Chennai-North"
    assert res["doctor_count"] > 0

def test_mcp_get_region_data_invalid():
    res = get_region_data("Invalid-Region")
    assert "error" in res

def test_mcp_optimize_region():
    res = optimize_region("Chennai-North", "Balance Territories")
    assert res["status"] == "success"
    assert "run_id" in res
    assert res["validation"]["valid"] is True

def test_mcp_optimize_region_invalid_objective():
    res = optimize_region("Chennai-North", "Make them work harder")
    assert res["status"] == "failed"
    assert "error" in res

def test_mcp_get_optimization_result():
    res = get_optimization_result("Chennai-North")
    assert "error" not in res
    assert res["region"] == "Chennai-North"
