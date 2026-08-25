# Agentic Sales Territory Optimization - System Report

This report provides an end-to-end overview of the Agentic Sales Territory Optimization system. It covers the architecture, data flow, and a detailed inspection of every file in the project.

## Architecture Diagram

The system is designed with a clear separation of concerns, divided into three main layers: the Data Layer (Database), the Business Logic Layer (Optimizer), and the Interface Layer (MCP Server).

```mermaid
graph TD
    Client[LLM Agent / User Client] -->|Calls MCP Tools| MCPServer[MCP Server<br>`mcp/server.py`]
    
    subgraph Interface Layer
        MCPServer
    end
    
    subgraph Optimizer Layer
        Preprocessing[`optimizer/preprocessing.py`<br>Input Validation]
        Solver[`optimizer/solver.py`<br>MILP Engine]
        Validation[`optimizer/validation.py`<br>Post-solve Validation]
        
        Preprocessing --> Solver
        Solver --> Validation
    end
    
    subgraph Database Layer
        Models[`database/models.py`<br>SQL Schemas]
        DBLayer[`database/db.py`<br>SQLite CRUD]
        DB[(territory.db<br>SQLite Database)]
        
        Models -.-> DBLayer
        DBLayer <--> DB
    end
    
    MCPServer -->|Reads Data / Saves Results / Applies Changes| DBLayer
    MCPServer -->|Requests Optimization| Solver
```

---

## File-by-File Inspection

Here is a detailed breakdown of the project files, organized by module.

### 1. Database Module (`database/`)
This module handles all data storage, retrieval, and schema definitions using SQLite.

*   **[`database/models.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/database/models.py)**
    *   **Purpose:** Defines the database schema.
    *   **Details:** Contains a single `SCHEMA_SQL` string that creates tables for `doctor_data`, `rep_data`, `current_assignments`, `travel_data`, and `optimization_results`. It serves as the single source of truth for the database structure.
*   **[`database/db.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/database/db.py)**
    *   **Purpose:** Acts as the Data Access Layer (DAL).
    *   **Details:** Handles all interactions with `territory.db`. 
        *   **Initialization:** `initialize_database()` and `load_source_data()` to create tables and seed them from Excel files.
        *   **Reading:** `get_region_data()` aggregates doctor and rep counts, workload/potential scores, and travel times for a specific region.
        *   **Writing:** `save_optimization_result()` stores the JSON output of the solver. `apply_optimization_result()` commits validated assignments back into the live `doctor_data` table.

### 2. Optimizer Module (`optimizer/`)
This module contains the mathematical engine that reassigns Doctors (HCPs) to Sales Representatives based on various business constraints.

*   **[`optimizer/preprocessing.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/optimizer/preprocessing.py)**
    *   **Purpose:** Pre-validates data before it hits the solver.
    *   **Details:** Uses Pydantic models (`DoctorRecord`, `RepRecord`) to ensure the data structures possess required columns and valid data types/ranges (e.g., valid latitudes/longitudes, positive workload scores).
*   **[`optimizer/solver.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/optimizer/solver.py)**
    *   **Purpose:** The core optimization engine.
    *   **Details:** 
        *   **Profiles:** Defines `BUSINESS_PROFILES` (e.g., "Workload Equity Priority", "Travel Efficiency Priority") that dictate how the solver weighs different goals.
        *   **Math:** `calculate_travel_time` uses the Haversine formula to estimate travel times.
        *   **Solver:** `solve_milp_alignment` uses `scipy.optimize.milp` (Mixed-Integer Linear Programming) to find the optimal assignment matrix. It balances workload, territory potential, and disruption limits based on the chosen profile.
*   **[`optimizer/validation.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/optimizer/validation.py)**
    *   **Purpose:** Post-validates the solver's output.
    *   **Details:** The `validate_solution` function takes the proposed assignments and rigorously checks them against the original bounds (did any rep get too much workload? Were any doctors double-assigned?). This acts as a safety net before presenting the results to a user.

### 3. Interface Module (`mcp/`)
This module exposes the system's capabilities to AI agents via the Model Context Protocol (MCP).

*   **[`mcp/server.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/mcp/server.py)**
    *   **Purpose:** The FastMCP server definition.
    *   **Details:** Exposes four specialized tools for an AI agent to use:
        1.  `get_region_data`: Fetch territory stats to analyze the current state.
        2.  `optimize_region`: Trigger a solver run to generate a proposal (creates a "draft" optimization).
        3.  `get_optimization_result`: Fetch the details of the latest proposal.
        4.  `apply_optimization`: A distinct tool to commit the proposal to the live database, ensuring a "human-in-the-loop" workflow where the AI must ask permission before making permanent changes. Includes "stale proposal protection" to prevent applying outdated results.

### 4. Tests Module (`tests/`)
A suite of tests to ensure system reliability.

*   **[`tests/test_database.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/tests/test_database.py)**: End-to-end database tests. It resets the database, loads sample Excel data, queries a region, and simulates saving an optimization result.
*   **[`tests/test_optimizer.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/tests/test_optimizer.py)**: Tests the mathematical solver in isolation using mocked, in-memory Pandas DataFrames representing a small territory. Validates that the MILP solver successfully finds a solution.
*   **[`tests/test_mcp.py`](file:///c:/Users/daksh/OneDrive/Documents/cts%20npn/tests/test_mcp.py)**: Unit tests for the MCP server endpoints to ensure they return the expected data structures and handle invalid inputs gracefully.

---

## Workflow Summary

1. **Initialization**: The SQLite database is seeded with initial state data (doctors, reps, current assignments).
2. **Analysis**: The MCP Server (`get_region_data`) allows inspection of current imbalances in workload or travel.
3. **Proposal**: A request to `optimize_region` extracts data from SQLite, converts it to DataFrames, passes it through Pydantic validation, and feeds it into the SciPy MILP solver.
4. **Validation & Storage**: The solver's output is independently validated (`validation.py`), saved back to the database as a JSON string for review, and summarized for the user.
5. **Application**: Only upon explicit approval, `apply_optimization` modifies the live SQL tables, officially updating the assignments.
