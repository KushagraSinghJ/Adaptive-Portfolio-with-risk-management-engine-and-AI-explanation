---
description: how to run the Adaptive Portfolio AI project
---

To run the project, follow these steps in your terminal (PowerShell is recommended):

1. **Navigate to the project root directory**:
   ```powershell
   cd "C:\Users\kusha\Downloads\adaptive_portfolio_ai final"
   ```

2. **Run the Core Pipeline** (Run this once to process data and train models):
   // turbo
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

3. **Launch the Dashboard** (Interactive UI):
   // turbo
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
   ```

4. **Launch the API** (Backend Service):
   // turbo
   ```powershell
   .\.venv\Scripts\python.exe app/api.py
   ```

> [!TIP]
> You can open multiple terminal tabs to keep the Dashboard and API running simultaneously.
