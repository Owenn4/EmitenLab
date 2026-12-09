"""
Unified Streamlit & Server Entrypoint for EmitenLab.
Can be run either via:
  - `streamlit run streamlit_app.py` (or Streamlit Cloud)
  - `python streamlit_app.py` (starts FastAPI/Uvicorn server directly)
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app, is_running_in_streamlit, run_standalone_server, run_streamlit_app  # noqa: E402


if __name__ == "__main__":
    if is_running_in_streamlit():
        run_streamlit_app()
    else:
        run_standalone_server()
