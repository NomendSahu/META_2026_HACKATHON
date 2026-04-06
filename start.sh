#!/bin/bash
# Start the OpenEnv server in the background
uvicorn server:app --host 0.0.0.0 --port 8000 &

# Start Streamlit
streamlit run app.py --server.port=8501 --server.address=0.0.0.0
