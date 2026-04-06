"""
FastAPI server for the CyberCrime Investigator OpenEnv environment.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openenv.core.env_server.http_server import create_app
from env import CyberCrimeInvestigatorEnv
from models import Action, Observation

app = create_app(
    CyberCrimeInvestigatorEnv,
    Action,
    Observation,
    env_name="cybercrime-openenv",
    max_concurrent_envs=10,
)


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
