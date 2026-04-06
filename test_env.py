import os
import sys
from openai import OpenAI

# Mock environment variables
os.environ["OPENAI_API_KEY"] = "fake_key"
os.environ["HF_TOKEN"] = "fake_token"

try:
    from env import CyberCrimeInvestigatorEnv
    from models import Action
    print("Imports successful")
    
    env = CyberCrimeInvestigatorEnv()
    print("Env initialized")
    
    task = {
        "description": "Test Task",
        "initial_observation": {
            "complaint_text": "I got scammed",
            "previous_reports": 0
        },
        "ground_truth": {
            "fraud_type": "phishing",
            "risk_level": "medium",
            "recommended_action": "alert_bank"
        }
    }
    
    obs, info = env.reset(task, randomize=False)
    print("Env reset successful")
    
    action = Action(action_type="tool", tool_name="lookup_phone_reputation")
    obs, reward, terminated, truncated, info = env.step(action)
    print("Env step successful")
    print(f"Reward: {reward}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
