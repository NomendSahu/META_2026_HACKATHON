from models import Action
from typing import Dict, Any

def grade_final_decision(action: Action, ground_truth: Dict[str, str]) -> float:
    """
    Grades the agent's final decision. Base score maxes out at 0.9.
    The remaining 0.1 is awarded dynamically in the environment for network detection.
    """
    score = 0.0
    
    if action.fraud_type == ground_truth.get('fraud_type'):
        score += 0.4
    if action.risk_level == ground_truth.get('risk_level'):
        score += 0.3
    if action.recommended_action == ground_truth.get('recommended_action'):
        score += 0.2
        
    return round(score, 2)