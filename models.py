from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class Observation(BaseModel):
    complaint_text: str
    phone_number: Optional[str] = None
    transaction_amount: Optional[float] = None
    upi_id: Optional[str] = None
    ip_address: Optional[str] = None
    previous_reports: int = 0
    victim_age: Optional[int] = None
    digital_literacy_level: Optional[str] = None
    
    # Environment state trackers
    tool_results: Dict[str, str] = Field(default_factory=dict)
    step_count: int = 0

class Action(BaseModel):
    action_type: str = Field(description="Must be 'tool' or 'final'")
    
    # Tool action
    tool_name: Optional[str] = Field(
        None, 
        description="lookup_phone_reputation, trace_transaction, ip_geolocation, domain_whois, check_previous_reports, detect_fraud_network"
    )
    
    # Final action
    fraud_type: Optional[str] = Field(
        None, 
        description="phishing, otp_fraud, fake_loan_app, investment_scam"
    )
    risk_level: Optional[str] = Field(
        None, 
        description="low, medium, high, critical"
    )
    recommended_action: Optional[str] = Field(
        None, 
        description="freeze_account, block_phone, alert_bank, report_cybercrime, monitor"
    )

class Reward(BaseModel):
    value: float
    reason: str