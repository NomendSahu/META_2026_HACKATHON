# 🛡️ CyberCrime Investigator AI
**Meta PyTorch OpenEnv Hackathon 2026 Official Submission**

> CyberCrime Investigator AI is a full-fledged Reinforcement Learning (RL) application designed as an autonomous digital forensic analyst. Powered by a Meta OpenEnv / Gymnasium standardized environment, it dynamically investigates digital fraud, limits token costs, and autonomously discovers ground truth.

![UI Preview](https://via.placeholder.com/1000x500.png?text=CyberCrime+Analysis+Platform)

---

## 🏆 Why this project stands out

We built more than just a chatbot wrapper—we engineered a fully compliant computational RL environment designed around rigorous agentic reasoning.

1. **Native Gymnasium Compliance**
   The core intelligence sits atop a flawless `gymnasium.Env` subclass (`env.py`). It adheres strictly to the standardized 5-variable tuple return `(obs, reward, terminated, truncated, info)`, making it native to the OpenEnv grading pipeline.
2. **Dynamic Live Instantiation**
   Instead of testing on hard-coded benchmarks, users input real-world scam complaints (raw text). An ingestion LLM parses the victim's complaint, engineers the simulated target footprints (IPs, UPI bounds), and procedurally spins up a unique RL episode every time. 
3. **Dual-Inference Failsafe Array**
   Built with a robust failover fallback. If the primary intelligence (OpenAI) hits rate limits or fails, the execution loop seamlessly hooks into Hugging Face `gemma-2-2b-it` to maintain zero downtime.

---

## 🧠 System & Reward Architecture

Our RL agent must balance forensic depth against API costs. It makes isolated choices continuously until reaching a high-confidence termination state.

```mermaid
graph TD
    %% Styling
    classDef llm fill:#2f81f7,stroke:#1f5abd,stroke-width:2px,color:white;
    classDef process fill:#161b22,stroke:#30363d,stroke-width:2px,color:white;
    classDef env fill:#3fb950,stroke:#2b8b3d,stroke-width:2px,color:white;
    classDef failsafe fill:#f85149,stroke:#b33530,stroke-width:2px,color:white;

    Sub[Raw Victim Complaint]:::process --> Extract[LLM Pre-Parser: Extract IOs & Ground Truth]:::llm
    Extract --> Init((Gymnasium.reset)):::env
    
    Init --> Obs[Observation Space]:::process
    Obs --> Agent{Agent Decisions}:::llm
    
    Agent -->|API Timeout / Rate Limit| Fallback[HuggingFace Fallback Inference]:::failsafe
    Fallback --> Action
    Agent -->|Valid Inference| Action[Action Generation]:::process
    
    Action -->|action_space: tool| Tools[Forensic API Tool]:::env
    Tools -->|Cost Penalty applied| Step1((Environment Step)):::env
    Step1 -->|New State + Reward| Obs
    
    Action -->|action_space: final| Grade[Final Verdict Grading]:::env
    Grade -->|Compare vs Ground Truth| Terminate((Terminated=True)):::env
```

### ⚖️ The Penalty Matrix
In our OpenEnv framework, actions carry weight. To prevent the intelligence from spamming pointless queries, the environment enforces:
*   `[-0.05]` **Financial Drag:** Baseline penalty applied every time a generic tool is queried.
*   `[-0.10]` **Redundancy Penalty:** Applied if the agent queries a tool it has already used.
*   `[-0.50]` **False Accusation:** Severe penalty if the agent finalizes with an incorrect fraud classification.
*   `[Max Steps = 5]` **Truncated:** Episodes abruptly end if the agent cannot reason effectively within 5 actions.

---

## 🚀 One-Click Deployment (Judging Ready)

This repository holds a complete, immutable Docker structure optimized for hackathon evaluators.

**Prerequisites:** 
- Docker & Docker-Compose installed locally.

**Execution:**
```bash
git clone https://github.com/NomendSahu/META_2026_HACKATHON.git
cd cybercrime-openenv

# 1. Provide necessary keys (HuggingFace token allows testing the failover state)
export OPENAI_API_KEY="sk-..."
export HF_TOKEN="hf_..."
Open it in the Chrome browser for the best experience.
# 2. Build and run the self-contained RL dashboard
docker-compose up --build
```
> **Access the interface:** Navigate your browser to `http://localhost:8501`. 

---

## 🔥 Dual-Inference Flow

```mermaid
sequenceDiagram
    participant UI as User Dashboard
    participant Env as Gymnasium Env
    participant P1 as Primary LLM (OpenAI)
    participant F1 as Failsafe LLM (Hugging Face)
    
    UI->>Env: Describe Crime
    Env->>P1: Classify text & Generate Episode
    alt API Failure / Rate Quota hit
        P1--xEnv: Error 429
        Env->>F1: Trigger Fallback Analysis
        F1-->>Env: Safe Classified Task
    else Success
        P1-->>Env: Detailed Task
    end
    Env-->>UI: Observation Space Ready
```

*Architected By AstraNova Team for the Meta PyTorch OpenEnv National Hackathon.*
