import os
import requests
from openai import OpenAI

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:7860")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
HF_TOKEN = os.getenv("HF_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "dummy-key")

def build_headers():
    headers = {"Content-Type": "application/json"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    return headers

def log_start(task_name, env_name, model):
    print(f"[START] task={task_name} env={env_name} model={model}")

def log_step(step, action, reward, done, error):
    err_str = "null" if error is None else str(error)
    safe_action = str(action).replace("\n", " ").strip()
    print(f"[STEP] step={step} action={safe_action} reward={float(reward):.2f} done={str(done).lower()} error={err_str}")

def log_end(success, steps, score, rewards):
    rewards_str = ",".join([f"{float(r):.2f}" for r in rewards])
    print(f"[END] success={str(success).lower()} steps={steps} score={float(score):.3f} rewards={rewards_str}")

def run_inference():
    client = OpenAI(
        api_key=OPENAI_API_KEY, 
        base_url=os.getenv("OPENAI_BASE_URL")
    )
    
    try:
        reset_res = requests.post(f"{API_BASE_URL}/reset", headers=build_headers(), timeout=5).json()
        obs = reset_res.get("observation", "")
        task_name = reset_res.get("task_name", "unknown")
        env_name = reset_res.get("env_name", "SEAA")
        
        log_start(task_name=task_name, env_name=env_name, model=MODEL_NAME)
        
        done = False
        step = 0
        rewards = []
        history = [{"role": "system", "content": "You are a smart AI agent. Answer concisely."}]
        last_reward = 0.0
        
        while not done and step < 20:
            step += 1
            
            # Step A: Build Prompt
            prompt = f"Observation: {obs}\nCurrent Step: {step}\nLast Reward: {last_reward}\nWhat is your action?"
            history.append({"role": "user", "content": prompt})
            
            # Step B: Call LLM
            action = "hello"
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=history,
                    max_tokens=30
                )
                if response.choices and response.choices[0].message.content:
                    action = response.choices[0].message.content.strip()
            except Exception:
                action = "hello"
                
            history.append({"role": "assistant", "content": action})
                
            # Step C: Send Action to Environment
            try:
                step_res = requests.post(f"{API_BASE_URL}/step", json={"action": action}, headers=build_headers(), timeout=5).json()
                obs = step_res.get("observation", "")
                reward = float(step_res.get("reward", 0.0))
                done = step_res.get("done", False)
                error = step_res.get("error")
            except Exception as e:
                obs = ""
                reward = 0.0
                done = True
                error = str(e)
            
            # Step F: Update Loop State    
            last_reward = reward
            rewards.append(reward)
            
            # Step E: Log Step
            log_step(step, action, reward, done, error)
            
        # Final Scoring
        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = max(0.0, min(1.0, score))
        log_end(success=True, steps=step, score=score, rewards=rewards)

    except Exception as e:
        log_start(task_name="unknown", env_name="SEAA", model=MODEL_NAME)
        log_end(success=False, steps=0, score=0.0, rewards=[])

if __name__ == "__main__":
    run_inference()
