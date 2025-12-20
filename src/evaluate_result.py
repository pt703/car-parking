import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import torch

# Ensure we can import from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.ddpg.ddpg import DDPGAgent
from src.env.create_env import make_parking_env

EVAL_EPISODES = 50  # Statistical sample size can increase for better accuracy 

def evaluate_agent(model_path, name):
    print(f"📊 Evaluating {name}...")
    env = make_parking_env() # No render needed for math evaluation
    
    # 1. Setup Architecture (Must match training)
    obs, _ = env.reset()
    state_dim = obs['observation'].shape[0] + obs['desired_goal'].shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    agent = DDPGAgent(state_dim, action_dim, max_action)
    
    # 2. Load Model
    # DDPGAgent adds '_actor.pth' automatically, so we check for that
    full_path = model_path + "_actor.pth"
    
    if model_path and os.path.exists(full_path):
        try:
            agent.load(model_path)
            print(f"   ✅ Loaded: {model_path}")
        except Exception as e:
            print(f"   ❌ Error loading: {e}")
            return [], []
    else:
        print(f"   ❌ Model not found: {full_path}")
        return [], []

    rewards = []
    successes = []
    
    # 3. Run Evaluation Loop
    for i in range(EVAL_EPISODES):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        is_success = False
        
        while not (done or truncated):
            # Select action (Deterministic - no noise added here)
            action = agent.select_action(obs)
            
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            
            if info.get('is_success', False):
                is_success = True
        
        rewards.append(ep_reward)
        successes.append(1 if is_success else 0)
        
    print(f"   -> Success Rate: {np.mean(successes)*100:.1f}%")
    return rewards, successes

if __name__ == "__main__":
    # Define Paths
    ddpg_path = "experiments/ddpg/checkpoints/ddpg_final"
    her_path = "experiments/her/checkpoints/her_final"

    # Run Evaluations
    ddpg_r, ddpg_s = evaluate_agent(ddpg_path, "Standard DDPG")
    her_r, her_s = evaluate_agent(her_path, "DDPG + HER")

    # --- PLOTTING ---
    # Only plot if we successfully got data for both
    if ddpg_r and her_r:
        save_dir = "report_assets/figures"
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Success Rate Bar Chart
        plt.figure(figsize=(8, 6))
        rates = [np.mean(ddpg_s)*100, np.mean(her_s)*100]
        bars = plt.bar(['DDPG', 'DDPG+HER'], rates, color=['#ff9999', '#66b3ff'], edgecolor='black')
        plt.ylabel('Success Rate (%)')
        plt.title('Parking Success Rate Comparison')
        plt.ylim(0, 100)
        
        # Add text labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
                     
        plt.savefig(f"{save_dir}/success_rate.png")
        print(f"\n✅ Saved success plot: {save_dir}/success_rate.png")

        # 2. Reward Box Plot
        plt.figure(figsize=(8, 6))
        plt.boxplot([ddpg_r, her_r], labels=['DDPG', 'DDPG+HER'], patch_artist=True)
        plt.ylabel('Total Reward')
        plt.title('Reward Stability Comparison')
        plt.grid(True, linestyle='--', alpha=0.7)
        
        plt.savefig(f"{save_dir}/reward_boxplot.png")
        print(f"✅ Saved reward plot: {save_dir}/reward_boxplot.png")
    else:
        print("\n⚠️ Skipping plots because one or both models failed to load.")