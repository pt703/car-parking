import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from stable_baselines3 import DDPG, HerReplayBuffer

# Ensure we can import from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.env.create_env import make_parking_env

EVAL_EPISODES = 50  # How many parking attempts to test

def evaluate_agent(model_path, name, is_her=False):
    print(f"📊 Evaluating {name}...")
    env = make_parking_env() # No render mode needed for pure calculation
    
    # Load Model
    model = None
    if os.path.exists(model_path + ".zip"):
        custom_objects = {"replay_buffer_class": HerReplayBuffer} if is_her else None
        try:
            model = DDPG.load(model_path, env=env, custom_objects=custom_objects)
        except:
            print(f"❌ Failed to load {model_path}")
            return [], []
    else:
        print(f"⚠️ Model missing: {model_path}")
        return [], []

    rewards = []
    successes = []
    
    for i in range(EVAL_EPISODES):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        is_success = False
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            
            if info.get('is_success', False):
                is_success = True
        
        rewards.append(ep_reward)
        successes.append(1 if is_success else 0)
        
    print(f"   -> Success Rate: {np.mean(successes)*100:.1f}%")
    return rewards, successes

if __name__ == "__main__":
    # Paths
    ddpg_path = "experiments/ddpg/checkpoints/ddpg_final"
    her_path = "experiments/her/checkpoints/her_final"

    # Evaluate
    ddpg_r, ddpg_s = evaluate_agent(ddpg_path, "Standard DDPG", is_her=False)
    her_r, her_s = evaluate_agent(her_path, "DDPG + HER", is_her=True)

    # --- PLOTTING ---
    if ddpg_r and her_r:
        save_dir = "report_assets/figures"
        os.makedirs(save_dir, exist_ok=True)
        
        # Plot 1: Success Rate
        plt.figure(figsize=(8, 6))
        rates = [np.mean(ddpg_s)*100, np.mean(her_s)*100]
        bars = plt.bar(['DDPG', 'DDPG+HER'], rates, color=['#ff9999', '#66b3ff'])
        plt.ylabel('Success Rate (%)')
        plt.title('Parking Success Rate Comparison')
        plt.ylim(0, 100)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height, f'{height:.1f}%', ha='center', va='bottom')
        plt.savefig(f"{save_dir}/success_rate.png")
        print(f"✅ Saved plot: {save_dir}/success_rate.png")

        # Plot 2: Reward Boxplot
        plt.figure(figsize=(8, 6))
        plt.boxplot([ddpg_r, her_r], labels=['DDPG', 'DDPG+HER'])
        plt.ylabel('Total Reward')
        plt.title('Reward Stability Comparison')
        plt.savefig(f"{save_dir}/reward_boxplot.png")
        print(f"✅ Saved plot: {save_dir}/reward_boxplot.png")