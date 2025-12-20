import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import os
import sys
import torch
import numpy as np

# Ensure we can import from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.ddpg.ddpg import DDPGAgent
from src.env.create_env import make_parking_env

def record_video(model_path, output_folder, name_prefix):
    """
    Records video using the Custom PyTorch Agent (loading .pth files).
    """
    print(f"🎥 Recording video for: {name_prefix}...")
    
    # 1. Create environment with 'rgb_array' render mode (REQUIRED for video)
    env = make_parking_env(render_mode="rgb_array")
    
    # 2. Wrap it to record video
    env = RecordVideo(
        env, 
        video_folder=output_folder, 
        name_prefix=name_prefix,
        episode_trigger=lambda x: True, # Record every episode
        disable_logger=True
    )
    
    # 3. Setup Agent (Must match training architecture)
    obs, _ = env.reset()
    state_dim = obs['observation'].shape[0] + obs['desired_goal'].shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    agent = DDPGAgent(state_dim, action_dim, max_action)
    is_random = True

    # 4. Load the Trained Model (.pth file)
    # Note: DDPGAgent.load() automatically appends '_actor.pth', so we just pass the base path
    full_path_check = model_path + "_actor.pth" if model_path else ""
    
    if model_path and os.path.exists(full_path_check):
        try:
            agent.load(model_path)
            print(f"✅ Loaded model: {model_path}")
            is_random = False
        except Exception as e:
            print(f"❌ Error loading model: {e}")
    else:
        if model_path:
            print(f"⚠️  File not found: {full_path_check}")
        print("⚠️  Running Random Agent (Untrained).")

    # 5. Run 3 Episodes
    for episode in range(3):
        obs, _ = env.reset()
        done = False
        truncated = False
        step = 0
        
        while not (done or truncated):
            if is_random:
                action = env.action_space.sample()
            else:
                # Custom agent uses select_action, not model.predict
                action = agent.select_action(obs)
            
            obs, _, done, truncated, _ = env.step(action)
            step += 1
            
        print(f"   Saved Episode {episode+1} to {output_folder}")
    
    env.close()

if __name__ == "__main__":
    # Define paths based on your folder structure
    ddpg_path = "experiments/ddpg/checkpoints/ddpg_final"
    her_path = "experiments/her/checkpoints/her_final"
    
    # 1. Record Random (Before Training)
    record_video(None, "videos/ddpg_before", "untrained")

    # 2. Record DDPG (After Training)
    record_video(ddpg_path, "videos/ddpg_after", "ddpg_agent")

    # 3. Record HER (After Training)
    record_video(her_path, "videos/her_after", "her_agent")