import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import DDPG, HerReplayBuffer
import os
import sys

# Ensure we can import from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.env.create_env import make_parking_env

def record_video(model_path, output_folder, name_prefix, is_her=False):
    """
    Records a video of the agent playing and saves it to the output folder.
    """
    print(f"🎥 Recording video for: {name_prefix}...")
    
    # 1. Create environment with 'rgb_array' render mode (REQUIRED for video)
    env = make_parking_env(render_mode="rgb_array")
    
    # 2. Wrap it to record video
    # This automatically captures the "top-down" visualization you want
    env = RecordVideo(
        env, 
        video_folder=output_folder, 
        name_prefix=name_prefix,
        episode_trigger=lambda x: True, # Record every episode we run
        disable_logger=True
    )
    
    # 3. Load the Trained Model
    model = None
    if model_path and os.path.exists(model_path + ".zip"):
        custom_objects = {"replay_buffer_class": HerReplayBuffer} if is_her else None
        try:
            model = DDPG.load(model_path, custom_objects=custom_objects)
            print(f"✅ Loaded model: {model_path}")
        except Exception as e:
            print(f"❌ Could not load model: {e}")
            print("⚠️  Running Random Agent instead.")
    else:
        print(f"⚠️  File not found: {model_path}. Running Random Agent.")

    # 4. Run 3 Episodes
    for episode in range(3):
        obs, _ = env.reset()
        done = False
        truncated = False
        step = 0
        
        while not (done or truncated):
            if model:
                # Use the trained agent
                action, _ = model.predict(obs, deterministic=True)
            else:
                # Random action (if model failed to load)
                action = env.action_space.sample()
            
            obs, _, done, truncated, _ = env.step(action)
            step += 1
            
        print(f"   Saved Episode {episode+1} to {output_folder}")
    
    env.close()

if __name__ == "__main__":
    # Define paths based on your folder structure
    ddpg_path = "experiments/ddpg/checkpoints/ddpg_final"
    her_path = "experiments/her/checkpoints/her_final"
    
    # 1. Record DDPG (Before Training / Random if model doesn't exist)
    record_video(None, "videos/ddpg_before", "untrained")

    # 2. Record DDPG (After Training)
    record_video(ddpg_path, "videos/ddpg_after", "ddpg_agent", is_her=False)

    # 3. Record DDPG + HER (After Training)
    record_video(her_path, "videos/her_after", "her_agent", is_her=True)