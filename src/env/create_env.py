import gymnasium as gym
import highway_env
import numpy as np

def make_parking_env(render_mode=None):
    """
    Creates the Parking environment with a specific configuration.
    
    Why use a custom config?
    1. To define the exact observation space (x, y, vx, vy, cos_h, sin_h).
    2. To standardize the reward weights (critical for DDPG stability).
    3. To set the max duration (100 steps is standard for parking).
    """
    
    config = {
        # --- Observation Space ---
        # We use 'KinematicsGoal' which gives us the car's state + the target state
        "observation": {
            "type": "KinematicsGoal",
            "features": ["x", "y", "vx", "vy", "cos_h", "sin_h"],
            "scales": [100, 100, 5, 5, 1, 1],
            "normalize": True
        },
        
        # --- Reward Function (Important for Report) ---
        # The agent gets rewards for getting closer to the goal
        "reward_weights": [1, 0.3, 0.0, 0.0, 0.02, 0.02],
        "success_goal_reward": 0.12,
        "collision_reward": -5,
        
        # --- Dynamics ---
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "duration": 100,  # Max steps per episode
        "screen_width": 600,
        "screen_height": 300,
        "centering_position": [0.5, 0.5],
        "scaling": 7,
        "show_trajectories": False,
        "render_agent": True,
        "offscreen_rendering": False
    }

    # Create the environment with these settings
    env = gym.make("parking-v0", render_mode=render_mode, config=config)
    # --- THE FIX ---
    # Force the video recorder to match the policy frequency (5 FPS)
    # This makes the video play at "Real Time" speed (1x) instead of Fast Forward (6x)
    env.metadata["render_fps"] = config["policy_frequency"]
    
    return env