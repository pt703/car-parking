import numpy as np
import os
from src.ddpg.ddpg import DDPGAgent
from src.her.buffer import HerReplayBuffer
from src.env.create_env import make_parking_env

TOTAL_EPISODES = 500  # Set to 2000+ for final high-quality results ideally 5000 for more training time but it would take 20 min 
BATCH_SIZE = 256

def train_agent(use_her=False):
    # Use our custom environment wrapper
    env = make_parking_env()
    
    # Dimensions
    obs, _ = env.reset()
    state_dim = obs['observation'].shape[0] + obs['desired_goal'].shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    # Setup
    agent = DDPGAgent(state_dim, action_dim, max_action)
    n_goals = 4 if use_her else 0
    buffer = HerReplayBuffer(100000, env, n_sampled_goal=n_goals)
    
    name = "her" if use_her else "ddpg"
    print(f"--- Training {name.upper()} ---")
    
    rewards_log = []
    
    for ep in range(TOTAL_EPISODES):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        
        while not (done or truncated):
            action = agent.select_action(obs)
            # Add noise for exploration
            action = (action + np.random.normal(0, 0.1, size=action_dim)).clip(-max_action, max_action)
            
            next_obs, reward, done, truncated, info = env.step(action)
            
            buffer.push(obs, action, reward, next_obs, done, info)
            obs = next_obs
            ep_reward += reward
            
        # Train Agent
        if len(buffer) > BATCH_SIZE:
            agent.train(buffer, iterations=40, batch_size=BATCH_SIZE)
            
        rewards_log.append(ep_reward)
        
        # Logging
        if (ep + 1) % 10 == 0:
            avg_rew = np.mean(rewards_log[-10:])
            print(f"Episode {ep+1}: Reward = {avg_rew:.2f}")

    # Save Checkpoints
    os.makedirs(f"experiments/{name}/checkpoints", exist_ok=True)
    os.makedirs(f"experiments/{name}/logs", exist_ok=True)
    
    agent.save(f"experiments/{name}/checkpoints/{name}_final")
    np.save(f"experiments/{name}/logs/rewards.npy", rewards_log)
    print(f"✅ {name.upper()} Training Complete. Saved models and logs.")

if __name__ == "__main__":
    # Train both
    train_agent(use_her=False)
    train_agent(use_her=True)