import numpy as np
import torch

class HerReplayBuffer:
    def __init__(self, capacity, env, n_sampled_goal=4):
        self.capacity = capacity
        self.env = env
        self.n_sampled_goal = n_sampled_goal
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done, info):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done, info)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        indices = np.random.randint(0, len(self.buffer), batch_size)
        states, actions, rewards, next_states, dones = [], [], [], [], []

        for i in indices:
            s, a, r, ns, d, info = self.buffer[i]
            
            # 1. Standard Experience
            state_vec = np.concatenate([s['observation'], s['desired_goal']])
            next_state_vec = np.concatenate([ns['observation'], s['desired_goal']])
            states.append(state_vec)
            actions.append(a)
            rewards.append(r)
            next_states.append(next_state_vec)
            dones.append(d)
            
            # 2. HER Experience
            if self.n_sampled_goal > 0:
                fake_goal = ns['achieved_goal']
                
                # --- THE FIX IS HERE: use .unwrapped ---
                # We access the raw environment to calculate the new reward
                her_reward = self.env.unwrapped.compute_reward(fake_goal, fake_goal, info)
                
                her_state = np.concatenate([s['observation'], fake_goal])
                her_next_state = np.concatenate([ns['observation'], fake_goal])
                
                states.append(her_state)
                actions.append(a)
                rewards.append(her_reward)
                next_states.append(her_next_state)
                dones.append(0.0)

        # Return Tensors
        sample_idx = np.random.choice(len(states), batch_size)
        
        return (
            torch.FloatTensor(np.array(states)[sample_idx]),
            torch.FloatTensor(np.array(actions)[sample_idx]),
            torch.FloatTensor(np.array(rewards)[sample_idx]).unsqueeze(1),
            torch.FloatTensor(np.array(next_states)[sample_idx]),
            torch.FloatTensor(np.array(dones)[sample_idx]).unsqueeze(1)
        )
    
    def __len__(self):
        return len(self.buffer)