import copy
import torch
import torch.nn.functional as F
import numpy as np
import os
from src.ddpg.networks import Actor, Critic

class DDPGAgent:
    def __init__(self, state_dim, action_dim, max_action, device='cpu'):
        self.device = device
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-3)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        
        self.max_action = max_action

    def select_action(self, state):
        # Flatten state dict if needed
        if isinstance(state, dict):
            state = np.concatenate([state['observation'], state['desired_goal']])
        
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, iterations=40, batch_size=256):
        for _ in range(iterations):
            state, action, reward, next_state, done = [x.to(self.device) for x in replay_buffer.sample(batch_size)]
            
            # Critic Loss
            with torch.no_grad():
                target_Q = self.critic_target(next_state, self.actor_target(next_state))
                target_Q = reward + (1 - done) * 0.95 * target_Q
            
            current_Q = self.critic(state, action)
            critic_loss = F.mse_loss(current_Q, target_Q)
            
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            # Actor Loss
            actor_loss = -self.critic(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Soft Update
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(0.005 * param.data + 0.995 * target_param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(0.005 * param.data + 0.995 * target_param.data)

    def save(self, filename):
        # Ensure directory exists before saving
        directory = os.path.dirname(filename)
        if not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.actor.state_dict(), filename + "_actor.pth")
        torch.save(self.critic.state_dict(), filename + "_critic.pth")
    
    def load(self, filename):
        self.actor.load_state_dict(torch.load(filename + "_actor.pth", map_location=self.device))
        self.critic.load_state_dict(torch.load(filename + "_critic.pth", map_location=self.device))