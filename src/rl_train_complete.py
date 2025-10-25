"""
Complete training script with fixes:
1. Fixed stuck counting (only count once per stuck event)
2. Better phase transition handling with retry logic
3. Added KL divergence and comprehensive RL metrics
4. Enhanced crash prevention
5. Better resource cleanup
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import os
import json
import time
import gc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =============================
# ACTOR-CRITIC NETWORK
# =============================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        self.actor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        
        self.throttle_head = nn.Sequential(
            nn.Linear(action_dim, 1),
            nn.Sigmoid()
        )
        
        self.steer_head = nn.Sequential(
            nn.Linear(action_dim, 1),
            nn.Tanh()
        )
        
        self.brake_head = nn.Sequential(
            nn.Linear(action_dim, 1),
            nn.Sigmoid()
        )
        
        self.log_std = nn.Parameter(torch.zeros(3))
        
        self.critic = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=0.01)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state):
        features = self.shared(state)
        action_features = self.actor(features)
        throttle = self.throttle_head(action_features)
        steer = self.steer_head(action_features)
        brake = self.brake_head(action_features)
        action_mean = torch.cat([throttle, steer, brake], dim=-1)
        value = self.critic(features)
        return action_mean, value
    
    def act(self, state, deterministic=False):
        action_mean, value = self.forward(state)
        
        if deterministic:
            return action_mean, torch.zeros(1), value.squeeze(-1)
        
        std = torch.exp(self.log_std.clamp(-2, 0.5))
        dist = Normal(action_mean, std)
        action = dist.sample()
        
        action[:, 0] = torch.clamp(action[:, 0], 0, 1)
        action[:, 1] = torch.clamp(action[:, 1], -1, 1)
        action[:, 2] = torch.clamp(action[:, 2], 0, 1)
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, value.squeeze(-1)

# =============================
# PPO WITH ENHANCED METRICS
# =============================
class PPO:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, 
                 gae_lambda=0.95, clip_epsilon=0.2, value_coef=0.5, 
                 entropy_coef=0.01, max_grad_norm=0.5):
        
        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
    def select_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        with torch.no_grad():
            action, log_prob, value = self.policy.act(state, deterministic)
        
        return (
            action.cpu().numpy().flatten(),
            log_prob.cpu().item(),
            value.cpu().item()
        )
    
    def compute_gae(self, rewards, values, dones, next_value):
        advantages = []
        gae = 0
        
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[step + 1]
            
            delta = rewards[step] + self.gamma * next_val * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[step]) * gae
            advantages.insert(0, gae)
        
        advantages = torch.FloatTensor(advantages).to(device)
        returns = advantages + torch.FloatTensor(values).to(device)
        
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(self, states, actions, rewards, dones, old_log_probs, values, n_epochs=4):
        states = torch.FloatTensor(states).to(device)
        actions = torch.FloatTensor(actions).to(device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(device)
        
        with torch.no_grad():
            _, next_value = self.policy.forward(states[-1].unsqueeze(0))
            next_value = next_value.squeeze().cpu().item()
        
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # Track metrics
        policy_losses = []
        value_losses = []
        entropies = []
        kl_divs = []
        clip_fractions = []
        
        for epoch in range(n_epochs):
            action_mean, values_pred = self.policy.forward(states)
            
            std = torch.exp(self.policy.log_std.clamp(-2, 0.5))
            dist = Normal(action_mean, std)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()
            
            ratio = torch.exp(log_probs - old_log_probs)
            
            # KL divergence approximation
            with torch.no_grad():
                approx_kl = ((ratio - 1) - (log_probs - old_log_probs)).mean()
                clip_fraction = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean()
            
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            value_loss = nn.functional.mse_loss(values_pred.squeeze(), returns)
            
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropies.append(entropy.item())
            kl_divs.append(approx_kl.item())
            clip_fractions.append(clip_fraction.item())
        
        # Calculate explained variance
        with torch.no_grad():
            var_y = returns.var()
            explained_var = 1 - (returns - values_pred.squeeze()).var() / (var_y + 1e-8)
        
        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
            'kl_divergence': np.mean(kl_divs),
            'clip_fraction': np.mean(clip_fractions),
            'explained_variance': explained_var.item()
        }
    
    def save(self, path):
        torch.save({
            'model_state': self.policy.state_dict(),
            'optimizer_state': self.optimizer.state_dict()
        }, path)
        print(f"[SAVE] Model saved to {path}")
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=device)
        self.policy.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        print(f"[LOAD] Model loaded from {path}")

# =============================
# REWARD CALCULATOR
# =============================
class RewardCalculator:
    def __init__(self, phase='basic'):
        self.phase = phase
        self.prev_distance = 0
        self.stuck_counter = 0
        self.progress_buffer = []
    
    def calculate(self, info, prev_info=None):
        """Calculate phase-specific rewards"""
        
        speed = info.get('speed', 0)
        lateral_dist = info.get('lateral_dist', 0)
        distance_traveled = info.get('distance_traveled', 0)
        collision = info.get('collision', False)
        stuck = info.get('stuck', False)
        
        reward = 0
        
        if self.phase == 'basic':
            # PHASE 1: Focus on smooth forward movement
            if speed > 3.0 and speed < 10.0:
                reward += 2.0
            elif speed > 1.0:
                reward += 1.0
            else:
                reward -= 0.5
            
            if distance_traveled > 0.1:
                reward += distance_traveled * 5.0
            
            if abs(lateral_dist) < 2.0:
                reward += 0.5
            elif abs(lateral_dist) > 3.5:
                reward -= 1.0
            
            if collision:
                reward -= 5.0
            
        elif self.phase == 'normal':
            # PHASE 2: Balanced driving
            target_speed = 8.0
            speed_error = abs(speed - target_speed)
            if speed_error < 2.0:
                reward += 1.5
            elif speed > 1.0:
                reward += 0.5
            else:
                reward -= 1.0
            
            reward += distance_traveled * 3.0
            
            if abs(lateral_dist) < 1.0:
                reward += 1.0
            elif abs(lateral_dist) < 2.0:
                reward += 0.3
            else:
                reward -= 1.5
            
            if collision:
                reward -= 10.0
            if stuck:
                reward -= 2.0
                
        elif self.phase == 'native':
            # PHASE 3: Aggressive driving
            reward += distance_traveled * 6.0
            
            if speed > 10.0:
                reward += 2.0
            elif speed > 5.0:
                reward += 1.0
            elif speed < 2.0:
                reward -= 2.0
            
            if abs(lateral_dist) < 3.0:
                reward += 0.3
            elif abs(lateral_dist) > 4.0:
                reward -= 0.5
            
            if stuck:
                self.stuck_counter += 1
                reward -= 3.0 * self.stuck_counter
            else:
                self.stuck_counter = max(0, self.stuck_counter - 1)
            
            if collision:
                reward -= 7.0
            
            if distance_traveled > 1.0 and abs(lateral_dist) > 1.5:
                reward += 1.0
        
        return float(np.clip(reward, -15.0, 15.0))

# =============================
# ENHANCED TRAINING MONITOR
# =============================
class EnhancedTrainingMonitor:
    def __init__(self, phase_name, save_dir):
        self.phase_name = phase_name
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        self.metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'episode_collisions': [],
            'episode_stucks': [],
            'avg_speeds': [],
            'policy_losses': [],
            'value_losses': [],
            'entropies': [],
            'kl_divergences': [],
            'clip_fractions': [],
            'explained_variances': []
        }
        
        self.start_time = time.time()
        self.last_summary_time = time.time()
    
    def update(self, episode_data=None, training_data=None):
        """Update metrics"""
        if episode_data:
            for key, value in episode_data.items():
                if key in ['reward', 'length', 'collisions', 'stucks', 'avg_speed']:
                    metric_key = {
                        'reward': 'episode_rewards',
                        'length': 'episode_lengths',
                        'collisions': 'episode_collisions',
                        'stucks': 'episode_stucks',
                        'avg_speed': 'avg_speeds'
                    }.get(key, key)
                    self.metrics[metric_key].append(value)
        
        if training_data:
            self.metrics['policy_losses'].append(training_data['policy_loss'])
            self.metrics['value_losses'].append(training_data['value_loss'])
            self.metrics['entropies'].append(training_data['entropy'])
            self.metrics['kl_divergences'].append(training_data['kl_divergence'])
            self.metrics['clip_fractions'].append(training_data['clip_fraction'])
            self.metrics['explained_variances'].append(training_data['explained_variance'])
    
    def print_summary(self, episode):
        """Print training summary"""
        current_time = time.time()
        if current_time - self.last_summary_time > 30:
            self.last_summary_time = current_time
            elapsed = current_time - self.start_time
            
            print("\n" + "="*70)
            print(f"{self.phase_name} - Training Summary")
            print(f"Time Elapsed: {elapsed/60:.1f} minutes")
            print("-"*70)
            
            if len(self.metrics['episode_rewards']) > 0:
                recent = self.metrics['episode_rewards'][-50:]
                print(f"Episode: {episode}")
                print(f"Avg Reward (last 50): {np.mean(recent):.2f}")
                print(f"Max Reward: {max(self.metrics['episode_rewards']):.2f}")
                print(f"Total Collisions: {sum(self.metrics['episode_collisions'])}")
                print(f"Total Stucks: {sum(self.metrics['episode_stucks'])}")
                
                if len(self.metrics['avg_speeds']) > 0:
                    print(f"Avg Speed: {np.mean(self.metrics['avg_speeds'][-50:]):.2f} m/s")
                
                if len(self.metrics['kl_divergences']) > 10:
                    print(f"KL Divergence: {np.mean(self.metrics['kl_divergences'][-10:]):.4f}")
            print("="*70 + "\n")
    
    def save_plots(self):
        """Generate and save comprehensive plots"""
        episodes = np.arange(len(self.metrics['episode_rewards']))
        
        if len(episodes) == 0:
            return
        
        # Create figure with 3x3 subplots
        fig, axes = plt.subplots(3, 3, figsize=(18, 14))
        fig.suptitle(self.phase_name, fontsize=16, fontweight='bold')
        
        # 1. Episode Rewards
        ax = axes[0, 0]
        ax.plot(episodes, self.metrics['episode_rewards'], 'b-', alpha=0.3, label='Raw')
        if len(self.metrics['episode_rewards']) > 50:
            ma = np.convolve(self.metrics['episode_rewards'], np.ones(50)/50, mode='valid')
            ax.plot(np.arange(len(ma)), ma, 'b-', linewidth=2, label='MA(50)')
        ax.set_title('Episode Rewards', fontweight='bold')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Episode Lengths
        ax = axes[0, 1]
        ax.plot(episodes, self.metrics['episode_lengths'], 'g-', alpha=0.6)
        ax.set_title('Episode Lengths', fontweight='bold')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.grid(True, alpha=0.3)
        
        # 3. Cumulative Issues
        ax = axes[0, 2]
        if len(self.metrics['episode_collisions']) > 0:
            ax.plot(episodes, np.cumsum(self.metrics['episode_collisions']), 'r-', 
                   linewidth=2, label='Collisions')
        if len(self.metrics['episode_stucks']) > 0:
            ax.plot(episodes, np.cumsum(self.metrics['episode_stucks']), 'orange', 
                   linewidth=2, label='Stucks')
        ax.set_title('Cumulative Issues', fontweight='bold')
        ax.set_xlabel('Episode')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Policy Loss
        if len(self.metrics['policy_losses']) > 0:
            updates = np.arange(len(self.metrics['policy_losses']))
            ax = axes[1, 0]
            ax.plot(updates, self.metrics['policy_losses'], 'purple', alpha=0.6)
            ax.set_title('Policy Loss', fontweight='bold')
            ax.set_xlabel('Update')
            ax.grid(True, alpha=0.3)
        
        # 5. Value Loss
        if len(self.metrics['value_losses']) > 0:
            ax = axes[1, 1]
            ax.plot(updates, self.metrics['value_losses'], 'green', alpha=0.6)
            ax.set_title('Value Loss', fontweight='bold')
            ax.set_xlabel('Update')
            ax.grid(True, alpha=0.3)
        
        # 6. KL Divergence
        if len(self.metrics['kl_divergences']) > 0:
            ax = axes[1, 2]
            ax.plot(updates, self.metrics['kl_divergences'], 'red', alpha=0.6)
            ax.axhline(y=0.01, color='gray', linestyle='--', label='Target (0.01)')
            ax.set_title('KL Divergence', fontweight='bold')
            ax.set_xlabel('Update')
            ax.set_ylabel('KL Div')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 7. Entropy
        if len(self.metrics['entropies']) > 0:
            ax = axes[2, 0]
            ax.plot(updates, self.metrics['entropies'], 'blue', alpha=0.6)
            ax.set_title('Entropy', fontweight='bold')
            ax.set_xlabel('Update')
            ax.grid(True, alpha=0.3)
        
        # 8. Clip Fraction
        if len(self.metrics['clip_fractions']) > 0:
            ax = axes[2, 1]
            ax.plot(updates, self.metrics['clip_fractions'], 'orange', alpha=0.6)
            ax.set_title('Clip Fraction', fontweight='bold')
            ax.set_xlabel('Update')
            ax.set_ylabel('Fraction')
            ax.grid(True, alpha=0.3)
        
        # 9. Explained Variance
        if len(self.metrics['explained_variances']) > 0:
            ax = axes[2, 2]
            ax.plot(updates, self.metrics['explained_variances'], 'cyan', alpha=0.6)
            ax.axhline(y=0.9, color='gray', linestyle='--', label='Good (0.9)')
            ax.set_title('Explained Variance', fontweight='bold')
            ax.set_xlabel('Update')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.save_dir, f'{self.phase_name}_training.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"[PLOT] Saved to {plot_path}")
        
        # Save metrics
        metrics_path = os.path.join(self.save_dir, f'{self.phase_name}_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print(f"[METRICS] Saved to {metrics_path}")
        
        plt.close(fig)

# =============================
# SAFE PHASE TRANSITION
# =============================
def safe_phase_transition(from_phase, to_phase):
    """Safely transition between phases"""
    print(f"\n[TRANSITION] From {from_phase} to {to_phase}")
    print("[TRANSITION] Cleaning up resources...")
    
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print(f"[TRANSITION] Waiting 10 seconds for CARLA to stabilize...")
    time.sleep(10)
    
    print("[TRANSITION] Ready for next phase\n")

# =============================
# TRAINING FUNCTION WITH BETTER ERROR HANDLING
# =============================
def train_phase_safe(phase_num, phase_name, mode, episodes, config, base_agent=None):
    """Train a single phase with enhanced safety"""
    
    print("\n" + "="*80)
    print(f"PHASE {phase_num}: {phase_name}")
    print("="*80 + "\n")
    
    save_dir = f"models/phase{phase_num}_{mode}"
    monitor = EnhancedTrainingMonitor(f"Phase{phase_num}_{phase_name}", save_dir)
    
    # Retry mechanism for environment creation
    max_retries = 3
    env = None
    
    for retry in range(max_retries):
        try:
            print(f"Creating environment (attempt {retry+1}/{max_retries})...")
            
            from carla_env import CarlaEnv
            
            spawn_traffic = (phase_num > 1)
            
            env = CarlaEnv(
                mode=mode if mode in ['normal', 'native'] else 'normal',
                max_episode_steps=config['max_steps'],
                spawn_traffic=spawn_traffic,
                training_phase=mode
            )
            
            print("✓ Environment created successfully")
            break
            
        except Exception as e:
            print(f"✗ Failed: {e}")
            if retry < max_retries - 1:
                print("Waiting 10 seconds before retry...")
                time.sleep(10)
            else:
                print("Failed to create environment after all retries")
                return None
    
    if env is None:
        return None
    
    # Create agent
    agent = PPO(
        state_dim=8,
        action_dim=3,
        **config['ppo_params']
    )
    
    # Load base model if provided
    if base_agent is not None:
        agent.policy.load_state_dict(base_agent.policy.state_dict())
        print(f"[INFO] Loaded weights from previous phase")
    
    # Create reward calculator
    reward_calc = RewardCalculator(phase=mode)
    
    # Training storage
    batch_states = []
    batch_actions = []
    batch_rewards = []
    batch_dones = []
    batch_log_probs = []
    batch_values = []
    
    try:
        for episode in range(episodes):
            # Reset with retry
            state = None
            for retry in range(3):
                try:
                    state = env.reset()
                    break
                except Exception as e:
                    print(f"Reset failed (attempt {retry+1}): {e}")
                    time.sleep(2)
            
            if state is None:
                print("Failed to reset environment, skipping episode")
                continue
            
            episode_reward = 0
            episode_length = 0
            ep_collisions = 0
            ep_stucks = 0
            speeds = []
            
            # FIX: Track if stuck/collision happened THIS episode
            stuck_happened_this_episode = False
            collision_happened_this_episode = False
            
            reward_calc = RewardCalculator(phase=mode)
            
            for step in range(config['max_steps']):
                # Select action
                action, log_prob, value = agent.select_action(state)
                
                # Action modifications for different phases
                if phase_num == 1 and episode < 200:
                    action[0] = min(action[0] + 0.3, 1.0)
                    action[2] = action[2] * 0.3
                elif phase_num == 2 and episode < 100:
                    action[2] = action[2] * 0.7
                
                # Step environment with error handling
                try:
                    next_state, env_reward, done, info = env.step(action)
                except Exception as e:
                    print(f"Step failed: {e}")
                    done = True
                    info = {'collision': True, 'stuck': False, 'speed': 0}
                    next_state = state
                    env_reward = -10
                
                # Calculate reward
                reward = reward_calc.calculate(info)
                
                # FIX: Only count FIRST stuck and collision in episode
                if info.get('stuck', False) and not stuck_happened_this_episode:
                    stuck_happened_this_episode = True
                    ep_stucks = 1  # Set to 1, not increment
                
                if info.get('collision', False) and not collision_happened_this_episode:
                    collision_happened_this_episode = True
                    ep_collisions = 1  # Set to 1, not increment
                
                # Store transition
                batch_states.append(state)
                batch_actions.append(action)
                batch_rewards.append(reward)
                batch_dones.append(done)
                batch_log_probs.append(log_prob)
                batch_values.append(value)
                
                state = next_state
                episode_reward += reward
                episode_length += 1
                speeds.append(info.get('speed', 0))
                
                # Update policy
                if len(batch_states) >= config['batch_size'] or done:
                    if len(batch_states) > 0:
                        metrics = agent.update(
                            batch_states, batch_actions, batch_rewards,
                            batch_dones, batch_log_probs, batch_values,
                            n_epochs=config.get('n_epochs', 4)
                        )
                        monitor.update(training_data=metrics)
                        
                        batch_states = []
                        batch_actions = []
                        batch_rewards = []
                        batch_dones = []
                        batch_log_probs = []
                        batch_values = []
                
                if done:
                    break
            
            # Update monitor with episode data
            monitor.update(episode_data={
                'reward': episode_reward,
                'length': episode_length,
                'collisions': ep_collisions,  # Now 0 or 1
                'stucks': ep_stucks,  # Now 0 or 1
                'avg_speed': np.mean(speeds) if speeds else 0
            })
            
            # Print progress
            if episode % 20 == 0:
                recent = monitor.metrics['episode_rewards'][-50:]
                avg_reward = np.mean(recent) if recent else 0
                print(f"Episode {episode}/{episodes} | "
                      f"Reward: {episode_reward:.2f} | "
                      f"Avg: {avg_reward:.2f} | "
                      f"Stuck this ep: {ep_stucks}")
            
            # Print summary periodically
            monitor.print_summary(episode)
            
            # Save checkpoint
            if episode % 100 == 0 and episode > 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_{episode}.pth")
                agent.save(checkpoint_path)
        
        # Save final model
        final_path = os.path.join(save_dir, "final_model.pth")
        agent.save(final_path)
        
        # Save plots and metrics
        monitor.save_plots()
        
        print(f"\n✓ Phase {phase_num} complete!")
        
    except Exception as e:
        print(f"[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Clean up
        try:
            env.close()
        except:
            pass
        
        # Force cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return agent

# =============================
# MAIN FUNCTION
# =============================
def main():
    print("\n" + "="*80)
    print("COMPLETE PPO TRAINING PIPELINE")
    print("="*80 + "\n")
    
    # Check if Phase 1 already exists
    phase1_exists = os.path.exists("models/phase1_basic/final_model.pth")
    
    if phase1_exists:
        response = input("Phase 1 model found. Skip Phase 1 training? (y/n): ")
        skip_phase1 = response.lower() == 'y'
    else:
        skip_phase1 = False
    
    # Phase 1: Basic Driving
    agent1 = None
    if not skip_phase1:
        phase1_config = {
            'max_steps': 300,
            'batch_size': 1024,
            'n_epochs': 4,
            'ppo_params': {
                'lr': 5e-4,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.02,
                'max_grad_norm': 0.5
            }
        }
        
        agent1 = train_phase_safe(
            phase_num=1,
            phase_name="BASIC_DRIVING",
            mode="basic",
            episodes=3000,
            config=phase1_config
        )
    else:
        # Load existing Phase 1 model
        agent1 = PPO(state_dim=8, action_dim=3)
        agent1.load("models/phase1_basic/final_model.pth")
        print("✓ Loaded existing Phase 1 model")
    
    if agent1 is None:
        print("[ABORT] Phase 1 failed or not available")
        return
    
    # Transition to Phase 2
    safe_phase_transition("Phase 1", "Phase 2")
    
    # Phase 2: Normal Driving
    phase2_config = {
        'max_steps': 500,
        'batch_size': 2048,
        'n_epochs': 4,
        'ppo_params': {
            'lr': 3e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'value_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5
        }
    }
    
    agent2 = train_phase_safe(
        phase_num=2,
        phase_name="NORMAL_DRIVING",
        mode="normal",
        episodes=1500,
        config=phase2_config,
        base_agent=agent1
    )
    
    if agent2:
        os.makedirs("models/phase2_normal", exist_ok=True)
        agent2.save("models/phase2_normal/model_latest.pth")
        print("✓ Saved normal agent for evaluation")
    
    # Transition to Phase 3
    safe_phase_transition("Phase 2", "Phase 3")
    
    # Phase 3: Native Driving
    phase3_config = {
        'max_steps': 500,
        'batch_size': 2048,
        'n_epochs': 4,
        'ppo_params': {
            'lr': 2e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.15,
            'value_coef': 0.5,
            'entropy_coef': 0.015,
            'max_grad_norm': 0.5
        }
    }
    
    base_for_3 = agent2 if agent2 else agent1
    
    agent3 = train_phase_safe(
        phase_num=3,
        phase_name="NATIVE_DRIVING",
        mode="native",
        episodes=1500,
        config=phase3_config,
        base_agent=base_for_3
    )
    
    if agent3:
        os.makedirs("models/phase3_native", exist_ok=True)
        agent3.save("models/phase3_native/model_latest.pth")
        print("✓ Saved native agent for evaluation")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("- models/phase1_basic/Phase1_BASIC_DRIVING_training.png")
    print("- models/phase2_normal/Phase2_NORMAL_DRIVING_training.png")
    print("- models/phase3_native/Phase3_NATIVE_DRIVING_training.png")
    print("- models/ppo_normal/model_latest.pth")
    print("- models/ppo_native/model_latest.pth")
    print("\nRun evaluate.py to compare performance")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()