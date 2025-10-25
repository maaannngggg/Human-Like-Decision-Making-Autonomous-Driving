"""
Single Agent Evaluation Script
- Tests one agent at a time in native environment
- Detailed metrics tracking
- Visual analysis of agent behavior
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime
from collections import defaultdict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# AGENT WRAPPER
# =============================
class EvaluationAgent:
    """Agent wrapper with action correction"""
    
    def __init__(self, model_path):
        """Load model from path"""
        self.model_path = model_path
        self.model_loaded = False
        
        # Import the PPO class
        from rl_train_complete import PPO
        
        # Create PPO agent
        self.agent = PPO(state_dim=8, action_dim=3)
        
        # Load model
        if os.path.exists(model_path):
            try:
                self.agent.load(model_path)
                self.agent.policy.eval()
                self.model_loaded = True
                print(f"✓ Loaded model: {model_path}")
                
                # Test the model
                self._test_model()
            except Exception as e:
                print(f"✗ Failed to load {model_path}: {e}")
                self.model_loaded = False
        else:
            print(f"✗ Model not found: {model_path}")
            self.model_loaded = False
    
    def _test_model(self):
        """Test if model produces reasonable outputs"""
        test_state = torch.randn(1, 8).to(device)
        with torch.no_grad():
            action_mean, value = self.agent.policy.forward(test_state)
            action = action_mean.cpu().numpy().flatten()
            print(f"  Test output - T:{action[0]:.3f}, S:{action[1]:.3f}, B:{action[2]:.3f}, V:{value.item():.1f}")
    
    def select_action(self, state, deterministic=False):
        """Select action with throttle/brake conflict fix"""
        if not self.model_loaded:
            # Default safe action if model not loaded
            return np.array([0.5, 0.0, 0.0])
        
        # Get action from model
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        with torch.no_grad():
            if deterministic:
                action_mean, value = self.agent.policy.forward(state_tensor)
                action = action_mean.cpu().numpy().flatten()
            else:
                action, _, _ = self.agent.policy.act(state_tensor, deterministic=False)
                action = action.cpu().numpy().flatten()
        
        # Extract components
        throttle = float(action[0])
        steer = float(action[1])
        brake = float(action[2])
        
        # FIX: Resolve throttle/brake conflict
        if throttle > 0.4 and brake > 0.4:
            # Both high - choose dominant one
            if throttle > brake:
                brake = 0.0
            else:
                throttle = 0.0
        elif throttle > 0.3:
            # Clear throttle intent
            brake = min(brake * 0.3, 0.1)
        elif brake > 0.3:
            # Clear brake intent
            throttle = min(throttle * 0.3, 0.1)
        
        # Clamp final values
        throttle = np.clip(throttle, 0, 1)
        steer = np.clip(steer, -1, 1)
        brake = np.clip(brake, 0, 1)
        
        return np.array([throttle, steer, brake])

# =============================
# EVALUATION FUNCTION
# =============================
def evaluate_agent(agent, agent_name, num_episodes=100, max_steps=500, trained_phase='native'):
    """
    Evaluate single agent in native environment
    
    Args:
        agent: The agent to evaluate
        agent_name: Name for logging
        num_episodes: Number of episodes to evaluate
        max_steps: Max steps per episode
        trained_phase: Which phase the agent was trained in (for reward calculation)
    """
    
    print(f"\n{'='*70}")
    print(f"Evaluating: {agent_name}")
    print(f"Environment: Native (chaotic traffic)")
    print(f"Trained in: {trained_phase} phase")
    print(f"Episodes: {num_episodes}")
    print(f"Max Steps: {max_steps}")
    print(f"{'='*70}")
    
    # Import environment
    from carla_env import CarlaEnv
    
    # Metrics storage
    episode_rewards = []
    episode_lengths = []
    episode_speeds = []
    episode_distances = []
    episode_collisions = []
    episode_stuck_detections = []
    episode_stuck_steps = []
    episode_lateral_dists = []
    
    # Action statistics
    all_throttles = []
    all_steers = []
    all_brakes = []
    
    # Create environment - ALWAYS NATIVE
    env = CarlaEnv(
        mode='native',                    # Native traffic behavior
        training_phase=trained_phase,     # Use agent's training phase for rewards
        max_episode_steps=max_steps,
        spawn_traffic=True,
        frame_skip=1,
        sync_delta_seconds=0.1
    )
    
    try:
        for ep in range(num_episodes):
            state = env.reset()
            
            episode_reward = 0
            speeds = []
            lateral_dists = []
            stuck_detection_count = 0
            stuck_state_steps = 0
            collision_happened = False
            steps_taken = 0
            
            throttles = []
            steers = []
            brakes = []
            
            for step in range(max_steps):
                # Get action from agent
                action = agent.select_action(state, deterministic=False)
                
                # Track actions
                throttles.append(action[0])
                steers.append(action[1])
                brakes.append(action[2])
                
                # Execute action
                next_state, reward, done, info = env.step(action)
                
                # Collect metrics
                episode_reward += reward
                speeds.append(info.get('speed', 0))
                lateral_dists.append(info.get('lateral_dist', 0))
                steps_taken += 1
                
                # Track stuck states
                if info.get('stuck', False):  # First detection
                    stuck_detection_count += 1
                
                if info.get('is_stuck', False):  # Continuous state
                    stuck_state_steps += 1
                
                if info.get('collision', False):
                    collision_happened = True
                
                state = next_state
                
                if done:
                    break
            
            # Calculate episode statistics
            avg_speed = np.mean(speeds) if speeds else 0
            max_speed = np.max(speeds) if speeds else 0
            avg_lateral = np.mean(lateral_dists) if lateral_dists else 0
            distance = info.get('distance_traveled', 0)
            
            # Store episode metrics
            episode_rewards.append(episode_reward)
            episode_lengths.append(steps_taken)
            episode_speeds.append(avg_speed)
            episode_distances.append(distance)
            episode_collisions.append(1 if collision_happened else 0)
            episode_stuck_detections.append(stuck_detection_count)
            episode_stuck_steps.append(stuck_state_steps)
            episode_lateral_dists.append(avg_lateral)
            
            # Store action statistics
            all_throttles.extend(throttles)
            all_steers.extend(steers)
            all_brakes.extend(brakes)
            
            # Enhanced status message
            if collision_happened:
                status = f"COLLISION@{steps_taken}"
            elif stuck_state_steps > 50:
                status = f"STUCK({stuck_state_steps})"
            else:
                status = "COMPLETE"
            
            # Print progress (every 10 episodes or first 5)
            if (ep + 1) % 10 == 0 or ep < 5:
                print(f"Ep {ep+1:3d}/{num_episodes} | "
                      f"R: {episode_reward:7.1f} | "
                      f"Spd: {avg_speed:4.1f}m/s | "
                      f"Dist: {distance:6.1f}m | "
                      f"Steps: {steps_taken:3d} | "
                      f"Lat: {avg_lateral:4.2f}m | "
                      f"[{status}]")
    
    except Exception as e:
        print(f"\n✗ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        env.close()
    
    # Calculate comprehensive statistics
    summary = {
        # Basic metrics
        'num_episodes': len(episode_rewards),
        'avg_reward': np.mean(episode_rewards) if episode_rewards else 0,
        'std_reward': np.std(episode_rewards) if episode_rewards else 0,
        'min_reward': np.min(episode_rewards) if episode_rewards else 0,
        'max_reward': np.max(episode_rewards) if episode_rewards else 0,
        
        # Performance metrics
        'avg_speed': np.mean(episode_speeds) if episode_speeds else 0,
        'max_speed': np.max(episode_speeds) if episode_speeds else 0,
        'avg_distance': np.mean(episode_distances) if episode_distances else 0,
        'max_distance': np.max(episode_distances) if episode_distances else 0,
        'avg_episode_length': np.mean(episode_lengths) if episode_lengths else 0,
        
        # Safety metrics
        'collision_rate': np.mean(episode_collisions) * 100 if episode_collisions else 0,
        'collision_count': sum(episode_collisions),
        'stuck_detection_rate': np.mean([1 if s > 0 else 0 for s in episode_stuck_detections]) * 100,
        'avg_stuck_steps': np.mean(episode_stuck_steps) if episode_stuck_steps else 0,
        'avg_lateral_dist': np.mean(episode_lateral_dists) if episode_lateral_dists else 0,
        
        # Action statistics
        'avg_throttle': np.mean(all_throttles) if all_throttles else 0,
        'avg_steer': np.mean(np.abs(all_steers)) if all_steers else 0,
        'avg_brake': np.mean(all_brakes) if all_brakes else 0,
        
        # Raw data for plotting
        'episodes': episode_rewards,
        'speeds': episode_speeds,
        'distances': episode_distances,
        'collisions': episode_collisions,
        'stuck_steps': episode_stuck_steps,
        'lengths': episode_lengths,
        'throttles': all_throttles,
        'steers': all_steers,
        'brakes': all_brakes
    }
    
    return summary

# =============================
# VISUALIZATION
# =============================
def plot_agent_analysis(summary, agent_name, save_dir="results"):
    """Create comprehensive visualization of agent performance"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    fig.suptitle(f'{agent_name} - Performance Analysis (Native Environment)', 
                 fontsize=16, fontweight='bold')
    
    # Color scheme
    reward_color = '#2E86AB'
    speed_color = '#F18F01'
    collision_color = '#C73E1D'
    stuck_color = '#6A4C93'
    
    # 1. Episode Rewards
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(summary['episodes'], color=reward_color, alpha=0.6, linewidth=1)
    ax1.axhline(summary['avg_reward'], color=reward_color, linestyle='--', 
                linewidth=2, label=f'Mean: {summary["avg_reward"]:.1f}')
    ax1.set_title('Episode Rewards', fontweight='bold')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Speed per Episode
    ax2 = fig.add_subplot(gs[0, 2:])
    ax2.plot(summary['speeds'], color=speed_color, alpha=0.6, linewidth=1)
    ax2.axhline(summary['avg_speed'], color=speed_color, linestyle='--',
                linewidth=2, label=f'Mean: {summary["avg_speed"]:.2f} m/s')
    ax2.set_title('Average Speed per Episode', fontweight='bold')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Speed (m/s)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Distance per Episode
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.plot(summary['distances'], color='#06A77D', alpha=0.6, linewidth=1)
    ax3.axhline(summary['avg_distance'], color='#06A77D', linestyle='--',
                linewidth=2, label=f'Mean: {summary["avg_distance"]:.1f} m')
    ax3.set_title('Distance Traveled per Episode', fontweight='bold')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Distance (m)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Episode Length
    ax4 = fig.add_subplot(gs[1, 2:])
    ax4.plot(summary['lengths'], color='#9D4EDD', alpha=0.6, linewidth=1)
    ax4.axhline(summary['avg_episode_length'], color='#9D4EDD', linestyle='--',
                linewidth=2, label=f'Mean: {summary["avg_episode_length"]:.1f}')
    ax4.set_title('Episode Length (Steps)', fontweight='bold')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Steps')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Action Distribution - Throttle
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.hist(summary['throttles'], bins=50, color=reward_color, alpha=0.7, edgecolor='black')
    ax5.axvline(summary['avg_throttle'], color='red', linestyle='--', linewidth=2,
                label=f'Mean: {summary["avg_throttle"]:.2f}')
    ax5.set_title('Throttle Distribution', fontweight='bold')
    ax5.set_xlabel('Throttle')
    ax5.set_ylabel('Frequency')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Action Distribution - Steering
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.hist(summary['steers'], bins=50, color=speed_color, alpha=0.7, edgecolor='black')
    ax6.axvline(0, color='black', linestyle='-', linewidth=1)
    ax6.set_title('Steering Distribution', fontweight='bold')
    ax6.set_xlabel('Steering')
    ax6.set_ylabel('Frequency')
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. Action Distribution - Brake
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.hist(summary['brakes'], bins=50, color=collision_color, alpha=0.7, edgecolor='black')
    ax7.axvline(summary['avg_brake'], color='red', linestyle='--', linewidth=2,
                label=f'Mean: {summary["avg_brake"]:.2f}')
    ax7.set_title('Brake Distribution', fontweight='bold')
    ax7.set_xlabel('Brake')
    ax7.set_ylabel('Frequency')
    ax7.legend()
    ax7.grid(True, alpha=0.3, axis='y')
    
    # 8. Summary Statistics Table
    ax8 = fig.add_subplot(gs[2, 3])
    ax8.axis('tight')
    ax8.axis('off')
    
    table_data = [
        ['Metric', 'Value'],
        ['Avg Reward', f'{summary["avg_reward"]:.1f}'],
        ['Avg Speed', f'{summary["avg_speed"]:.2f} m/s'],
        ['Avg Distance', f'{summary["avg_distance"]:.1f} m'],
        ['Collision Rate', f'{summary["collision_rate"]:.1f}%'],
        ['Stuck Rate', f'{summary["stuck_detection_rate"]:.1f}%'],
        ['Avg Lateral Dist', f'{summary["avg_lateral_dist"]:.2f} m'],
        ['Avg Episode Len', f'{summary["avg_episode_length"]:.0f}'],
    ]
    
    table = ax8.table(cellText=table_data, cellLoc='left', loc='center',
                     colWidths=[0.6, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    table[(0, 0)].set_facecolor('#cccccc')
    table[(0, 1)].set_facecolor('#cccccc')
    table[(0, 0)].set_text_props(weight='bold')
    table[(0, 1)].set_text_props(weight='bold')
    
    ax8.set_title('Summary Statistics', fontweight='bold', pad=20)
    
    # Save plot
    plot_path = os.path.join(save_dir, f'{agent_name.lower().replace(" ", "_")}_analysis.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n[PLOT] Saved to {plot_path}")
    plt.close()

# =============================
# MAIN EVALUATION
# =============================
def main():
    """Main evaluation function - single agent"""
    
    print("\n" + "="*80)
    print("SINGLE AGENT EVALUATION - NATIVE ENVIRONMENT")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")
    
    # ===== CONFIGURATION =====
    # Change these parameters as needed
    NUM_EPISODES = 1000
    MAX_STEPS = 500
    
    # Specify which agent to evaluate
    # Options: 'normal' or 'native'
    AGENT_TO_EVALUATE = 'normal'  
    
    # Model paths
    agent_configs = {
        'normal': {
            'name': 'Normal Agent',
            'path': 'models/phase2_normal/model_latest.pth',
            'trained_phase': 'normal'
        },
        'native': {
            'name': 'Native Agent',
            'path': 'models/phase3_native/model_latest.pth',
            'trained_phase': 'native'
        }
    }
    
    # Get selected agent config
    if AGENT_TO_EVALUATE not in agent_configs:
        print(f"[ERROR] Invalid agent selection: {AGENT_TO_EVALUATE}")
        print(f"Available options: {list(agent_configs.keys())}")
        return
    
    config = agent_configs[AGENT_TO_EVALUATE]
    agent_name = config['name']
    model_path = config['path']
    trained_phase = config['trained_phase']
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("Please ensure the model is trained and saved at the correct path")
        return
    
    print(f"Agent: {agent_name}")
    print(f"Model Path: {model_path}")
    print(f"Trained Phase: {trained_phase}")
    print(f"Evaluation Episodes: {NUM_EPISODES}")
    print(f"Environment: Native (chaotic traffic)")
    
    # Load agent
    print(f"\n{'='*70}")
    print("Loading Agent...")
    print('='*70)
    
    agent = EvaluationAgent(model_path)
    
    if not agent.model_loaded:
        print(f"[ERROR] Failed to load agent")
        return
    
    # Evaluate agent
    summary = evaluate_agent(
        agent=agent,
        agent_name=agent_name,
        num_episodes=NUM_EPISODES,
        max_steps=MAX_STEPS,
        trained_phase=trained_phase
    )
    
    # Print detailed summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    
    print(f"\n{agent_name} Performance:")
    print(f"{'='*70}")
    
    print(f"\nReward Statistics:")
    print(f"  Average Reward:        {summary['avg_reward']:8.2f} ± {summary['std_reward']:.2f}")
    print(f"  Min Reward:            {summary['min_reward']:8.2f}")
    print(f"  Max Reward:            {summary['max_reward']:8.2f}")
    
    print(f"\nPerformance Metrics:")
    print(f"  Average Speed:         {summary['avg_speed']:8.2f} m/s")
    print(f"  Max Speed:             {summary['max_speed']:8.2f} m/s")
    print(f"  Average Distance:      {summary['avg_distance']:8.2f} m")
    print(f"  Max Distance:          {summary['max_distance']:8.2f} m")
    print(f"  Average Episode Length:{summary['avg_episode_length']:8.0f} steps")
    
    print(f"\nSafety Metrics:")
    print(f"  Collision Rate:        {summary['collision_rate']:8.1f}%")
    print(f"  Total Collisions:      {summary['collision_count']:8d}/{summary['num_episodes']}")
    print(f"  Stuck Detection Rate:  {summary['stuck_detection_rate']:8.1f}%")
    print(f"  Avg Stuck Steps:       {summary['avg_stuck_steps']:8.1f}")
    print(f"  Avg Lateral Distance:  {summary['avg_lateral_dist']:8.2f} m")
    
    print(f"\nAction Statistics:")
    print(f"  Average Throttle:      {summary['avg_throttle']:8.2f}")
    print(f"  Average |Steering|:    {summary['avg_steer']:8.2f}")
    print(f"  Average Brake:         {summary['avg_brake']:8.2f}")
    
    # Generate visualization
    print("\nGenerating performance visualization...")
    plot_agent_analysis(summary, agent_name)
    
    # Save results to JSON
    results_path = f"results/{agent_name.lower().replace(' ', '_')}_evaluation.json"
    save_summary = {k: v for k, v in summary.items() 
                   if k not in ['episodes', 'speeds', 'distances', 'collisions', 
                               'stuck_steps', 'lengths', 'throttles', 'steers', 'brakes']}
    with open(results_path, 'w') as f:
        json.dump(save_summary, f, indent=4)
    print(f"[SAVE] Results saved to {results_path}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80 + "\n")
    
    # Performance assessment
    print("Performance Assessment:")
    if summary['collision_rate'] < 10:
        print("  ✓ Excellent safety performance (< 10% collisions)")
    elif summary['collision_rate'] < 30:
        print("  ○ Moderate safety performance (10-30% collisions)")
    else:
        print("  ✗ Poor safety performance (> 30% collisions)")
    
    if summary['avg_speed'] > 5:
        print("  ✓ Good driving speed (> 5 m/s)")
    elif summary['avg_speed'] > 2:
        print("  ○ Moderate driving speed (2-5 m/s)")
    else:
        print("  ✗ Low driving speed (< 2 m/s)")
    
    if summary['avg_distance'] > 200:
        print("  ✓ Good progress (> 200m average)")
    elif summary['avg_distance'] > 100:
        print("  ○ Moderate progress (100-200m average)")
    else:
        print("  ✗ Limited progress (< 100m average)")

if __name__ == "__main__":
    # Create results directory
    os.makedirs("results", exist_ok=True)
    main()