# Autonomous Vehicle Training with PPO in CARLA

A comprehensive reinforcement learning framework for training autonomous vehicles using Proximal Policy Optimization (PPO) in the CARLA simulator. This project demonstrates how vehicle behavior must be adapted to specific traffic environments through progressive curriculum learning.

## 📋 Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Training Pipeline](#training-pipeline)
- [Evaluation](#evaluation)
- [Results](#results)
- [Research Hypothesis](#research-hypothesis)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## 🎯 Overview

This project implements a three-phase curriculum learning approach to train autonomous vehicles in increasingly complex traffic scenarios using PPO (Proximal Policy Optimization). The main goal is to demonstrate that **context-specific training is crucial for autonomous vehicles** - agents trained in controlled environments struggle when deployed in chaotic, human-like traffic conditions.

## ✨ Key Features

- **Three-Phase Curriculum Learning**
  - Phase 1: Basic driving without traffic
  - Phase 2: Normal traffic with predictable behavior
  - Phase 3: Native (chaotic) traffic with aggressive human-like behavior

- **Advanced PPO Implementation**
  - Actor-Critic architecture with separate heads for throttle, steering, and brake
  - GAE (Generalized Advantage Estimation)
  - Gradient clipping and layer normalization
  - Comprehensive metrics tracking (KL divergence, entropy, explained variance)

- **Robust Environment Design**
  - Automatic collision detection and stuck state handling
  - Dynamic traffic spawning with configurable behavior
  - Comprehensive observation space (lateral distance, speed, nearby vehicles, etc.)

- **Detailed Evaluation Framework**
  - Single-agent evaluation in native environment
  - Comprehensive metrics (collision rate, speed, distance, stuck states)
  - Automatic visualization generation

## 📁 Project Structure
```
.
├── configs/              # Configuration files
├── logs/                # Training logs
├── models/              # Saved models
│   ├── phase1_basic/
│   ├── phase2_normal/
│   └── phase3_native/
├── results/             # Evaluation results and plots
├── src/                 # Source code (if organized)
├── carla_env.py        # CARLA environment wrapper
├── rl_train_complete.py # Complete training pipeline
├── evaluate.py         # Evaluation script
└── README.md           # This file
```

## 🔧 Requirements

### Software Requirements
- Python 3.7+
- CARLA Simulator 0.9.13+ ([Download](https://github.com/carla-simulator/carla/releases))
- CUDA-capable GPU (recommended)

### Python Dependencies
```bash
pip install torch torchvision numpy matplotlib carla
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

## 🚀 Installation

### 1. Install CARLA Simulator
```bash
# Download CARLA 0.9.13 or later
wget https://carla-releases.s3.eu-west-3.amazonaws.com/Linux/CARLA_0.9.13.tar.gz
tar -xzf CARLA_0.9.13.tar.gz
cd CARLA_0.9.13
```

### 2. Clone This Repository
```bash
git clone https://github.com/maaannngggg/Human-Like-Decision-Making-Autonomous-Driving.git
cd carla-ppo-training
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Start CARLA Server
```bash
# In CARLA directory
./CarlaUE4.sh -quality-level=Low -RenderOffScreen
```

## 💻 Usage

### Training

Train all three phases sequentially:
```bash
python rl_train_complete.py
```

The script will:
1. Train Phase 1 (Basic Driving) - 3000 episodes
2. Train Phase 2 (Normal Traffic) - 1500 episodes  
3. Train Phase 3 (Native Traffic) - 1500 episodes

**Skip completed phases**: If Phase 1 is already trained, the script will ask if you want to skip it.

### Evaluation

Evaluate a trained agent:
```bash
python evaluate.py
```

**Configuration** (in `evaluate.py`):
```python
# Change these parameters
NUM_EPISODES = 100              # Number of evaluation episodes
AGENT_TO_EVALUATE = 'native'    # 'normal' or 'native'
```

## 🎓 Training Pipeline

### Phase 1: Basic Driving (No Traffic)
**Goal**: Learn basic vehicle control and lane following

**Configuration**:
- Episodes: 3000
- Max Steps: 300
- Traffic: None
- Learning Rate: 5e-4
- Entropy Coefficient: 0.02 (high exploration)

**Rewards**:
- Forward speed: +3.0 (speed > 3 m/s)
- Progress: +15.0 × distance
- Lane keeping: +1.0 (lateral < 2m)
- Collision: -15.0

### Phase 2: Normal Traffic
**Goal**: Navigate with predictable traffic

**Configuration**:
- Episodes: 1500
- Max Steps: 500
- Traffic: 15 vehicles (predictable behavior)
- Learning Rate: 3e-4
- Collision Penalty: -50.0

**Traffic Behavior**:
- Speed variation: ±10%
- Lane changes: 5% probability
- Following distance: 3.0m

### Phase 3: Native (Chaotic) Traffic
**Goal**: Handle aggressive, human-like traffic

**Configuration**:
- Episodes: 1500
- Max Steps: 500
- Traffic: 25 vehicles (aggressive behavior)
- Learning Rate: 2e-4
- Clip Epsilon: 0.15

**Traffic Behavior**:
- Speed variation: -40% to +20%
- Ignores traffic lights: 20-40%
- Lane changes: 30% probability
- Following distance: 0.8-1.5m

## 📊 Evaluation

### Metrics Tracked

**Performance Metrics**:
- Average reward per episode
- Average speed (m/s)
- Average distance traveled (m)
- Episode length (steps)

**Safety Metrics**:
- Collision rate (%)
- Stuck detection rate (%)
- Average lateral distance from lane center (m)

**Action Statistics**:
- Throttle distribution
- Steering distribution
- Brake distribution

### Generated Outputs

After evaluation, you'll get:
1. **Console Output**: Detailed statistics and performance assessment
2. **Visualization**: 8-panel performance analysis plot
3. **JSON File**: Complete metrics for further analysis

Example output location:
```
results/
├── normal_agent_analysis.png
├── normal_agent_evaluation.json
├── native_agent_analysis.png
└── native_agent_evaluation.json
```

## 🔬 Research Hypothesis

**Hypothesis**: Autonomous vehicles must be trained for their specific deployment environment. An agent trained in controlled conditions will fail in chaotic environments.

**Expected Results**:
- **Normal Agent in Native Environment**: Higher collision rate, lower speed, more stuck states
- **Native Agent in Native Environment**: Better adaptation, fewer collisions, maintained speed

This demonstrates the importance of **context-specific training** and **human-like decision making** for AVs in urban environments.

## 🐛 Troubleshooting

### CARLA Connection Issues
```python
RuntimeError: time-out of 10000ms while waiting for the simulator
```
**Solution**: 
- Ensure CARLA server is running
- Check if port 2000 is available
- Try increasing timeout in `carla_env.py`

### High Collision Rate During Training
**Solution**:
- Reduce entropy coefficient for less exploration
- Increase collision penalty
- Add more episodes to Phase 1

### Agent Not Moving
**Solution**:
- Check reward structure (ensure forward movement is rewarded)
- Verify action space is not clipped too aggressively
- Review throttle/brake conflict resolution in evaluation

### CUDA Out of Memory
**Solution**:
```python
# Reduce batch size in training config
'batch_size': 1024  # Reduce from 2048
```

### Stuck Detection Too Sensitive
**Solution**: In `carla_env.py`, adjust thresholds:
```python
if avg_speed < 0.2 and recent_progress < 0.1:  # Make less sensitive
    # Increase these values
```

## 📈 Expected Training Time

With NVIDIA RTX 4060:
- Phase 1: ~2 hours
- Phase 2: ~1 hours
- Phase 3: ~1 hours
- **Total**: ~5 hours

## 🎨 Visualization Examples

Training progress plots include:
- Episode rewards over time
- Cumulative collisions and stucks
- Policy loss, value loss, entropy
- KL divergence (should stay near 0.01)
- Explained variance (target: 0.9)

## 📝 Citation

If you use this code in your research, please cite:
```bibtex
@misc{carla-ppo-training,
  author = {Prajna Manggala Putra Taslim},
  title = {Weak-Lane Discipline Human-like Decision Making for Autonomous Vehicles in CARLA},
  year = {2025},
  publisher = {GitHub},
  url = {hhttps://github.com/maaannngggg/Human-Like-Decision-Making-Autonomous-Driving/tree/main}
}
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- CARLA Simulator team for the excellent autonomous driving platform
- The reinforcement learning community
- Nanyang Technological University MA4890: Autonomous Driving

## 📧 Contact

For questions or issues, please:
- Open an issue on GitHub
- Email: PTASLIM001@e.ntu.edu.sg

---

**Note**: This is a research project demonstrating the importance of environment-specific training for autonomous vehicles. Not intended for real-world deployment.