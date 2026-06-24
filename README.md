# RL Environment Simulator

Custom RL grid-world environment with DQN and PPO agents for benchmarking.

## Setup
```bash
pip install -r requirements.txt
```

## Train & Benchmark
```bash
python train.py --episodes 300 --reward_mode dense --grid_size 8
```

### Reward Modes
- `sparse`: -0.01/step, +10 on goal
- `dense`: normalized distance-based reward
- `shaped`: potential-based shaping (GAE-friendly for PPO)

## Output
- `results/benchmark.png` — side-by-side reward & loss convergence plots
