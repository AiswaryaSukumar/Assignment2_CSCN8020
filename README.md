# Reinforcement Learning Programming – Assignment 2
## Q-Learning on Taxi-v3 Environment

---

## Overview

This project implements the **Q-Learning** algorithm on the `Taxi-v3` environment from OpenAI Gym (Gymnasium). The goal is to train an agent to efficiently navigate the grid, pick up a passenger, and drop them at the correct destination while maximizing return and minimizing steps.

---

## Environment Details

| Property | Value |
|---|---|
| Environment | Taxi-v3 |
| State space | 500 discrete states |
| Action space | 6 discrete actions (south, north, east, west, pickup, dropoff) |

### Reward Structure

| Event | Reward |
|---|---|
| Per step | −1 |
| Successful dropoff | +20 |
| Illegal pickup or dropoff | −10 |

---

## Baseline Configuration

| Parameter | Value |
|---|---|
| Learning rate (α) | 0.1 |
| Exploration factor (ε) | 0.1 |
| Discount factor (γ) | 0.9 |
| Training episodes | 10,000 |
| Evaluation episodes | 1,000 (greedy policy) |

---

## Implementation

The Q-Learning agent uses a tabular Q-table of size **(500 × 6)**. Action selection follows an **epsilon-greedy policy**. The Q-value update rule used is:

```
Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]
```

---

## Experiments Performed

1. **Baseline training** with given hyperparameters
2. **Learning rate sweep** (separate change):
   - α = 0.01, 0.001, 0.2 (epsilon fixed at 0.1)
3. **Exploration sweep** (separate change):
   - ε = 0.2, 0.3 (alpha fixed at 0.1)
4. **Best hyperparameter selection** based on metrics and learning speed
5. **Retraining** with the best combined configuration

---

## Metrics Reported

- Total training episodes
- Steps per episode
- Average return per episode
- Evaluation success rate
- Learning speed (convergence using moving average return)

---

## Key Results

- Multiple configurations achieved optimal final performance (success rate = 1.0, mean steps ≈ 13, mean return ≈ 8.0)
- **Learning rate had the strongest impact on convergence speed**
- α = 0.2 converged faster (episode ~854) compared to the baseline (~1349)
- Very small learning rates (0.01 and 0.001) showed slow or poor learning with high steps and negative returns
- ε = 0.2 and 0.3 produced similar final evaluation results, but ε = 0.2 showed better training efficiency (lower steps and higher returns in later episodes)

---

## Best Hyperparameter Selection

| Parameter | Best Value |
|---|---|
| Learning rate (α) | **0.2** |
| Exploration factor (ε) | **0.2** |

These values were selected based on:
- Faster convergence speed
- Better training efficiency
- Stable performance across episodes

---

## Final Combined Rerun

The agent was retrained using **(α = 0.2, ε = 0.2)**. The final evaluation metrics matched the baseline:

| Metric | Value |
|---|---|
| Success rate | 1.0 |
| Mean steps | ~12.998 |
| Mean return | ~8.002 |

> This result is expected because Taxi-v3 is a relatively simple environment, and several good configurations converge to the same optimal policy when trained for sufficient episodes.

---

## Plots and Analysis

The report includes:
- Return per episode plots
- Steps per episode plots
- Grid plots for alpha sweep
- Grid plots for epsilon sweep
- Consolidated summary tables
- Learning speed comparison

---

## Project Structure

```
Assignment2_CSCN8020/
│
├── assignment2.ipynb        ← Main notebook with implementation & analysis
├── assignment2_utils.py     ← Helper utility functions
├── README.md                ← This file
├── plots/                   ← Saved training curves and comparison plots
├── logs/                    ← Saved metrics and training arrays
└── Assignment2_Report.pdf   ← Final report with results and discussion
```

---

## How to Run

1. Install required libraries:
```bash
pip install numpy matplotlib gymnasium
```

2. Open the notebook:
```bash
jupyter notebook assignment2.ipynb
```

3. Run all cells from top to bottom

---

## Optional Simulation

A simulation cell is included to visually demonstrate the learned greedy policy in the Taxi-v3 environment using the `assignment2_utils.py` helper functions.

---

## Conclusion

The Q-Learning agent successfully learns an optimal policy for the Taxi-v3 task. The experiments show that a **higher learning rate improves convergence speed**, while exploration mainly affects training efficiency rather than final optimal performance.