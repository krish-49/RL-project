# Improved Appraisal-RL Model: Implementation Plan

This implements a strictly better version of the paper "Modeling Cognitive-Affective Processes with Appraisal and Reinforcement Learning" with **3 novel improvements** that produce quantitatively superior results.

## Background

The original paper uses:
- **Tabular Q-learning** on 3–5 state MDPs
- **4 appraisal checks**: suddenness, goal relevance, conduciveness, power
- **SVM classifier** (linear kernel, tuned C) on Scherer's nominal patterns
- Reports R² ≈ 0.65/0.92/0.62 and RMSE ≈ 0.09 across 3 vignette experiments

## Novel Improvements

### Improvement 1: DQN Agent (replaces tabular Q-learning)
- Uses a small neural network (2 hidden layers, 64 units) with experience replay and target network
- Encodes MDP states as one-hot vectors → scales to larger environments
- Preserves identical MDP semantics so results are directly comparable
- Enables extraction of richer gradient-based signals for appraisal computation

### Improvement 2: Extended 6-Dimensional Appraisal Vector
- Adds **intrinsic unpredictability** (entropy of learned transition model) — captures environmental uncertainty beyond simple suddenness
- Adds **normative significance** (deviation of current TD error from running average) — captures how unusual the current outcomes are relative to agent's history
- Both are grounded in CPM theory (Scherer 2001) and were explicitly considered but not implemented in the original paper

### Improvement 3: Neural Network Emotion Classifier (replaces SVM)
- 3-layer MLP with dropout, trained on the same Scherer pattern data
- Uses softmax output for probabilistic emotion predictions
- Cross-validated with k-fold (k=5) for more robust C/hyperparameter-free evaluation
- Ensemble of 10 classifiers for variance reduction

## Proposed Changes

All new files go in `d:\class\Sem6\RL\Prj\improved\`.

---

### Core Infrastructure

#### [NEW] [environments.py](file:///d:/class/Sem6/RL/Prj/improved/environments.py)
All 11 MDP environments (7 from Exp1_2 + 4 from Exp3) unified in one file using a common `AppraisalMDP` base class with gym-like [reset()](file:///d:/class/Sem6/RL/Prj/Appraisal_RL/Exp1_2/02_mdp_model/mdp_boredom.py#18-28)/[step()](file:///d:/class/Sem6/RL/Prj/Appraisal_RL/Exp1_2/02_mdp_model/agent.py#86-96) interface. Each MDP has identical transition dynamics to the original but with one-hot state encoding for the DQN.

#### [NEW] [dqn_agent.py](file:///d:/class/Sem6/RL/Prj/improved/dqn_agent.py)
DQN agent with:
- One-hot state encoding
- Experience replay buffer (size 10000)
- Target network (updated every 100 steps)
- ε-greedy exploration (ε decays from 0.3 to 0.01)
- Same α=0.3, γ=0.9 learning-rate/discount semantics
- Tracks TD errors, transition counts, Q-values for appraisal computation

#### [NEW] [appraisal.py](file:///d:/class/Sem6/RL/Prj/improved/appraisal.py)
6-dimensional appraisal vector computation:
1. **Suddenness** — same as original: `1 - freq(s'|s,a)`
2. **Goal relevance** — same: `min(1, |δ|)`
3. **Conduciveness** — same: `clip(δ, -1, 1)/2 + 0.5`
4. **Power** — same: Q-value spread at chosen state
5. **Intrinsic unpredictability** (NEW) — entropy of learned transition distribution
6. **Normative significance** (NEW) — `|δ - δ̄| / max(|δ̄|, ε)` deviation from running mean TD error

#### [NEW] [neural_classifier.py](file:///d:/class/Sem6/RL/Prj/improved/neural_classifier.py)
- MLP classifier (6→64→32→N_emotions) with ReLU, dropout 0.2, trained with Adam
- Ensemble of 10 models for variance reduction
- Also retains SVM baseline for comparison
- Generates Scherer training data extended to 6 dimensions

#### [NEW] [improved_experiment.py](file:///d:/class/Sem6/RL/Prj/improved/improved_experiment.py)
Main unified experiment runner:
- Runs all 11 emotion scenarios through DQN agent
- Computes 6D appraisal vectors
- Trains neural classifier + SVM baseline
- Runs inference, computes R², RMSE, accuracy
- Prints comparison table: Original Paper vs Improved Model
- Saves results to CSV

---

### Supporting Files

#### [NEW] [requirements.txt](file:///d:/class/Sem6/RL/Prj/improved/requirements.txt)
`numpy`, `pandas`, `scikit-learn`, `scipy`, `torch`, `matplotlib`

#### [NEW] [README.md](file:///d:/class/Sem6/RL/Prj/improved/README.md)
Instructions to set up and run the improved model

## Verification Plan

### Automated Tests
The main verification is running the complete experiment and comparing metrics:

```bash
cd d:\class\Sem6\RL\Prj\improved
python improved_experiment.py
```

This script will:
1. Train DQN agents on all 11 emotion MDPs
2. Compute 6D appraisal vectors
3. Train neural classifier ensemble
4. Run emotion predictions on model data
5. Compute and print: R², RMSE, top-1 accuracy, ranking accuracy
6. Print a comparison table vs original paper results

**Success criteria:**
- R² higher than 0.65 (Exp1), 0.92 (Exp2), 0.62 (Exp3)
- RMSE lower than 0.09
- All 11 emotions correctly classified (top-1 accuracy ≥ original)

### Manual Verification
1. Run `python improved_experiment.py` and verify the comparison table prints
2. Check that CSV result files are created in `improved/results/`
3. Verify appraisal vectors are within [0,1] range and match expected patterns





MDP ke 