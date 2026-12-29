# Probe-Attacker Auditing and Action Masking for Reinforcement Learning-Based Decoy Deployment in Cyber Deception

Code, evaluation scripts, trained policy checkpoints, and raw per-episode evaluation results (JSONL) accompanying the paper:

> **Probe-Attacker Auditing and Action Masking for Reinforcement Learning-Based Decoy Deployment in Cyber Deception**  
> Zihan Hong, Kangkang Wei, Guolin Shao, Ruotian Xie, and Xin Hua

## Repository Structure

```
.
├── code/              # Core simulator fix, probe attackers, action masks, training & evaluation scripts
│   ├── sim_fixes.py           # One-line sweep-flag fix, action masks (removal, valid-removal, budget, leakage), location obs
│   ├── chan_redstrats.py      # Single-rule & composite probe attackers (late, name, fprint, fail3, late_name, BFS, oracle)
│   ├── eval_defense.py        # Paired-episode evaluation harness (200 seeds, 100 steps)
│   ├── train_pop.py           # PPO training with action masks, aligned reward, opponent population, and location obs
│   ├── make_fixed_copy.py     # Generates the one-line patched Cyberwheel copy (cw_fixed/)
│   ├── setup_aligned.py       # Sets up asset-aligned reward and large-network budget configs
│   ├── lead_time.py           # Early-warning lead-time analysis
│   ├── paired_diff.py         # Paired-difference 95% confidence intervals
│   └── ...                    # Table aggregation and diagnostic scripts
├── scripts/           # Batch shell scripts reproducing main tables and ablations
├── plotting/          # Figure generation scripts (Figures 1-4)
├── results/           # Raw per-episode evaluation logs (JSONL) supporting the paper
├── checkpoints/       # Trained PPO blue-agent checkpoints (.pt)
├── requirements.txt   # Pinned Python dependencies
└── LICENSE            # MIT License
```

## Setup

1. Clone Cyberwheel (MIT License) at commit `6e535b5` into `cyberwheel/`:
   ```bash
   git clone https://github.com/ORNL/cyberwheel.git
   cd cyberwheel && git checkout 6e535b5 && cd ..
   ```
2. Create a Python 3.10 virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Generate the patched simulator copy (`cw_fixed/`) and auxiliary configs:
   ```bash
   python code/make_fixed_copy.py
   python code/setup_aligned.py
   ```

## Running Experiments

Set `PYTHONPATH=cyberwheel` (or `cw_fixed`) and fix `PYTHONHASHSEED=0` for reproducible evaluation:

```bash
# Example: evaluate scripted & learned defenders on 15-host network
export PYTHONPATH=cyberwheel
export PYTHONHASHSEED=0
bash scripts/run_diag15.sh
bash scripts/run_full15.sh

# Example: train PPO with removal + budget masks on fixed simulator
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONPATH=cw_fixed \
  python code/train_pop.py --no-remove --cap-mask --seed 1
```

## License

Released under the MIT License. Cyberwheel is distributed separately by Oak Ridge National Laboratory under the MIT License.
