# Applied Reinforcement Learning - Highway

A DQN learning project for the `highway-fast-v0` simulator, with custom reward shaping, saved checkpoints, episode logs, and qualitative playback evidence.

**Maturity:** Learning project

**Environment:** `highway-fast-v0`

**Algorithm:** DQN with Stable-Baselines3

## Objective

Explore the trade-off between speed, collision avoidance, following distance, and lane-change frequency in dense simulated highway traffic.

This repository demonstrates an experiment workflow. It does not establish real-world driving safety, autonomous-driving readiness, or superiority over other agents.

## Evidence in the repository

- training and evaluation source under `src/`;
- the training configuration in `runs/config.json`;
- episode-level reward logs in `runs/episode_rewards.jsonl`;
- half and full DQN checkpoints under `models/`;
- a reward-curve image;
- an evolution GIF assembled from untrained, half-trained, and full-checkpoint playback.

The GIF is qualitative evidence. It is not a controlled benchmark, and the current evaluation script reports returns for a small number of simulator episodes rather than a comparative safety study.

![Reward curve](assets/reward_curve.png)

## Experiment configuration

The committed configuration records:

- four lanes and dense simulated traffic;
- a 40-step episode duration;
- kinematics observations;
- the discrete meta-action space;
- 300,000 total training timesteps;
- a two-layer MLP policy network;
- fixed seed and DQN optimization settings.

See `runs/config.json` for the complete configuration and `src/rewards.py` for the implemented reward terms.

## Reward shaping

The wrapper combines the environment reward with explicit speed and lane terms, plus penalties for collisions, unsafe following distance, and lane changes.

```text
shaped reward =
    environment reward
  + speed term
  + lane term
  - collision penalty
  - unsafe-distance penalty
  - lane-change penalty
```

This shaping is a design choice for the simulator experiment. It does not prove that the resulting behavior is safe or optimal.

## Repository structure

```text
.
├── assets/                 # reward curve and qualitative evolution GIF
├── models/                 # committed DQN checkpoints
├── runs/                   # config and episode reward log
├── src/
│   ├── config.py
│   ├── rewards.py
│   ├── train.py
│   ├── evaluate.py
│   ├── play.py
│   └── plot_rewards.py
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the workflow

Train:

```bash
python -m src.train
```

Evaluate the committed full checkpoint:

```bash
python -m src.evaluate
```

Regenerate the reward plot:

```bash
python -m src.plot_rewards
```

Play or record the same simulator seed at different stages:

```bash
python -m src.play --seed 0 --record
python -m src.play --seed 0 --record --model models/dqn_half.zip
python -m src.play --seed 0 --record --model models/dqn_full.zip
```

## Validation performed for this documentation pass

- Python source compiled successfully with `compileall`.
- The committed image and checkpoint paths were verified.
- The evaluation entry point and model path were checked against the source.
- A fresh 300,000-step training run was not performed.
- Simulator evaluation is attempted separately and reported in the implementation log; dependency or display constraints are not treated as evidence of model quality.

## Known limitations

- No automated test suite is committed.
- The evaluation script uses a small default episode count and has no random-policy or alternative-agent baseline.
- The evolution GIF is manually assembled qualitative evidence.
- Reward shaping can optimize simulator-specific behavior and does not transfer automatically to real driving.
- The committed `runs/config.json` includes environment-specific provenance that should be normalized before using the repository as a polished pin.

## License status

No open-source license is declared. `highway-env`, Stable-Baselines3, Gymnasium, and other dependencies retain their own licenses.
