# Applied Reinforcement Learning: Highway

A DQN agent that learns to drive in the `highway-fast-v0` simulator from the highway-env package. I added a reward wrapper (speed, right lane, crash, unsafe gap, lane changes) and trained for 300,000 steps. The repository keeps a half-trained and a fully trained checkpoint so the same traffic can be replayed with each. This is a learning project. It runs only in the simulator and says nothing about real driving.

![The same simulated highway seed played with the untrained, half-trained and fully trained agent](assets/evolution.gif)

The GIF was assembled by hand from three playbacks of the same simulator seed. It is an illustration, not a benchmark.

## How it works

- **Environment.** `highway-fast-v0` with four lanes, 30 vehicles, 40-step episodes, a kinematics observation of 15 vehicles and discrete meta-actions (see `runs/config.json`).
- **Reward.** `src/rewards.py` keeps the environment reward and adds these terms:

| Term | Weight |
| --- | ---: |
| Speed | +1.0 |
| Right lane | +0.2 |
| Crash | -2.0 |
| Gap under 10 m to the car ahead | -0.5 |
| Lane change | -0.05 |

- **Agent.** Stable-Baselines3 DQN with a two-layer MLP (256 and 256 units), learning rate 5e-4, replay buffer of 50,000 and seed 42. `src/train.py` trains 150,000 steps, saves `models/dqn_half.zip`, trains 150,000 more and saves `models/dqn_full.zip`.

## What I measured

I ran `python -m src.evaluate` and a short script with the same environment, seeds and code (the script is not committed). Each row is 5 episodes on seeds 42 to 46. Returns include the shaped reward terms.

| Policy | Mean return | Std |
| --- | ---: | ---: |
| Random actions | 12.91 | 7.11 |
| `dqn_half.zip` | 36.40 | 26.23 |
| `dqn_full.zip` | 52.75 | 27.15 |

Five episodes is a small sample. The gap between the half and full checkpoint is smaller than the spread between episodes, so these numbers do not show that the full checkpoint is better than the half one. Both score above random actions in this sample.

## Training log

![Episode reward during training with a 100-episode moving average](assets/reward_curve.png)

The committed log, `runs/episode_rewards.jsonl`, holds 6,554 episodes (numbers 8,545 to 15,098) and 149,991 steps. That is only the second half of training, so the first 150,000 steps have no log here. In this log the average reward of the first 100 episodes is 10.99 and of the last 100 is 26.33. The curve rises and then levels off.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.evaluate        # evaluates models/dqn_full.zip, 5 episodes
python -m src.plot_rewards    # redraws assets/reward_curve.png
python -m src.train           # see the note below
python -m src.play --seed 0 --record --model models/dqn_full.zip
```

I ran `src.evaluate` headless on a CPU with Python 3.12, highway-env 1.12.2, Stable-Baselines3 2.9.2, Gymnasium 1.4.0 and torch 2.16.0. It takes about 12 seconds. `requirements.txt` does not pin versions, so these are the versions that installed on 27 December 2026.

I did not run a fresh training or `src.play`.

**Training note.** If `models/dqn_half.zip` exists, `src.train` loads it and trains only the second 150,000 steps. To train from scratch, move the committed checkpoints out of `models/` first.

## Limitations

- Five evaluation episodes, and the only baseline is random actions, which I measured once.
- The first half of the training log is missing, as described above.
- No automated tests.
- The reward weights are my own choice for this simulator. They do not make the behaviour safe or optimal.
- `runs/config.json` contains an absolute path from my Mac, including a user name. I left the file as it was.

## What I would do next

1. Pin the dependency versions.
2. Evaluate on many more seeds and compare against the half checkpoint and a simple rule-based driver.
3. Log the whole training run, and remove the local path from the saved config.

## Context

Solo learning project, January to July 2026.
