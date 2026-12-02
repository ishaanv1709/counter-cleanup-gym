# Counter Cleanup Gym
![Pixel-art robot cleaning a kitchen spill and lifting a bowl](docs/project-cover.png)

**Can an agent leave a kitchen counter truly clean and dry?**

The agent sees a tiled counter, a bowl, and the condition of its cleaning cloth. It has to find hidden residue, avoid spreading it, dry wet surfaces, and decide when the job is done. The verifier checks every tile, including the footprint under the bowl.

[Open the replay file locally](examples/replay.html) · [Benchmark records](examples/benchmark.json) · [Environment](countergym/environment.py)

## Run

Python 3.11 or newer. No third-party runtime dependencies.

```bash
python -m countergym --seed 10000 --out cleanup.json
python -m countergym --benchmark --out benchmark.json
python -m unittest discover -s tests -v
```

Open `examples/replay.html` in a browser to step through an actual rollout. The page runs locally without a server.

## Architecture

![Cleanup loop showing the counter sensors, cleaning actions, and final-state checks](docs/architecture.png)

## Environment contract

| Part | What happens |
| --- | --- |
| Observation | Visible tile residue and moisture, bowl position, cloth load and dampness, spare cloths, and remaining turns |
| Actions | Wipe or dry one tile, lift the bowl, rinse or replace the cloth, or finish |
| Transition | A loaded cloth can redeposit residue, and a recently rinsed cloth can leave moisture behind |
| Reward | Credit for removing dirt and moisture, a turn cost, a penalty for spreading residue, and a terminal bonus |
| Verifier | Success requires zero residue and zero moisture across the whole counter |

```python
from countergym.environment import Action, Counter, Kind, fixture

env = Counter()
observation = env.reset(fixture(10000))
observation, reward, done, event = env.step(Action(Kind.LIFT))
```

The policy receives the observation alone. A covered tile is represented by a missing value. It becomes visible after lifting the bowl.

## Measured experiments

Each benchmark suite has 180 held-out fixtures. The denser suite has extra spill tiles and a smaller turn budget. All methods receive the same fixtures. Q-learning trains for 4,500 episodes per seed, with three independent training seeds, and chooses between the same legal cleaning skills.

| Policy | Ordinary spills | Denser spills | Mean turns on denser spills |
| --- | ---: | ---: | ---: |
| Clean visible tiles | 47.2% | 45.0% | 8.71 |
| Hygiene rule | 100.0% | 100.0% | 10.13 |
| Tabular Q-learning | 100.0% | 92.4% | 11.18 |

The visible-only policy can leave a hidden spill while using fewer turns. The learned policy matches the rule on ordinary fixtures and leaves more residue or moisture on the denser suite. Tests also check whether a loaded cloth can contaminate a tile that started clean.

The simulator uses a discrete grid and simplified transfer rules. It exposes structured observations for an LLM or another controller. The recorded benchmark compares local policies.
