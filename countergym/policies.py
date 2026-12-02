"""Reference policies and a seeded tabular controller over cleaning skills."""
from collections import defaultdict
from random import Random

from .environment import Action, Counter, Kind, fixture


def options(obs):
    soiled = [c for c, value in enumerate(obs.soil) if value]
    wet = [c for c, value in enumerate(obs.wet) if value]
    actions = {"finish": Action(Kind.FINISH)}
    if soiled:
        actions["wipe"] = Action(Kind.WIPE, max(soiled, key=lambda c: obs.soil[c]))
    if wet:
        actions["dry"] = Action(Kind.DRY, max(wet, key=lambda c: obs.wet[c]))
    if obs.bowl is not None:
        actions["lift"] = Action(Kind.LIFT)
    if obs.load or obs.damp:
        actions["rinse"] = Action(Kind.RINSE)
        if obs.spare:
            actions["swap"] = Action(Kind.SWAP)
    return actions


def visible_only(obs):
    choices = options(obs)
    if "wipe" in choices:
        return choices["rinse"] if obs.load >= 4 else choices["wipe"]
    return choices.get("dry", choices["finish"])


def hygiene_rule(obs):
    choices = options(obs)
    if "lift" in choices:
        return choices["lift"]
    if "wipe" in choices:
        if obs.load >= 4:
            return choices.get("swap", choices["rinse"])
        return choices["wipe"]
    return choices.get("dry", choices["finish"])


def state(obs):
    return (min(3, sum(v or 0 for v in obs.soil) // 2), any(obs.soil),
            any(obs.wet), obs.bowl is not None, obs.load >= 4, bool(obs.load), bool(obs.damp),
            bool(obs.spare), min(3, obs.remaining // 4))


def train(seed, episodes=4500):
    rng = Random(seed)
    table = defaultdict(dict)
    env = Counter()
    for episode in range(episodes):
        obs = env.reset(fixture(rng.randrange(2000)))
        done = False
        while not done:
            choices = options(obs)
            scores = table[state(obs)]
            exploration = max(.05, .65 * (1 - episode / episodes))
            key = rng.choice(list(choices)) if rng.random() < exploration else max(
                choices, key=lambda a: scores.get(a, 0))
            successor, reward, done, _ = env.step(choices[key])
            following = table[state(successor)]
            estimate = reward if done else reward + .96 * max(
                following.get(a, 0) for a in options(successor))
            scores[key] = scores.get(key, 0) + .18 * (estimate - scores.get(key, 0))
            obs = successor

    def policy(obs):
        choices = options(obs)
        scores = table.get(state(obs))
        scored = [key for key in choices if scores and key in scores]
        return choices[max(scored, key=scores.__getitem__)] if scored else hygiene_rule(obs)

    return policy
