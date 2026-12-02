from dataclasses import asdict
import argparse
import json
from pathlib import Path
from statistics import mean

from .environment import Counter, fixture
from .policies import hygiene_rule, train, visible_only


def run(case, policy, with_trace=False):
    env = Counter()
    obs = env.reset(case)
    trace = []
    done = False
    while not done:
        action = policy(obs)
        obs, reward, done, event = env.step(action)
        if with_trace:
            trace.append({"action": asdict(action), "event": event, "reward": round(reward, 3),
                          "observation": asdict(obs)})
    return env.score(), trace


def report():
    seeds = (17, 29, 43)
    methods = [("visible_only", None, visible_only), ("hygiene_rule", None, hygiene_rule)]
    methods.extend(("tabular_rl", seed, train(seed)) for seed in seeds)
    details = []
    for shift, start, label in ((False, 10000, "held_out"), (True, 20000, "dense_spill")):
        for seed in range(start, start + 180):
            case = fixture(seed, shift=shift)
            for name, learner, policy in methods:
                row, _ = run(case, policy)
                details.append(dict(suite=label, seed=seed, family=case.family, policy=name,
                                    training_seed=learner, **row))
    summary = []
    for suite in ("held_out", "dense_spill"):
        for policy in ("visible_only", "hygiene_rule", "tabular_rl"):
            rows = [r for r in details if (r["suite"], r["policy"]) == (suite, policy)]
            summary.append(dict(suite=suite, policy=policy, episodes=len(rows),
                                **{metric: round(mean(r[metric] for r in rows), 4)
                                   for metric in ("success","residue","moisture","spread","turns")}))
    return {"training_seeds": seeds, "fixtures_per_suite": 180, "summary": summary, "records": details}


def main():
    parser = argparse.ArgumentParser(description="Evaluate or replay counter-cleaning policies")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.benchmark:
        result = report()
        print(json.dumps(result["summary"], indent=2))
    else:
        case = fixture(args.seed)
        score, trace = run(case, hygiene_rule, with_trace=True)
        result = {"fixture": asdict(case), "trace": trace, "score": score}
        for turn, row in enumerate(trace, 1):
            print(f"{turn:02d} {row['action']['kind']:6} {str(row['action']['cell']):>4} | {row['event']}")
        print(score)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
