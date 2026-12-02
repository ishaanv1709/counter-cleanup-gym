import unittest

from countergym.environment import Action, CELLS, Counter, Fixture, Kind, fixture
from countergym.policies import hygiene_rule, train, visible_only
from countergym.__main__ import run


def case(soil=(), wet=(), *, bowl=None, spare=1, steps=20):
    return Fixture(0, (*soil, *([0] * (CELLS-len(soil)))),
                   (*wet, *([0] * (CELLS-len(wet)))), bowl, spare, steps, "test")


class CounterTests(unittest.TestCase):
    def test_hidden_spill_is_not_reported_clean(self):
        env = Counter()
        self.assertIsNone(env.reset(case((3,), bowl=0)).soil[0])
        with self.assertRaises(ValueError):
            env.step(Action(Kind.WIPE, 0))
        _, _, done, _ = env.step(Action(Kind.FINISH))
        self.assertTrue(done)
        self.assertFalse(env.score()["success"])
        self.assertEqual(env.score()["residue"], 3)

    def test_lift_and_clean_hidden_surface(self):
        env = Counter()
        env.reset(case((2,), bowl=0))
        self.assertEqual(env.step(Action(Kind.LIFT))[0].soil[0], 2)
        env.step(Action(Kind.WIPE, 0))
        env.step(Action(Kind.FINISH))
        self.assertTrue(env.score()["success"])

    def test_saturated_cloth_contaminates_clean_tile(self):
        env = Counter()
        env.reset(case((2, 2)))
        env.step(Action(Kind.WIPE, 0))
        env.step(Action(Kind.WIPE, 1))
        obs, reward, _, event = env.step(Action(Kind.WIPE, 2))
        self.assertEqual((obs.soil[2], obs.load, event), (1, 3, "cloth transferred residue"))
        self.assertLess(reward, 0)
        env.step(Action(Kind.FINISH))
        self.assertEqual(env.score()["spread"], 1)

    def test_rinse_and_dry_have_distinct_effects(self):
        env = Counter()
        env.reset(case((2,)))
        env.step(Action(Kind.RINSE))
        obs, _, _, _ = env.step(Action(Kind.WIPE, 0))
        self.assertEqual((obs.soil[0], obs.wet[0]), (0, 2))
        env.step(Action(Kind.DRY, 0))
        env.step(Action(Kind.FINISH))
        self.assertTrue(env.score()["success"])

    def test_reproducible_policy(self):
        demo = [fixture(seed) for seed in (10000, 10001, 10002)]
        a, b = (train(17, episodes=350) for _ in (0, 1))
        self.assertEqual([run(c, a)[0] for c in demo], [run(c, b)[0] for c in demo])
        self.assertTrue(all(run(c, hygiene_rule)[0]["success"] for c in demo))
        self.assertFalse(run(demo[0], visible_only)[0]["success"])


if __name__ == "__main__":
    unittest.main()
