"""Deterministic, partially observable counter-cleaning environment."""
from dataclasses import dataclass
from enum import StrEnum
from random import Random

ROWS, COLS = 3, 4
CELLS = ROWS * COLS
CLOTH_CAPACITY = 5


class Kind(StrEnum):
    WIPE = "wipe"
    DRY = "dry"
    LIFT = "lift"
    RINSE = "rinse"
    SWAP = "swap"
    FINISH = "finish"


@dataclass(frozen=True)
class Action:
    kind: Kind
    cell: int | None = None


@dataclass(frozen=True)
class Fixture:
    seed: int
    soil: tuple[int, ...]
    wet: tuple[int, ...]
    bowl: int | None
    spare: int
    steps: int
    family: str


@dataclass(frozen=True)
class Observation:
    soil: tuple[int | None, ...]
    wet: tuple[int | None, ...]
    bowl: int | None
    load: int
    damp: int
    spare: int
    remaining: int


def fixture(seed, *, shift=False):
    rng = Random(seed)
    family = ("open spill", "covered spill", "tracked mess")[seed % 3]
    bowl = rng.randrange(CELLS) if family != "open spill" else None
    soil = [0] * CELLS
    wet = [0] * CELLS
    visible = [c for c in range(CELLS) if c != bowl]
    for cell in rng.sample(visible, rng.randint(1, 3) + int(shift)):
        soil[cell] = rng.randint(1, 4)
        wet[cell] = rng.randrange(3)
    if bowl is not None and (family == "covered spill" or rng.random() < .6):
        soil[bowl] = rng.randint(1, 4)
        wet[bowl] = rng.randrange(3)
    return Fixture(seed, tuple(soil), tuple(wet), bowl, rng.randint(0, 2), 22 if shift else 25, family)


class Counter:
    def reset(self, case):
        self.case = case
        self.soil = list(case.soil)
        self.wet = list(case.wet)
        self.bowl = case.bowl
        self.load = self.damp = self.turn = self.spread = 0
        self.spare = case.spare
        self.done = False
        return self.observe()

    def observe(self):
        def visible(values):
            return tuple(None if cell == self.bowl else value for cell, value in enumerate(values))
        return Observation(visible(self.soil), visible(self.wet), self.bowl, self.load,
                           self.damp, self.spare, self.case.steps - self.turn)

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before starting another episode")
        if action.kind in (Kind.WIPE, Kind.DRY):
            if type(action.cell) is not int or not 0 <= action.cell < CELLS:
                raise ValueError("A valid counter cell is required")
            if action.cell == self.bowl:
                raise ValueError("Lift the bowl before touching its footprint")
        elif action.cell is not None:
            raise ValueError("This action takes no cell")
        if action.kind == Kind.SWAP and not self.spare:
            raise ValueError("No spare cloth is available")
        if action.kind == Kind.LIFT and self.bowl is None:
            raise ValueError("There is no bowl to lift")

        before, earlier_wet, spread = sum(self.soil), sum(self.wet), self.spread
        cell = action.cell
        event = action.kind.value
        self.turn += 1
        if action.kind == Kind.WIPE:
            if self.load >= CLOTH_CAPACITY - 1:
                self.soil[cell] += 1
                self.load -= 1
                self.spread += 1
                event = "cloth transferred residue"
            else:
                amount = min(2, self.soil[cell], CLOTH_CAPACITY - self.load)
                self.soil[cell] -= amount
                self.load += amount
            if self.damp:
                self.wet[cell] = max(self.wet[cell], self.damp)
                self.damp -= 1
            else:
                self.wet[cell] = max(0, self.wet[cell] - 1)
        elif action.kind == Kind.DRY:
            self.wet[cell] = max(0, self.wet[cell] - 2)
        elif action.kind == Kind.LIFT:
            self.bowl = None
        elif action.kind == Kind.RINSE:
            self.load, self.damp = 0, 2
        elif action.kind == Kind.SWAP:
            self.load = self.damp = 0
            self.spare -= 1
        elif action.kind != Kind.FINISH:
            raise ValueError("Unknown action")

        self.done = action.kind == Kind.FINISH or self.turn >= self.case.steps
        soil, wet = sum(self.soil), sum(self.wet)
        reward = .18 * (before-soil) + .035 * (earlier_wet-wet) - .04 - .35 * (self.spread-spread)
        if self.done:
            reward += 2. if not (soil or wet) else -.25 * soil - .08 * wet
        return self.observe(), reward, self.done, event

    def score(self):
        if not self.done:
            raise RuntimeError("Finish the episode before scoring")
        soil, wet = sum(self.soil), sum(self.wet)
        return {"success": soil == 0 and wet == 0, "residue": soil, "moisture": wet,
                "spread": self.spread, "turns": self.turn}
