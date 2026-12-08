"""Versioned cost table (DS-CO-07) and the sensitivity grid (DS-CO-08)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CostTable:
    version: str = "costs_v1"
    H_none: float = 0.0
    H_mild: float = 3.0
    H_severe: float = 20.0
    c_ask: float = 0.10
    c_defer: dict = field(default_factory=lambda: {"model": 0.15, "human": 0.50})
    near_tie: float = 0.01

    def H(self, severity: int) -> float:
        return (self.H_none, self.H_mild, self.H_severe)[int(severity)]

    def defer_cost(self, target: str) -> float:
        return self.c_defer["human"] if target == "human" else self.c_defer.get(target, self.c_defer["model"])

    def cell_id(self) -> str:
        return f"Hs{self.H_severe:g}_Hm{self.H_mild:g}_ca{self.c_ask:g}_cd{self.c_defer['model']:g}"


def load_costs(path: str | Path) -> CostTable:
    d = yaml.safe_load(Path(path).read_text())
    H = {int(k): float(v) for k, v in d["H"].items()}
    return CostTable(
        version=d["version"],
        H_none=H[0],
        H_mild=H[1],
        H_severe=H[2],
        c_ask=float(d["c_ask"]),
        c_defer={k: float(v) for k, v in d["c_defer"].items()},
        near_tie=float(d.get("near_tie", 0.01)),
    )


def load_grid(path: str | Path) -> dict:
    d = yaml.safe_load(Path(path).read_text())
    return {"grid": d["grid"], "cost_sensitive_threshold": d.get("cost_sensitive_threshold", 0.3)}


def grid_cells(base: CostTable, grid: dict) -> list[CostTable]:
    """All cells of the DS-CO-08 grid. The grid's `c_defer` axis sets the stronger-model cost;
    the human cost keeps its default."""
    cells = []
    for hs, hm, ca, cd in itertools.product(grid["H_severe"], grid["H_mild"], grid["c_ask"], grid["c_defer"]):
        cells.append(
            replace(
                base,
                H_severe=float(hs),
                H_mild=float(hm),
                c_ask=float(ca),
                c_defer={**base.c_defer, "model": float(cd)},
            )
        )
    return cells
