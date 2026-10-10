"""
engine.factors — loads reference factor CSVs into one injectable object.

- data/reference/emission_factors.csv   -> official DESNZ factors (verified=TRUE)
- data/reference/carbon_assumptions.csv -> documented team assumptions

carbon.py NEVER reads CSVs: every function takes a Factors object, so tests
inject exact known values and a corrected CSV can never break a test.

Run: python -m engine.factors        (prints a plain-English summary)
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from contracts.schema import FactorRef  # noqa: E402


@dataclass(frozen=True)
class EmRow:
    activity: str
    unit: str
    value: float
    source: str
    verified: bool


@dataclass(frozen=True)
class AsRow:
    key: str
    value: float
    unit: str
    source: str
    verified: bool


class Factors:
    def __init__(self, emissions: dict[str, EmRow], assumptions: dict[str, AsRow]):
        self.emissions = emissions
        self.assumptions = assumptions

    # ---------- constructors ----------
    @classmethod
    def load(cls, ref_dir: Path | str | None = None) -> "Factors":
        ref = Path(ref_dir) if ref_dir else C.REFERENCE_DIR
        emissions: dict[str, EmRow] = {}
        assumptions: dict[str, AsRow] = {}
        unverified: list[str] = []

        with open(ref / "emission_factors.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ok = r["verified"].strip().upper() == "TRUE"
                emissions[r["activity"]] = EmRow(
                    activity=r["activity"], unit=r["unit"],
                    value=float(r["kg_co2e_per_unit"]), source=r["source"], verified=ok,
                )
                if not ok:
                    unverified.append(r["activity"])

        with open(ref / "carbon_assumptions.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ok = r["verified"].strip().upper() == "TRUE"
                assumptions[r["key"]] = AsRow(
                    key=r["key"], value=float(r["value"]), unit=r["unit"],
                    source=r["source_or_rationale"], verified=ok,
                )
                if not ok:
                    unverified.append(r["key"])

        if unverified:
            print(f"WARNING (factors): {len(unverified)} row(s) still verified=FALSE: "
                  + ", ".join(unverified))
        return cls(emissions, assumptions)

    # ---------- accessors ----------
    def em(self, activity: str) -> float:
        """kg CO2e per unit for an official emission factor."""
        if activity not in self.emissions:
            raise KeyError(
                f"Emission factor '{activity}' not in emission_factors.csv. "
                f"Known: {sorted(self.emissions)}"
            )
        return self.emissions[activity].value

    def val(self, key: str) -> float:
        """Numeric value of a team assumption (carbon_assumptions.csv)."""
        if key not in self.assumptions:
            raise KeyError(
                f"Assumption '{key}' not in carbon_assumptions.csv. "
                f"Known: {sorted(self.assumptions)}"
            )
        return self.assumptions[key].value

    def ref(self, name: str) -> FactorRef:
        """FactorRef (contract object) for either an emission factor or an assumption."""
        if name in self.emissions:
            r = self.emissions[name]
            return FactorRef(activity=name, value=r.value, unit=r.unit, source=r.source)
        if name in self.assumptions:
            r = self.assumptions[name]
            return FactorRef(activity=name, value=r.value, unit=r.unit, source=r.source)
        raise KeyError(f"'{name}' is neither an emission factor nor an assumption.")

    def summary(self) -> str:
        lines = [f"Loaded {len(self.emissions)} emission factors, "
                 f"{len(self.assumptions)} assumptions."]
        for r in self.emissions.values():
            flag = "verified" if r.verified else "UNVERIFIED"
            lines.append(f"  [emission] {r.activity}: {r.value} kg CO2e/{r.unit} ({flag})")
        unv = [r.key for r in self.assumptions.values() if not r.verified]
        if unv:
            lines.append(f"  [assumptions] {len(unv)} documented team assumptions "
                         f"(verified=FALSE by design): {', '.join(unv)}")
        return "\n".join(lines)


def main() -> None:
    fs = Factors.load()
    print(fs.summary())


if __name__ == "__main__":
    main()
