"""
Synthetic data generator - Green Customer Insights Platform.

HOW IT WORKS (this is the story we tell the judges)
---------------------------------------------------
1. Every customer gets 4 HIDDEN traits (never shown to models):
     car_dependence, eco_mindedness, wealth, digital_savviness
   They are correlated (eco-minded people skew wealthier and more digital).
2. Everything VISIBLE is derived from those traits + geography + noise:
     age, income band, home ownership, vehicles, mileage, energy use,
     statements, and ~1M raw-text bank transactions.
3. Take-up LABELS come from a documented logistic formula that uses the
   visible behaviour (fuel spend, mileage, energy use...) AND the hidden
   traits + noise. So labels are plausible but not perfectly predictable,
   just like real life.
4. Data that rules a product out (EV owner, renter, solar already fitted,
   already paperless) makes the customer "not applicable" for that product.
5. Real-world mess is injected on purpose: missing energy data, missing
   mileage, missing survey answers, new customers with thin history, and
   EV owners who secretly also run a petrol car (conflicting signals).

LEAKAGE RULES
-------------
- All input tables stop at CUTOFF_DATE (2026-03-31).
- Labels describe the 6 months AFTER the cutoff and live in separate files.
- Splits are by customer. Hidden traits go to data/generated/_private/ and
  must never be used as model features.

Run:  python data/generate_synthetic.py            (defaults from config.py)
      python data/generate_synthetic.py --n 1000   (quick run)
"""
from __future__ import annotations

import argparse
import calendar
import json
import random
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

# =============================================================================
# Reference lists
# =============================================================================

# (postcode area, region, population weight, probability customer is urban, town)
POSTCODE_AREAS = [
    ("E", "London", 3, 0.98, "LONDON"), ("N", "London", 3, 0.97, "LONDON"),
    ("SE", "London", 3, 0.97, "LONDON"), ("SW", "London", 3, 0.97, "LONDON"),
    ("W", "London", 2, 0.98, "LONDON"), ("NW", "London", 2, 0.97, "LONDON"),
    ("M", "North West", 4, 0.90, "MANCHESTER"), ("L", "North West", 3, 0.88, "LIVERPOOL"),
    ("LA", "North West", 1, 0.45, "LANCASTER"), ("CA", "North West", 1, 0.35, "CARLISLE"),
    ("B", "West Midlands", 5, 0.90, "BIRMINGHAM"), ("SY", "West Midlands", 1, 0.30, "SHREWSBURY"),
    ("HR", "West Midlands", 1, 0.25, "HEREFORD"),
    ("NG", "East Midlands", 3, 0.75, "NOTTINGHAM"), ("LN", "East Midlands", 1, 0.40, "LINCOLN"),
    ("LS", "Yorkshire and the Humber", 4, 0.85, "LEEDS"), ("YO", "Yorkshire and the Humber", 2, 0.45, "YORK"),
    ("NE", "North East", 3, 0.80, "NEWCASTLE"), ("DL", "North East", 1, 0.45, "DARLINGTON"),
    ("CB", "East of England", 2, 0.60, "CAMBRIDGE"), ("NR", "East of England", 2, 0.45, "NORWICH"),
    ("OX", "South East", 2, 0.60, "OXFORD"), ("BN", "South East", 2, 0.80, "BRIGHTON"),
    ("GU", "South East", 2, 0.60, "GUILDFORD"), ("ME", "South East", 2, 0.65, "MAIDSTONE"),
    ("BS", "South West", 3, 0.85, "BRISTOL"), ("EX", "South West", 2, 0.50, "EXETER"),
    ("TR", "South West", 1, 0.30, "TRURO"), ("PL", "South West", 1, 0.60, "PLYMOUTH"),
    ("CF", "Wales", 2, 0.80, "CARDIFF"), ("SA", "Wales", 2, 0.50, "SWANSEA"),
    ("LL", "Wales", 1, 0.30, "LLANDUDNO"),
    ("EH", "Scotland", 3, 0.85, "EDINBURGH"), ("G", "Scotland", 4, 0.88, "GLASGOW"),
    ("AB", "Scotland", 1, 0.60, "ABERDEEN"), ("IV", "Scotland", 1, 0.30, "INVERNESS"),
    ("BT", "Northern Ireland", 2, 0.60, "BELFAST"),
]

# Relative solar yield by region (used only to shape GP03 take-up; the carbon
# engine reads absolute yields from reference/carbon_assumptions.csv)
SOLAR_REGION_INDEX = {
    "South West": 1.00, "South East": 0.96, "East of England": 0.94, "London": 0.93,
    "Wales": 0.90, "East Midlands": 0.89, "West Midlands": 0.88, "North West": 0.85,
    "Yorkshire and the Humber": 0.85, "North East": 0.84, "Northern Ireland": 0.82,
    "Scotland": 0.80,
}

INCOME_BANDS = ["<20k", "20-35k", "35-50k", "50-75k", "75-100k", "100k+"]
INCOME_SHARES = [0.15, 0.25, 0.22, 0.20, 0.10, 0.08]
INCOME_MIDPOINT = [15000, 27500, 42500, 62500, 87500, 130000]

# ---- Merchant catalogue: core text -> category (see reference/category_boundaries.md)
FUEL = ["SHELL", "BP", "ESSO", "TEXACO", "JET", "GULF", "MFG EXPRESS",
        "TESCO PFS", "SAINSBURYS PETROL", "ASDA PETROL", "MORRISONS FUEL"]
EV_CHARGE = ["BP PULSE", "SHELL RECHARGE", "POD POINT", "IONITY", "GRIDSERVE",
             "INSTAVOLT", "TESLA SUPERCHARGER", "OSPREY CHARGING"]
ENERGY_SUPPLIERS = ["OCTOPUS ENERGY", "BRITISH GAS", "EDF ENERGY", "EON NEXT",
                    "OVO ENERGY", "SCOTTISH POWER", "SO ENERGY"]
WATER = ["THAMES WATER", "SEVERN TRENT", "UNITED UTILITIES", "ANGLIAN WATER",
         "YORKSHIRE WATER", "SCOTTISH WATER", "WELSH WATER"]
TELECOM = ["BT GROUP", "SKY DIGITAL", "VIRGIN MEDIA", "VODAFONE", "EE LIMITED", "TALKTALK"]
PUBLIC_TRANSPORT_CHEAP = ["STAGECOACH", "FIRST BUS", "ARRIVA", "LIME*RIDE"]
PUBLIC_TRANSPORT_LONDON = ["TFL TRAVEL CH", "TFL TRAVEL CH", "SANTANDER CYCLES", "LIME*RIDE"]
PUBLIC_TRANSPORT_RAIL = ["TRAINLINE", "NATIONAL RAIL", "LNER", "AVANTI WEST COAST",
                         "GWR", "SCOTRAIL", "TRANSPORT FOR WALES", "NATIONAL EXPRESS"]
HOME_IMPROVEMENT = ["B&Q", "WICKES", "SCREWFIX", "TOOLSTATION", "HOMEBASE",
                    "TRAVIS PERKINS", "JEWSON", "CHECKATRADE"]
HOME_COVER = ["BRITISH GAS SERVICES", "HOMESERVE"]
TRADES = ["{town} ROOFING LTD", "{town} GLAZING LTD", "{town} INSULATION LTD",
          "{town} HEATING & PLUMBING"]
AUTO_EXTRAS = ["KWIK FIT", "HALFORDS", "HALFORDS AUTOCENTRE", "NCP CAR PARK", "RINGGO",
               "PAYBYPHONE PARKING", "IMO CAR WASH", "DART CHARGE", "{town} MOTORS LTD",
               "AA MEMBERSHIP", "RAC MOTORING"]
CAR_INSURERS = ["ADMIRAL INSURANCE", "DIRECT LINE MOTOR", "AVIVA MOTOR", "CHURCHILL MOTOR"]
GROCERY = ["TESCO STORES", "SAINSBURYS S/MKT", "ASDA SUPERSTORE", "ALDI", "LIDL GB",
           "MORRISONS", "CO-OP GROUP", "WAITROSE", "M&S SIMPLY FOOD"]
DINING = ["PRET A MANGER", "GREGGS", "COSTA COFFEE", "STARBUCKS", "NANDOS",
          "DELIVEROO", "JUST EAT", "UBER EATS"]
ONLINE = ["AMAZON.CO.UK", "AMAZON MKTPLACE", "EBAY", "ARGOS", "JOHN LEWIS"]
SUBSCRIPTIONS = ["NETFLIX.COM", "SPOTIFY", "DISNEY PLUS", "PUREGYM", "APPLE.COM/BILL"]
TAXI = ["UBER *TRIP", "BOLT.EU", "ADDISON LEE"]

CARD_PREFIX = ["CARD PAYMENT TO ", "POS ", "CONTACTLESS ", "", "VIS "]
DD_PREFIX = ["DD ", "DIRECT DEBIT ", "", "DDR "]

# Monthly shape (Apr..Mar), each sums to 1
ELEC_SHAPE = np.array([.080, .075, .070, .070, .070, .075, .085, .095, .100, .100, .090, .090])
GAS_SHAPE = np.array([.070, .040, .025, .020, .020, .035, .080, .120, .160, .170, .140, .120])
SOLAR_SHAPE = np.array([.10, .12, .13, .13, .12, .10, .07, .04, .03, .03, .05, .08])  # generation share

# Prices (GBP), approximate UK 2025/26 levels
PRICE = {"petrol": 1.42, "diesel": 1.50, "elec_kwh": 0.245, "elec_standing_month": 16.0,
         "gas_kwh": 0.063, "gas_standing_month": 10.0, "public_charge_kwh": 0.65}
LITRES_PER_MILE = {"petrol": 0.101, "diesel": 0.086, "hybrid": 0.065}

# Target take-up base rates among APPLICABLE customers (intercepts are solved to hit these)
TARGET_TAKEUP = {"GP01": 0.07, "GP02": 0.06, "GP03": 0.05, "GP04": 0.22}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / (sd if sd > 0 else 1.0)


# =============================================================================
# Generator
# =============================================================================
class Generator:
    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.py = random.Random(seed)  # fast scalar randomness for text noise
        # Separate stream for the OPTIONAL products (GP05/GP06): drawing from it never shifts self.rng,
        # so every core file stays byte-identical whether or not the optional labels are generated.
        self.opt_rng = np.random.default_rng([seed, 56])
        self.months = self._month_starts()

    # ---------- helpers ----------
    @staticmethod
    def _month_starts():
        out, y, m = [], C.HISTORY_START.year, C.HISTORY_START.month
        for _ in range(12):
            out.append(date(y, m, 1))
            m += 1
            if m > 12:
                m, y = 1, y + 1
        return out

    def _day(self, month_start: date, day: int | None = None) -> date:
        ndays = calendar.monthrange(month_start.year, month_start.month)[1]
        d = day if day is not None else self.py.randint(1, ndays)
        return month_start.replace(day=min(d, ndays))

    def _desc(self, core: str, channel: str, town: str, when: date) -> str:
        """Turn a clean merchant name into a messy bank-statement string."""
        p = self.py
        if channel == "dd":
            s = p.choice(DD_PREFIX) + core
            if p.random() < 0.5:
                s += f" {p.randint(10**5, 10**8 - 1)}"           # mandate reference
        elif channel == "credit":
            s = core
        else:
            s = p.choice(CARD_PREFIX) + core
            if p.random() < 0.5:
                s += f" {p.randint(100, 9999)}"                   # store number
            if p.random() < 0.5:
                s += f" {town}"
            if p.random() < 0.3:
                s += f" ON {when.day:02d}-{when.month:02d}"
        if p.random() < 0.04:
            s = s.title()
        elif p.random() < 0.02:
            s = s.lower()
        return s

    # ---------- 1. customers + hidden traits ----------
    def customers(self):
        n, rng = self.n, self.rng
        w = np.array([a[2] for a in POSTCODE_AREAS], float)
        idx = rng.choice(len(POSTCODE_AREAS), size=n, p=w / w.sum())
        area = np.array([POSTCODE_AREAS[i][0] for i in idx])
        region = np.array([POSTCODE_AREAS[i][1] for i in idx])
        town = np.array([POSTCODE_AREAS[i][4] for i in idx])
        urban = rng.random(n) < np.array([POSTCODE_AREAS[i][3] for i in idx])
        london = region == "London"

        age = np.clip(rng.normal(46, 16, n), 18, 88).round().astype(int)

        # Hidden traits: car, eco, wealth, digital (correlated)
        cov = np.array([[1.0, 0.10, 0.00, -0.10],
                        [0.10, 1.0, 0.30, 0.30],
                        [0.00, 0.30, 1.0, 0.30],
                        [-0.10, 0.30, 0.30, 1.0]])
        z = rng.multivariate_normal(np.zeros(4), cov, size=n)
        car = zscore(z[:, 0] + 0.9 * (~urban) - 0.6 * london)
        eco = z[:, 1]
        wealth = zscore(z[:, 2] + 0.25 * np.clip((age - 25) / 15, -1, 2))
        digital = zscore(z[:, 3] - 0.035 * (age - 45))

        # Income band from wealth + noise, using fixed population shares
        score = wealth + rng.normal(0, 0.4, n)
        cuts = np.quantile(score, np.cumsum(INCOME_SHARES)[:-1])
        band_idx = np.searchsorted(cuts, score)
        income_band = np.array(INCOME_BANDS)[band_idx]

        home_owner = rng.random(n) < sigmoid(0.25 + 0.07 * (age - 38) + 1.1 * wealth - 0.8 * london)
        postcode = np.array([f"{a}{rng.integers(1, 30)}" for a in area])  # district only (privacy)

        # Tenure: 3% are new customers who joined in the last 1-3 months (thin file)
        thin = rng.random(n) < 0.03
        join_month_idx = np.where(thin, rng.integers(9, 12, n), 0)
        since_days = rng.integers(0, (date(2025, 3, 1) - date(2005, 1, 1)).days, n)
        customer_since = [
            self.months[j] if t else date(2005, 1, 1) + timedelta(days=int(d))
            for t, j, d in zip(thin, join_month_idx, since_days)
        ]

        # Survey answer: only 60% answered
        surveyed = rng.random(n) < 0.60
        s = eco + rng.normal(0, 0.6, n)
        pref = np.where(s > 0.7, "high", np.where(s < -0.5, "low", "medium")).astype(object)
        pref[~surveyed] = None

        cust = pd.DataFrame({
            "customer_id": [f"C{10000 + i}" for i in range(n)],
            "age": age.astype(float), "income_band": income_band.astype(object),
            "postcode": postcode, "region": region, "urban": urban,
            "home_owner": home_owner, "customer_since": customer_since,
            "sustainability_preference": pref,
        })
        # 1% missing demographics
        miss = rng.random(n) < 0.01
        cust.loc[miss, "age"] = np.nan
        miss = rng.random(n) < 0.01
        cust.loc[miss, "income_band"] = None

        self.h = pd.DataFrame({
            "customer_id": cust.customer_id, "car_dependence": car, "eco_mindedness": eco,
            "wealth": wealth, "digital_savviness": digital, "true_age": age,
            "town": town, "join_month_idx": join_month_idx, "thin_file": thin,
            "income_mid": np.array(INCOME_MIDPOINT)[band_idx],
        })
        self.cust = cust

    # ---------- 2. vehicles ----------
    def vehicles(self):
        n, rng, h, c = self.n, self.rng, self.h, self.cust
        london = (c.region == "London").values
        owns = rng.random(n) < sigmoid(1.5 + 1.3 * h.car_dependence - 1.2 * london + 0.4 * h.wealth)
        p_ev = sigmoid(-3.4 + 0.9 * h.eco_mindedness + 0.7 * h.wealth - 0.3 * (~c.urban))
        p_hy = sigmoid(-2.3 + 0.5 * h.eco_mindedness + 0.3 * h.wealth)
        u = rng.random(n)
        diesel = rng.random(n) < sigmoid(-0.8 + 0.6 * h.car_dependence)
        fuel = np.where(u < p_ev, "electric",
                        np.where(u < p_ev + p_hy, "hybrid", np.where(diesel, "diesel", "petrol")))
        fuel = np.where(owns, fuel, None)

        veh_age = np.clip(np.round(rng.gamma(2.2, 3.0, n) - 0.8 * h.wealth), 0, 20)
        veh_age = np.where(fuel == "electric", rng.integers(0, 6, n), veh_age)
        true_miles = np.clip(rng.lognormal(np.log(7000) + 0.35 * h.car_dependence, 0.4), 1500, 30000).round(-1)
        vtype = np.where(rng.random(n) < 0.05 * (h.car_dependence > 1), "van", "car")

        # 18% of EV owners also run an unrecorded petrol car -> conflicting signal
        second_ice = (fuel == "electric") & (rng.random(n) < 0.18)
        second_ice_miles = np.where(second_ice, rng.integers(4000, 9000, n), 0)

        h["owns_vehicle"] = owns
        h["fuel_type"] = fuel
        h["true_mileage"] = np.where(owns, true_miles, 0)
        h["vehicle_age"] = veh_age
        h["second_ice_car"] = second_ice
        h["second_ice_miles"] = second_ice_miles
        h["home_charging"] = (fuel == "electric") & (rng.random(n) < np.where(c.home_owner, 0.85, 0.25))

        visible_miles = np.where(rng.random(n) < 0.06, np.nan, true_miles)  # 6% missing mileage
        self.veh = pd.DataFrame({
            "customer_id": c.customer_id, "vehicle_type": vtype, "fuel_type": fuel,
            "vehicle_age": veh_age.astype(int), "annual_mileage": visible_miles,
        })[owns].reset_index(drop=True)

    # ---------- 3. products held before cutoff ----------
    def products(self):
        n, rng, h, c = self.n, self.rng, self.h, self.cust
        rows = []
        age = h.true_age.values

        def start(i, newest=C.CUTOFF_DATE):
            lo = max(c.customer_since[i], date(2005, 1, 1))
            span = max((newest - lo).days, 1)
            return lo + timedelta(days=int(rng.integers(0, span)))

        veh_loan = h.owns_vehicle & (rng.random(n) < np.where(h.vehicle_age <= 4, 0.5, 0.1))
        mortgage = c.home_owner & (age < 62) & (rng.random(n) < 0.75)
        investments = rng.random(n) < sigmoid(-1.0 + 1.2 * h.wealth)
        existing_solar = c.home_owner & (rng.random(n) < sigmoid(-3.3 + 0.8 * h.eco_mindedness + 0.5 * h.wealth))
        held_gp01 = (h.fuel_type == "electric") & (rng.random(n) < 0.40)
        held_gp02 = c.home_owner & (rng.random(n) < 0.03 * sigmoid(h.eco_mindedness) * 2)
        held_gp03 = existing_solar & (rng.random(n) < 0.40)

        n_stmt_accounts = np.ones(n, int)
        for i in range(n):
            cid = c.customer_id[i]
            rows.append((cid, "CURRENT_ACCOUNT", c.customer_since[i], round(float(rng.lognormal(7, 1)), 2), "active"))
            if rng.random() < 0.6:
                rows.append((cid, "CREDIT_CARD", start(i), round(float(rng.lognormal(6.5, 1)), 2), "active"))
                n_stmt_accounts[i] += 1
            if rng.random() < sigmoid(0.2 + 0.8 * h.wealth[i]):
                rows.append((cid, "SAVINGS", start(i), round(float(rng.lognormal(8.5, 1.2)), 2), "active"))
                n_stmt_accounts[i] += 1
            if investments[i]:
                rows.append((cid, "INVESTMENTS", start(i), round(float(rng.lognormal(9.5, 1.2)), 2), "active"))
            if mortgage[i]:
                rows.append((cid, "MORTGAGE", start(i), round(float(rng.uniform(40e3, 400e3)), 2), "active"))
            if veh_loan[i]:
                rows.append((cid, "VEHICLE_LOAN", start(i), round(float(rng.uniform(3e3, 25e3)), 2), "active"))
            if rng.random() < 0.10:
                rows.append((cid, "PERSONAL_LOAN", start(i), round(float(rng.uniform(1e3, 15e3)), 2),
                             "closed" if rng.random() < 0.4 else "active"))
            if held_gp01[i]:
                rows.append((cid, "GP01_EV_FINANCE", start(i), round(float(rng.uniform(10e3, 35e3)), 2), "active"))
            if held_gp02[i]:
                rows.append((cid, "GP02_GREEN_HOME_LOAN", start(i), round(float(rng.uniform(5e3, 25e3)), 2), "active"))
            if held_gp03[i]:
                rows.append((cid, "GP03_SOLAR_FINANCE", start(i), round(float(rng.uniform(5e3, 12e3)), 2), "active"))

        self.prod = pd.DataFrame(rows, columns=["customer_id", "product", "start_date", "balance", "status"])
        h["vehicle_loan"] = veh_loan
        h["mortgage"] = mortgage
        h["existing_solar"] = existing_solar
        h["held_gp01"], h["held_gp02"], h["held_gp03"] = held_gp01, held_gp02, held_gp03
        h["n_stmt_accounts"] = n_stmt_accounts

    # ---------- 4. energy ----------
    def energy(self):
        n, rng, h, c = self.n, self.rng, self.h, self.cust
        size = rng.lognormal(0, 0.25, n) * np.where(c.home_owner, 1.25, 0.85) * (1 + 0.15 * np.clip(h.wealth, -1, 2))
        gas_heating = rng.random(n) < np.where(c.home_owner, 0.84, 0.78)
        elec_base = 2700 * size
        elec_heat = np.where(gas_heating, 0, 5500 * size)
        ev_home = np.where(h.home_charging, h.true_mileage * 0.30 * 1.10, 0)
        gas_annual = np.where(gas_heating, 10500 * size * (1 - 0.05 * np.clip(h.eco_mindedness, -2, 2)), 0)
        solar_offset = np.where(h.existing_solar, 0.30 * elec_base, 0)

        h["gas_heating"] = gas_heating
        h["true_elec_kwh"] = elec_base + elec_heat + ev_home - solar_offset
        h["true_gas_kwh"] = gas_annual

        missing_all = rng.random(n) < 0.08          # no smart-meter data shared
        h["energy_missing"] = missing_all
        rows = []
        for i in range(n):
            if missing_all[i]:
                continue
            gaps = set(rng.choice(12, size=rng.integers(1, 4), replace=False)) if rng.random() < 0.03 else set()
            for mi in range(int(h.join_month_idx[i]), 12):
                if mi in gaps:
                    continue
                e = (elec_base[i] * ELEC_SHAPE[mi] + elec_heat[i] * GAS_SHAPE[mi] + ev_home[i] / 12
                     - solar_offset[i] * SOLAR_SHAPE[mi]) * rng.lognormal(0, 0.08)
                g = gas_annual[i] * GAS_SHAPE[mi] * rng.lognormal(0, 0.08)
                rows.append((c.customer_id[i], self.months[mi], round(max(e, 30.0), 1), round(g, 1)))
        self.en = pd.DataFrame(rows, columns=["customer_id", "month", "electricity_kwh", "gas_kwh"])

    # ---------- 5. digital usage ----------
    def digital(self):
        n, rng, h = self.n, self.rng, self.h
        p_paper = sigmoid(-0.3 - 1.4 * h.digital_savviness + 0.03 * (h.true_age - 45))
        paper = rng.random(n) < p_paper
        switched = paper & (rng.random(n) < 0.10)          # went paperless during the year
        switch_month = rng.integers(3, 12, n)
        rows, last_paper = [], np.zeros(n, int)
        for i in range(n):
            accts = int(h.n_stmt_accounts[i])
            n_paper = int(rng.integers(1, accts + 1)) if paper[i] else 0
            dt_rate = np.exp(2.8 + 0.6 * h.digital_savviness[i])
            br_rate = np.exp(-1.2 - 0.7 * h.digital_savviness[i] + 0.02 * (h.true_age[i] - 45))
            for mi in range(int(h.join_month_idx[i]), 12):
                p = 0 if (switched[i] and mi >= switch_month[i]) else n_paper
                rows.append((h.customer_id[i], self.months[mi], accts - p, p,
                             int(rng.poisson(dt_rate)), int(rng.poisson(br_rate))))
                last_paper[i] = p
        self.dig = pd.DataFrame(rows, columns=["customer_id", "month", "digital_statements",
                                               "paper_statements", "digital_transactions", "branch_visits"])
        h["paper_at_cutoff"] = last_paper

        # Customer-level digital_usage band from average digital transactions
        avg = self.dig.groupby("customer_id").digital_transactions.mean()
        band = pd.qcut(avg, 3, labels=["low", "medium", "high"]).astype(str)
        self.cust["digital_usage"] = self.cust.customer_id.map(band)

    # ---------- 6. transactions ----------
    def transactions(self):
        rng, py, h, c = self.rng, self.py, self.h, self.cust
        rows = []
        fuel_spend = np.zeros(self.n)
        hi_spend = np.zeros(self.n)

        def add(cid, when, core, channel, amount, cat, town, dc="D"):
            rows.append((cid, when, self._desc(core, channel, town, when), round(float(amount), 2), dc, cat))
            if channel == "card" and dc == "D" and py.random() < 0.008:      # occasional refund
                rd = min(when + timedelta(days=py.randint(1, 10)), C.CUTOFF_DATE)
                rows.append((cid, rd, "REFUND " + core, round(float(amount) * py.uniform(0.2, 1.0), 2), "C", cat))

        for i in range(self.n):
            cid, town = c.customer_id[i], h.town[i]
            owner, urban = bool(c.home_owner[i]), bool(c.urban[i])
            car, eco, wealth = h.car_dependence[i], h.eco_mindedness[i], h.wealth[i]
            fuel_type = h.fuel_type[i]
            dd_day = py.randint(1, 28)
            local_pt = PUBLIC_TRANSPORT_LONDON if c.region[i] == "London" else PUBLIC_TRANSPORT_CHEAP

            # Fixed per-customer choices
            supplier = py.choice(ENERGY_SUPPLIERS)
            gas_heat = bool(h.gas_heating[i])
            bill_style = py.choices(["dual_unspecified", "dual_named", "separate"], [0.45, 0.20, 0.35])[0] if gas_heat else "elec_only"
            elec_named = py.random() < 0.7
            gas_named = py.random() < 0.7
            water, telecom = py.choice(WATER), py.choice(TELECOM)
            subs = py.sample(SUBSCRIPTIONS, py.randint(1, 3))
            insurer = py.choice(CAR_INSURERS)
            ins_monthly = py.random() < 0.45
            ins_month = py.randint(0, 11)
            rent = py.uniform(650, 1600) * (1.5 if c.region[i] == "London" else 1.0)
            mortgage_pay = py.uniform(600, 1800)
            elec_dd = (h.true_elec_kwh[i] * PRICE["elec_kwh"] + 12 * PRICE["elec_standing_month"]) / 12
            gas_dd = (h.true_gas_kwh[i] * PRICE["gas_kwh"] + 12 * PRICE["gas_standing_month"]) / 12 if gas_heat else 0.0

            # Liquid-fuel miles per month (main ICE car, or hidden second car of an EV owner)
            ice_miles, ice_fuel = 0.0, None
            if h.owns_vehicle[i] and fuel_type in ("petrol", "diesel", "hybrid"):
                ice_miles, ice_fuel = h.true_mileage[i], fuel_type
            elif h.second_ice_car[i]:
                ice_miles, ice_fuel = float(h.second_ice_miles[i]), "petrol"

            for mi in range(int(h.join_month_idx[i]), 12):
                ms = self.months[mi]
                # Income
                add(cid, self._day(ms, 25), f"SALARY {town} EMPLOYER LTD", "credit",
                    h.income_mid[i] * 0.72 / 12 * py.uniform(0.97, 1.03), "Other", town, "C")

                # Fuel
                if ice_fuel:
                    price = PRICE["diesel" if ice_fuel == "diesel" else "petrol"] * py.uniform(0.96, 1.04)
                    spend = ice_miles / 12 * LITRES_PER_MILE[ice_fuel] * price * py.uniform(0.85, 1.15)
                    fills = max(1, round(spend / py.uniform(45, 70)))
                    for _ in range(fills):
                        amt = spend / fills * py.uniform(0.85, 1.15)
                        add(cid, self._day(ms), py.choice(FUEL), "card", amt, "Fuel", town)
                        fuel_spend[i] += amt

                # EV public charging
                if fuel_type == "electric":
                    kwh = h.true_mileage[i] / 12 * 0.30 * (0.15 if h.home_charging[i] else 0.8)
                    cost = kwh * PRICE["public_charge_kwh"]
                    sessions = max(1, round(cost / py.uniform(12, 35)))
                    for _ in range(sessions):
                        add(cid, self._day(ms), py.choice(EV_CHARGE), "card", cost / sessions, "Electricity", town)

                # Energy bills (see category_boundaries.md rules 7-9)
                d = self._day(ms, dd_day)
                if bill_style == "dual_unspecified":
                    add(cid, d, supplier, "dd", (elec_dd + gas_dd) * py.uniform(0.98, 1.02), "Utilities", town)
                elif bill_style == "dual_named":
                    add(cid, d, f"{supplier} DUAL FUEL", "dd", (elec_dd + gas_dd) * py.uniform(0.98, 1.02), "Utilities", town)
                else:
                    if elec_named:
                        add(cid, d, f"{supplier} {py.choice(['ELEC', 'ELECTRICITY'])}", "dd", elec_dd, "Electricity", town)
                    else:
                        add(cid, d, supplier, "dd", elec_dd, "Utilities", town)
                    if bill_style == "separate":
                        if gas_named:
                            add(cid, d, f"{supplier} GAS SUPPLY", "dd", gas_dd, "Gas", town)
                        else:
                            add(cid, d, supplier, "dd", gas_dd, "Utilities", town)

                # Other household bills
                add(cid, self._day(ms, dd_day + 2), water, "dd", py.uniform(30, 55), "Utilities", town)
                add(cid, self._day(ms, dd_day + 4), telecom, "dd", py.uniform(25, 70), "Utilities", town)
                if mi <= 9:
                    add(cid, self._day(ms, 1), f"{town} COUNCIL TAX", "dd", py.uniform(120, 250), "Other", town)
                if owner and h.mortgage[i]:
                    add(cid, self._day(ms, 1), "MORTGAGE PAYMENT", "dd", mortgage_pay, "Other", town)
                elif not owner:
                    add(cid, self._day(ms, 1), f"{town} LETTINGS RENT", "dd", rent, "Other", town)

                # Automotive
                if h.owns_vehicle[i]:
                    if h.vehicle_loan[i]:
                        add(cid, self._day(ms, 15), "BLACK HORSE FINANCE", "dd", py.uniform(180, 400), "Automotive", town)
                    if ins_monthly:
                        add(cid, self._day(ms, 10), insurer, "dd", py.uniform(40, 90), "Automotive", town)
                    elif mi == ins_month:
                        add(cid, self._day(ms), insurer, "card", py.uniform(450, 1100), "Automotive", town)
                    if fuel_type != "electric":
                        add(cid, self._day(ms, 1), "DVLA VEHICLE TAX", "dd", py.uniform(15, 25), "Automotive", town)
                    for _ in range(rng.poisson(0.6)):
                        item = py.choice(AUTO_EXTRAS).format(town=town)
                        amt = py.uniform(150, 600) if ("AUTOCENTRE" in item or "MOTORS" in item or "KWIK" in item) else py.uniform(3, 40)
                        add(cid, self._day(ms), item, "card", amt, "Automotive", town)

                # Public transport
                lam = float(np.clip(np.exp(-0.3 - 0.9 * car + 1.0 * urban), 0, 12))  # trips per month
                for _ in range(rng.poisson(lam)):
                    if py.random() < 0.8:
                        add(cid, self._day(ms), py.choice(local_pt), "card", py.uniform(1.75, 12), "Public Transport", town)
                    else:
                        add(cid, self._day(ms), py.choice(PUBLIC_TRANSPORT_RAIL), "card", py.uniform(15, 120), "Public Transport", town)

                # Home improvement
                lam_hi = float(np.exp(-0.8 + 0.4 * wealth + 0.3 * eco)) if owner else 0.1
                for _ in range(rng.poisson(lam_hi)):
                    amt = rng.lognormal(3.6, 0.8)
                    add(cid, self._day(ms), py.choice(HOME_IMPROVEMENT), "card", amt, "Home Improvement", town)
                    hi_spend[i] += amt
                if owner and py.random() < 0.015 * (1 + max(eco, 0)):
                    amt = py.uniform(1500, 8000)
                    add(cid, self._day(ms), py.choice(TRADES).format(town=town), "card", amt, "Home Improvement", town)
                    hi_spend[i] += amt
                if owner and mi == 0 and py.random() < 0.3:
                    add(cid, self._day(ms, dd_day), py.choice(HOME_COVER), "dd", py.uniform(15, 30), "Home Improvement", town)

                # Everyday "Other" - kept deliberately light: these rows add realism and
                # classifier noise but carry no green signal, so fewer of them keeps the
                # files small enough to run 20,000 customers on a laptop.
                for _ in range(py.randint(2, 4)):
                    add(cid, self._day(ms), py.choice(GROCERY), "card", py.uniform(20, 160), "Other", town)
                for _ in range(py.randint(0, 2)):
                    add(cid, self._day(ms), py.choice(DINING), "card", py.uniform(3, 45), "Other", town)
                for _ in range(py.randint(0, 1)):
                    add(cid, self._day(ms), py.choice(ONLINE), "card", py.uniform(6, 150), "Other", town)
                for s in subs:
                    add(cid, self._day(ms, 5), s, "card", py.uniform(5, 30), "Other", town)
                if urban:
                    for _ in range(rng.poisson(0.4)):
                        add(cid, self._day(ms), py.choice(TAXI), "card", py.uniform(6, 35), "Other", town)

        df = pd.DataFrame(rows, columns=["customer_id", "date", "merchant_description", "amount", "debit_credit", "category"])
        df = df.sort_values(["customer_id", "date"], kind="stable").reset_index(drop=True)
        df.insert(0, "transaction_id", [f"T{1_000_000 + i}" for i in range(len(df))])
        self.txn = df.drop(columns="category")
        self.txn_labels = df[["transaction_id", "category"]]
        h["true_fuel_spend"] = fuel_spend
        h["true_hi_spend"] = hi_spend

    # ---------- 7. take-up labels ----------
    def _solve_intercept(self, lin, noise, target):
        """Find intercept b so mean(sigmoid(b + lin + noise)) == target (bisection)."""
        lo, hi = -15.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if sigmoid(mid + lin + noise).mean() > target:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    def labels(self):
        rng, h, c = self.rng, self.h, self.cust
        n = self.n
        eco, wealth, dig = h.eco_mindedness.values, h.wealth.values, h.digital_savviness.values
        out = []

        def emit(pid, applicable, reason, lin):
            reason = np.asarray(reason, dtype=object)
            noise = rng.normal(0, 0.6, n)
            b = self._solve_intercept(lin[applicable], noise[applicable], TARGET_TAKEUP[pid])
            p = np.where(applicable, sigmoid(b + lin + noise), 0.0)
            take = rng.random(n) < p
            days = (C.OUTCOME_END - C.CUTOFF_DATE).days
            tdate = [C.CUTOFF_DATE + timedelta(days=int(rng.integers(1, days + 1))) if t else None for t in take]
            out.append(pd.DataFrame({
                "customer_id": c.customer_id, "product_id": pid, "applicable": applicable,
                "not_applicable_reason": np.where(applicable, None, reason),
                "take_up": take.astype(int), "take_up_date": tdate, "_true_propensity": p,
                "_intercept": b,
            }))

        # GP01 EV Finance ---------------------------------------------------
        ev_owner_no_ice = (h.fuel_type == "electric") & ~h.second_ice_car
        rule = np.where(ev_owner_no_ice, "ALREADY_EV_OWNER", np.where(h.held_gp01, "ALREADY_HOLDS_PRODUCT", None))
        applicable = pd.isna(rule)
        lin = (1.0 * zscore(np.log1p(h.true_fuel_spend)) + 0.5 * zscore(h.true_mileage)
               + 0.9 * eco + 0.4 * wealth + 0.7 * h.vehicle_loan + 0.4 * (h.vehicle_age >= 8)
               - 2.5 * (~h.owns_vehicle) - 0.3 * h.second_ice_car)
        emit("GP01", np.asarray(applicable, bool), rule, np.asarray(lin, float))

        # GP02 Green Home Loan ----------------------------------------------
        rule = np.where(~c.home_owner, "NOT_HOME_OWNER", np.where(h.held_gp02, "ALREADY_HOLDS_PRODUCT", None))
        applicable = pd.isna(rule)
        lin = (0.8 * zscore(h.true_elec_kwh + h.true_gas_kwh) + 0.5 * zscore(np.log1p(h.true_hi_spend))
               + 0.8 * eco + 0.4 * wealth + 0.6 * h.mortgage)
        emit("GP02", np.asarray(applicable, bool), rule, np.asarray(lin, float))

        # GP03 Solar Finance ------------------------------------------------
        solar_idx = c.region.map(SOLAR_REGION_INDEX).values
        rule = np.where(~c.home_owner, "NOT_HOME_OWNER",
                        np.where(h.existing_solar, "EXISTING_SOLAR",
                                 np.where(h.held_gp03, "ALREADY_HOLDS_PRODUCT", None)))
        applicable = pd.isna(rule)
        lin = (1.0 * zscore(h.true_elec_kwh) + 0.8 * eco + 0.7 * wealth + 0.4 * zscore(solar_idx))
        emit("GP03", np.asarray(applicable, bool), rule, np.asarray(lin, float))

        # GP04 Paperless ----------------------------------------------------
        rule = np.where(h.paper_at_cutoff == 0, "ALREADY_PAPERLESS", None)
        applicable = pd.isna(rule)
        dg = self.dig.groupby("customer_id").agg(dt=("digital_transactions", "mean"), br=("branch_visits", "mean"))
        dt = c.customer_id.map(dg.dt).values
        br = c.customer_id.map(dg.br).values
        lin = (1.2 * dig + 0.5 * zscore(dt) - 0.5 * zscore(br) + 0.3 * eco - 0.02 * (h.true_age - 45))
        emit("GP04", np.asarray(applicable, bool), rule, np.asarray(lin, float))

        lab = pd.concat(out, ignore_index=True)
        self.private_props = lab[["customer_id", "product_id", "_true_propensity", "_intercept"]]
        self.labels_df = lab.drop(columns=["_true_propensity", "_intercept"])

    # ---------- 7b. optional products GP05 Green Investments / GP06 Green Loans ----------
    def optional_labels(self):
        """Take-up labels for the two optional products, from visible signals + hidden traits + noise.
        Uses self.opt_rng only (see __init__). Same outcome window as the core products."""
        rng, h, c, n = self.opt_rng, self.h, self.cust, self.n
        eco, wealth, dig = h.eco_mindedness.values, h.wealth.values, h.digital_savviness.values
        prod = self.prod[self.prod.status == "active"]
        held = lambda name: c.customer_id.isin(prod.loc[prod["product"] == name, "customer_id"]).values  # noqa: E731
        bal = prod[prod["product"].isin(["INVESTMENTS", "SAVINGS"])].groupby("customer_id")["balance"].sum()
        balance = c.customer_id.map(bal).fillna(0).values
        txn = self.txn.join(self.txn_labels.set_index("transaction_id"), on="transaction_id")
        debit = txn[txn.debit_credit == "D"]
        hi = c.customer_id.map(debit[debit.category == "Home Improvement"].groupby("customer_id")["amount"].sum()).fillna(0).values
        bike = c.customer_id.map(debit[debit.merchant_description.str.upper().str.contains(r"LIME\*RIDE|SANTANDER CYCLES")]
                                 .groupby("customer_id").size()).fillna(0).values
        out = []

        def emit(pid, applicable, reason, lin, target):
            reason = np.asarray(reason, dtype=object)
            noise = rng.normal(0, 0.6, n)
            b = self._solve_intercept(lin[applicable], noise[applicable], target)
            p = np.where(applicable, sigmoid(b + lin + noise), 0.0)
            take = rng.random(n) < p
            days = (C.OUTCOME_END - C.CUTOFF_DATE).days
            tdate = [C.CUTOFF_DATE + timedelta(days=int(rng.integers(1, days + 1))) if t else None for t in take]
            out.append(pd.DataFrame({
                "customer_id": c.customer_id, "product_id": pid, "applicable": applicable,
                "not_applicable_reason": np.where(applicable, None, reason),
                "take_up": take.astype(int), "take_up_date": tdate, "_true_propensity": p, "_intercept": b}))

        # GP05 Green Investments: open to every customer (no data rule-out); interest driven by existing
        # investments / savings, eco-mindedness, wealth and digital savviness.
        lin = (1.0 * held("INVESTMENTS") + 0.6 * zscore(np.log1p(balance)) + 1.0 * eco + 0.6 * wealth + 0.4 * dig)
        emit("GP05", np.ones(n, bool), np.full(n, None), np.asarray(lin, float), 0.06)

        # GP06 Green Loans (unsecured, for an eligible green purpose): needs an eligible use case visible in
        # the data - home-improvement spending or shared e-bike/bike use. Existing borrowing raises interest.
        eligible = (hi > 0) | (bike > 0)
        rule = np.where(eligible, None, "NO_ELIGIBLE_USE_CASE")
        lin = (0.7 * zscore(np.log1p(hi)) + 0.5 * (bike > 0) + 0.6 * held("PERSONAL_LOAN")
               + 0.3 * held("CREDIT_CARD") + 0.8 * eco + 0.2 * wealth)
        emit("GP06", np.asarray(eligible, bool), rule, np.asarray(lin, float), 0.05)

        lab = pd.concat(out, ignore_index=True)
        self.private_props_optional = lab[["customer_id", "product_id", "_true_propensity", "_intercept"]]
        self.labels_optional = lab.drop(columns=["_true_propensity", "_intercept"])

    # ---------- 8. splits + scenario catalogue ----------
    def splits_and_scenarios(self):
        rng, c, h = self.rng, self.cust, self.h
        perm = rng.permutation(self.n)
        n_tr = int(C.SPLIT_FRACTIONS["train"] * self.n)
        n_va = int(C.SPLIT_FRACTIONS["val"] * self.n)
        split = np.empty(self.n, dtype=object)
        split[perm[:n_tr]] = "train"
        split[perm[n_tr:n_tr + n_va]] = "val"
        split[perm[n_tr + n_va:]] = "test"
        self.splits = pd.DataFrame({"customer_id": c.customer_id, "split": split})

        veh = self.veh.set_index("customer_id")
        elec_rank = pd.Series(h.true_elec_kwh.values).rank(pct=True).values
        conds = {
            "MISSING_ENERGY_DATA": h.energy_missing.values,
            "MISSING_MILEAGE": c.customer_id.map(veh.annual_mileage).isna().values & h.owns_vehicle.values,
            "CONFLICT_EV_WITH_FUEL_SPEND": h.second_ice_car.values,
            "RULED_OUT_EV_OWNER": ((h.fuel_type == "electric") & ~h.second_ice_car).values,
            "RULED_OUT_RENTER_HIGH_ELECTRICITY": (~c.home_owner.values) & (elec_rank > 0.9),
            "RULED_OUT_EXISTING_SOLAR": h.existing_solar.values,
            "ALREADY_PAPERLESS": (h.paper_at_cutoff == 0).values,
            "THIN_TRANSACTION_HISTORY": h.thin_file.values,
            "MISSING_SUSTAINABILITY_PREFERENCE": c.sustainability_preference.isna().values,
            "NO_VEHICLE": (~h.owns_vehicle).values,
        }
        rows = [(c.customer_id[i], name, split[i]) for name, mask in conds.items() for i in np.where(mask)[0]]
        self.scenarios = pd.DataFrame(rows, columns=["customer_id", "scenario", "split"])

    # ---------- 9. write ----------
    def write(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        priv = out / "_private"
        priv.mkdir(exist_ok=True)

        cust = self.cust.drop(columns=["region", "urban"])  # region is derivable from postcode; keep the raw shape
        cust["has_solar_pv"] = self.h["existing_solar"].copy()
        files = {
            "customers.csv": cust,
            "transactions.csv": self.txn,
            "products.csv": self.prod,
            "vehicles.csv": self.veh,
            "energy_usage.csv": self.en,
            "digital_usage.csv": self.dig,
            "labels_transaction_category.csv": self.txn_labels,
            "labels_takeup.csv": self.labels_df,
            "splits.csv": self.splits,
            "scenario_catalog.csv": self.scenarios,
        }
        for name, df in files.items():
            df.to_csv(out / name, index=False)

        # Postcode-area -> region lookup (reference data a bank would have)
        pd.DataFrame([(a[0], a[1]) for a in POSTCODE_AREAS], columns=["postcode_area", "region"]) \
            .to_csv(out / "postcode_regions.csv", index=False)

        hidden = self.h.drop(columns=["town"])
        hidden.to_csv(priv / "hidden_traits.csv", index=False)
        self.private_props.to_csv(priv / "true_propensities.csv", index=False)
        if hasattr(self, "labels_optional"):        # optional products: separate files, core files untouched
            self.labels_optional.to_csv(out / "labels_takeup_optional.csv", index=False)
            self.private_props_optional.to_csv(priv / "true_propensities_optional.csv", index=False)
        (priv / "README.txt").write_text(
            "HIDDEN GROUND TRUTH. Used only to audit label generation.\n"
            "NEVER load these files in feature engineering, training or inference.\n")

        lab = self.labels_df
        summary = {
            "seed": C.SEED, "n_customers": self.n,
            "history": [str(C.HISTORY_START), str(C.CUTOFF_DATE)],
            "outcome_window": [str(C.CUTOFF_DATE + timedelta(days=1)), str(C.OUTCOME_END)],
            "rows": {k: len(v) for k, v in files.items()},
            "category_counts": self.txn_labels.category.value_counts().to_dict(),
            "takeup": {
                pid: {
                    "applicable": int(g.applicable.sum()),
                    "positives": int(g.take_up.sum()),
                    "rate_among_applicable": round(float(g[g.applicable].take_up.mean()), 4),
                    "not_applicable_reasons": g.not_applicable_reason.value_counts().to_dict(),
                } for pid, g in lab.groupby("product_id")
            },
            "scenario_counts": self.scenarios.scenario.value_counts().to_dict(),
            "split_counts": self.splits.split.value_counts().to_dict(),
        }
        (out / "generation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary

    def run(self, out: Path):
        steps = [("customers", self.customers), ("vehicles", self.vehicles), ("products", self.products),
                 ("energy", self.energy), ("digital", self.digital), ("transactions", self.transactions),
                 ("labels", self.labels), ("splits + scenarios", self.splits_and_scenarios),
                 ("optional labels", self.optional_labels)]
        for name, fn in steps:
            t = time.time()
            fn()
            print(f"  {name:<20} done in {time.time() - t:5.1f}s")
        return self.write(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=C.N_CUSTOMERS)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", type=Path, default=C.GENERATED_DIR)
    a = ap.parse_args()
    print(f"Generating {a.n} customers (seed={a.seed}) -> {a.out}")
    s = Generator(a.n, a.seed).run(a.out)
    print("\nRows:", json.dumps(s["rows"], indent=2))
    print("Take-up:", json.dumps({k: (v["positives"], v["rate_among_applicable"]) for k, v in s["takeup"].items()}))
    print("Done. Full summary in generation_summary.json")


if __name__ == "__main__":
    main()
