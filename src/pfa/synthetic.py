"""Seeded, reproducible SYNTHETIC transaction generator (Indian context, INR).

Everything produced here is fictional: the user, the accounts, and every merchant
name. Same seed -> byte-identical CSV.

Sign convention (per account, from the user's point of view):
    amount < 0  money leaves the account (purchase, bill, transfer out, credit-card charge)
    amount > 0  money enters the account (salary, refund, transfer in, card payment received)

Ground-truth labels (`transaction_type`, `category`) are assigned *by construction*:
each merchant is defined with a category, and each event type (salary, transfer, card
payment, refund ...) is known when it is generated. Descriptions are produced
independently from templates with noise (misspellings, truncation, alias names,
ambiguous UPI notes), so labels are NOT derived from description keywords.
"""
from __future__ import annotations

import calendar
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 20250101
START = date(2025, 1, 1)
END = date(2026, 6, 30)  # 18 full calendar months

ACCOUNTS = {
    "SAV-001": "Primary savings / salary account (synthetic)",
    "SAV-002": "Emergency-fund savings account (synthetic)",
    "CC-001": "Credit card (synthetic)",
    "WAL-001": "Mobile wallet (synthetic)",
}

CITIES = ["BENGALURU", "BANGALORE", "BLR", "BENGALURU KA", ""]
UPI_HANDLES = ["finpay", "okfin", "quickpay", "paynest"]
UPI_NOTES_GENERIC = ["Payment", "pay", "NA", "UPI", "sent", "Paid via app", ""]


@dataclass
class Merchant:
    name: str
    category: str
    aliases: list[str]
    methods: list[str]          # payment methods this merchant is paid with
    notes: list[str] = field(default_factory=list)  # optional UPI notes with weak hints


# Fictional merchants grouped by category. Several per category so that a
# merchant-held-out evaluation split is possible.
MERCHANTS: dict[str, Merchant] = {m.name: m for m in [
    # Groceries
    Merchant("FreshBasket Mart", "Groceries", ["FRESHBASKET MART", "FRESH BASKET", "FRESHBASKET"], ["UPI", "Debit Card", "Credit Card"], ["groceries", "veggies"]),
    Merchant("Annapurna Kirana Store", "Groceries", ["ANNAPURNA KIRANA", "ANNAPURNA STORES", "ANNAPURNA"], ["UPI"], ["kirana", "monthly ration"]),
    Merchant("GreenLeaf Organics", "Groceries", ["GREENLEAF ORGANICS", "GREEN LEAF ORG", "GREENLEAF"], ["UPI", "Credit Card"], ["organic veg"]),
    Merchant("DailyNeeds Supermart", "Groceries", ["DAILYNEEDS SUPERMART", "DAILY NEEDS SMART", "DLYNEEDS"], ["Debit Card", "Credit Card"], []),
    Merchant("Gokul Dairy", "Groceries", ["GOKUL DAIRY", "GOKUL MILK", "GOKULDAIRY"], ["UPI"], ["milk", "milk bill"]),
    Merchant("Sabzi Wala Ramesh", "Groceries", ["RAMESH SABZI", "RAMESH K"], ["UPI"], ["veg"]),
    # Food & Dining
    Merchant("Zappeat", "Food & Dining", ["ZAPPEAT", "ZAPPEAT FOODS", "ZPT*ORDER"], ["Wallet", "Credit Card"], []),
    Merchant("TiffinRush", "Food & Dining", ["TIFFINRUSH", "TIFFIN RUSH", "TFNRUSH"], ["Wallet", "UPI"], ["lunch"]),
    Merchant("Spice Route Kitchen", "Food & Dining", ["SPICE ROUTE KITCHEN", "SPICE ROUTE", "SPICERTE KTCHN"], ["Credit Card", "UPI"], ["dinner"]),
    Merchant("Cafe Mocha Bean", "Food & Dining", ["CAFE MOCHA BEAN", "MOCHA BEAN", "CAFEMOCHABN"], ["Credit Card", "UPI"], ["coffee"]),
    Merchant("Udupi Sagar Tiffins", "Food & Dining", ["UDUPI SAGAR", "UDUPI SAGAR TIFFINS", "UDUPISAGAR"], ["UPI"], ["breakfast"]),
    Merchant("Biryani Junction", "Food & Dining", ["BIRYANI JUNCTION", "BIRYANI JN", "BRYNI JUNCTN"], ["Credit Card", "Wallet"], []),
    Merchant("Office Canteen Coop", "Food & Dining", ["OFFICE CANTEEN", "CANTEEN COOP", "NIMBUS CANTEEN"], ["UPI"], ["canteen"]),
    # Transportation
    Merchant("Rydo Cabs", "Transportation", ["RYDO CABS", "RYDO", "RYDO*TRIP"], ["Wallet", "UPI"], ["cab"]),
    Merchant("ZipAuto", "Transportation", ["ZIPAUTO", "ZIP AUTO", "ZIPAUTO RIDES"], ["Wallet", "UPI"], []),
    Merchant("MetroLink Card Recharge", "Transportation", ["METROLINK RECHARGE", "METROLINK", "MTRLINK CARD"], ["Wallet", "UPI"], ["metro card"]),
    Merchant("Highway Fuels", "Transportation", ["HIGHWAY FUELS", "HIGHWAY FUEL STN", "HWY FUELS"], ["Credit Card", "Debit Card"], []),
    Merchant("TrainTix Booking", "Transportation", ["TRAINTIX", "TRAINTIX BOOKING", "TRNTIX"], ["Credit Card"], []),
    Merchant("CityPark Parking", "Transportation", ["CITYPARK", "CITY PARK PARKING"], ["UPI"], ["parking"]),
    # Utilities
    Merchant("Namma Power Distribution", "Utilities", ["NAMMA POWER", "NAMMA POWER DISTRIBUTION", "NPDCL BILLPAY"], ["UPI", "Auto-debit"], ["electricity bill", "power bill"]),
    Merchant("Fibernet Speedlink", "Utilities", ["FIBERNET SPEEDLINK", "FIBERNET", "SPEEDLINK BB"], ["Auto-debit"], []),
    Merchant("TeleWave Mobile", "Utilities", ["TELEWAVE MOBILE", "TELEWAVE", "TELEWAVE POSTPAID"], ["Auto-debit"], []),
    Merchant("Jalnidhi Water Services", "Utilities", ["JALNIDHI WATER", "JALNIDHI"], ["UPI"], ["water bill"]),
    Merchant("Agni LPG Distributors", "Utilities", ["AGNI LPG", "AGNI GAS AGENCY", "AGNI DISTRIBUTORS"], ["UPI"], ["cylinder"]),
    # Subscriptions
    Merchant("StreamNest", "Subscriptions", ["STREAMNEST", "STREAMNEST.TV", "STRMNEST"], ["Credit Card"], []),
    Merchant("TuneLoop Music", "Subscriptions", ["TUNELOOP", "TUNELOOP MUSIC", "TUNELOOP*PREMIUM"], ["Credit Card"], []),
    Merchant("SkyVault Cloud", "Subscriptions", ["SKYVAULT", "SKYVAULT CLOUD", "SKYVLT STORAGE"], ["Credit Card"], []),
    Merchant("IronCore Fitness", "Subscriptions", ["IRONCORE FITNESS", "IRONCORE GYM", "IRONCORE"], ["Auto-debit"], []),
    Merchant("PaperLeaf News", "Subscriptions", ["PAPERLEAF", "PAPERLEAF NEWS", "PAPRLEAF DIGITAL"], ["Credit Card"], []),
    Merchant("CodeForge Pro", "Subscriptions", ["CODEFORGE", "CODEFORGE PRO", "CODEFORGE*ANNUAL"], ["Credit Card"], []),
    # Shopping
    Merchant("Kartify", "Shopping", ["KARTIFY", "KARTIFY.IN", "KARTIFY ONLINE"], ["Credit Card", "UPI"], []),
    Merchant("StyleBazaar", "Shopping", ["STYLEBAZAAR", "STYLE BAZAAR", "STYLBZR"], ["Credit Card"], []),
    Merchant("ElectroHub", "Shopping", ["ELECTROHUB", "ELECTRO HUB", "ELCTROHUB DIGITAL"], ["Credit Card"], []),
    Merchant("HomeNest Decor", "Shopping", ["HOMENEST", "HOMENEST DECOR", "HOME NEST"], ["Credit Card", "UPI"], []),
    Merchant("Chappal Corner", "Shopping", ["CHAPPAL CORNER", "CHAPPALCORNER"], ["Debit Card", "UPI"], []),
    # Education
    Merchant("SkillSpring Online", "Education", ["SKILLSPRING", "SKILLSPRING ONLINE", "SKLSPRING"], ["Credit Card"], []),
    Merchant("Pustak Book Depot", "Education", ["PUSTAK BOOK DEPOT", "PUSTAK BOOKS", "PUSTAK"], ["UPI", "Debit Card"], ["books"]),
    Merchant("Lingua Academy", "Education", ["LINGUA ACADEMY", "LINGUA ACAD", "LINGUA"], ["UPI"], ["class fee", "french class"]),
    Merchant("CertiPro Exam Board", "Education", ["CERTIPRO", "CERTIPRO EXAM", "CERTIPRO EXAM BOARD"], ["Credit Card"], []),
    # Health
    Merchant("CareWell Chemist", "Health", ["CAREWELL CHEMIST", "CAREWELL", "CAREWEL CHMST"], ["UPI", "Debit Card"], ["medicines"]),
    Merchant("Sanjeevani Clinic", "Health", ["SANJEEVANI CLINIC", "SANJEEVANI", "DR SANJEEVANI CLNC"], ["UPI"], ["consultation"]),
    Merchant("ClearPath Diagnostics", "Health", ["CLEARPATH DIAGNOSTICS", "CLEARPATH LABS", "CLRPATH"], ["Credit Card", "UPI"], []),
    # Entertainment
    Merchant("Reelhouse Cinemas", "Entertainment", ["REELHOUSE CINEMAS", "REELHOUSE", "REELHSE CINE"], ["Credit Card", "Wallet"], []),
    Merchant("PlayArena Gaming", "Entertainment", ["PLAYARENA", "PLAYARENA GAMING", "PLAY ARENA"], ["Credit Card"], []),
    Merchant("LiveBeat Events", "Entertainment", ["LIVEBEAT", "LIVEBEAT EVENTS", "LIVEBEAT*TKT"], ["Credit Card"], []),
    # Insurance
    Merchant("SurakshaShield Health Insurance", "Insurance", ["SURAKSHASHIELD", "SURAKSHASHIELD HEALTH", "SRKSHA SHIELD"], ["Credit Card"], []),
    Merchant("Kavach Life Assurance", "Insurance", ["KAVACH LIFE", "KAVACH LIFE ASSURANCE", "KAVACH LA"], ["Auto-debit"], []),
    # Rent & Housing
    Merchant("R Venkatesh (Landlord)", "Rent & Housing", ["R VENKATESH", "RVENKATESH", "VENKATESH R"], ["IMPS"], ["rent", "house rent", ""]),
    Merchant("Greenwood Residency Owners Assn", "Rent & Housing", ["GREENWOOD RESIDENCY", "GREENWOOD ROA", "GRNWOOD RES ASSN"], ["UPI"], ["maintenance"]),
    # Cash
    Merchant("ATM MG Road", "Cash Withdrawal", ["ATM WDL MG ROAD", "NWD MG ROAD BLR", "ATM CASH MGROAD"], ["ATM"], []),
    Merchant("ATM Koramangala", "Cash Withdrawal", ["ATM WDL KORAMANGALA", "NWD KRMNGL", "ATM CASH KORAMANGALA"], ["ATM"], []),
    Merchant("ATM Indiranagar", "Cash Withdrawal", ["ATM WDL INDIRANAGAR", "NWD INDRNGR BLR"], ["ATM"], []),
    # Fees
    Merchant("Card Annual Fee", "Fees & Charges", ["ANNUAL FEE", "CARD ANNUAL FEE", "ANNUAL MEMBERSHIP FEE"], ["Credit Card"], []),
    Merchant("SMS Alert Charges", "Fees & Charges", ["SMS ALERT CHARGES", "SMS CHRGS", "SMS ALERT CHG"], ["Bank Charge"], []),
]}

METHOD_ACCOUNT = {
    "UPI": "SAV-001", "Debit Card": "SAV-001", "IMPS": "SAV-001", "NEFT": "SAV-001",
    "ATM": "SAV-001", "Bank Charge": "SAV-001", "Credit Card": "CC-001", "Wallet": "WAL-001",
}


class _Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.rows: list[dict] = []
        self._seq = 0

    # ---------------- random helpers ----------------
    def r(self) -> float:
        return float(self.rng.random())

    def choice(self, seq):
        return seq[int(self.rng.integers(0, len(seq)))]

    def ref(self, n: int = 12) -> str:
        return "".join(str(int(d)) for d in self.rng.integers(0, 10, n))

    def amount(self, mean: float, sigma: float = 0.35, lo: float = 20.0, integer: bool = False) -> float:
        val = max(lo, float(self.rng.lognormal(np.log(mean), sigma)))
        return float(round(val)) if integer else round(val, 2)

    def day_in(self, y: int, m: int, lo: int = 1, hi: int | None = None) -> date:
        last = calendar.monthrange(y, m)[1]
        hi = min(hi or last, last)
        return date(y, m, int(self.rng.integers(lo, hi + 1)))

    # ---------------- description noise ----------------
    def misspell(self, s: str) -> str:
        if len(s) < 5:
            return s
        i = int(self.rng.integers(1, len(s) - 2))
        op = int(self.rng.integers(0, 4))
        if op == 0:
            return s[:i] + s[i + 1:]                    # drop
        if op == 1:
            return s[:i] + s[i + 1] + s[i] + s[i + 2:]   # swap
        if op == 2:
            return s[:i] + s[i] + s[i:]                 # double
        return s[:i] + "".join(c for c in s[i:] if c not in "AEIOUaeiou")  # vowel drop

    def display(self, m: Merchant) -> str:
        d = self.choice(m.aliases)
        if self.r() < 0.12:
            d = self.misspell(d)
        if self.r() < 0.10 and len(d) > 9:
            d = d[: int(self.rng.integers(7, min(len(d), 14)))]
        return d

    def describe(self, m: Merchant, method: str) -> str:
        d = self.display(m)
        city = self.choice(CITIES)
        note = self.choice(m.notes) if (m.notes and self.r() < 0.35) else self.choice(UPI_NOTES_GENERIC)
        if method == "UPI":
            if self.r() < 0.06:  # ambiguous: no merchant information at all
                return self.choice([
                    f"UPI/DR/{self.ref()}/9{self.ref(9)}@{self.choice(UPI_HANDLES)}/{self.choice(UPI_NOTES_GENERIC)}",
                    f"UPI-PAYMENT-{self.ref()}",
                ])
            vpa = d.lower().replace(" ", "")[:10]
            return self.choice([
                f"UPI/DR/{self.ref()}/{d}/{self.choice(UPI_HANDLES)}/{note}",
                f"UPI-{d}-{vpa}@{self.choice(UPI_HANDLES)}-{self.ref()}-{note}",
                f"UPI/{self.ref()}/Paid to {d.title()}",
            ]).rstrip("/-")
        if method == "Debit Card":
            return self.choice([f"POS 4{self.ref(3)}XXXX{self.ref(4)} {d} {city}", f"PCD/{self.ref(4)}/{d}/{city}"]).strip()
        if method == "Credit Card":
            return self.choice([f"{d} {city} IN", f"{d}*{self.ref(6)}", f"ECOM PUR {d} {self.ref(8)}", f"{d} {city}"]).strip()
        if method == "Wallet":
            return self.choice([f"Paid to {d.title()}", f"{d.title()} order #{self.ref(7)}", f"Payment to {d.title()} via wallet"])
        if method == "Auto-debit":
            return self.choice([f"ACH D- {d}-{self.ref(9)}", f"SI {d} {self.ref(6)}", f"NACH DR {d}"])
        if method in ("IMPS", "NEFT"):
            return self.choice([f"IMPS/P2A/{self.ref()}/{d}/{note}", f"NEFT DR-FBNK0{self.ref(6)}-{d}-{note}"]).rstrip("/-")
        if method == "ATM":
            return f"{d} {self.ref(6)}"
        return d

    # ---------------- row emitters ----------------
    def add(self, dt: date, description: str, merchant: str, amount: float, ttype: str,
            account: str, category: str, method: str) -> None:
        self._seq += 1
        self.rows.append(dict(
            date=dt, description=description, merchant=merchant, amount=round(float(amount), 2),
            transaction_type=ttype, account_id=account, category=category,
            payment_method=method, _seq=self._seq,
        ))

    def spend(self, dt: date, mname: str, amount: float, method: str | None = None,
              refund_p: float = 0.0, partial_refund_p: float = 0.0) -> None:
        m = MERCHANTS[mname]
        method = method or self.choice(m.methods)
        acct = METHOD_ACCOUNT.get(method, "SAV-001")
        if method == "Auto-debit":  # card standing instructions vs bank NACH mandates
            acct = "CC-001" if mname in {"Fibernet Speedlink", "TeleWave Mobile"} else "SAV-001"
        if method in ("UPI", "Wallet", "IMPS"):
            amount = float(round(amount))
        self.add(dt, self.describe(m, method), m.name, -abs(amount), "expense", acct, m.category, method)
        if refund_p and self.r() < refund_p:
            rdt = dt + timedelta(days=int(self.rng.integers(3, 21)))
            if rdt <= END:
                ramt = abs(amount) if self.r() > partial_refund_p else round(abs(amount) * 0.5, 2)
                d = self.display(m)
                desc = self.choice([f"REFUND {d} {self.ref(8)}", f"REV-{d}-{self.ref(6)}", f"{d.title()} refund credited",
                                    f"CR REVERSAL {d}"])
                self.add(rdt, desc, m.name, ramt, "refund", acct, m.category, method)

    def transfer(self, dt: date, src: str, dst: str, amount: float, cat: str,
                 src_desc: str, dst_desc: str, method: str) -> None:
        self.add(dt, src_desc, "Own account transfer", -abs(amount), "transfer", src, cat, method)
        self.add(dt, dst_desc, "Own account transfer", abs(amount), "transfer", dst, cat, method)


def _months():
    y, m = START.year, START.month
    while (y, m) <= (END.year, END.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def _last_working_day(y: int, m: int) -> date:
    d = date(y, m, calendar.monthrange(y, m)[1])
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def generate(seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, dict]:
    """Return (transactions DataFrame, metadata dict). Deterministic for a given seed."""
    g = _Gen(seed)
    meta: dict = {"seed": seed, "start": START.isoformat(), "end": END.isoformat(), "accounts": ACCOUNTS,
                  "synthetic": True, "events": []}
    freelance_months = {(2025, 3), (2025, 6), (2025, 10), (2026, 1), (2026, 5)}

    for y, m in _months():
        mon = calendar.month_abbr[m].upper()
        yy = str(y)[2:]
        # ---------- income ----------
        salary = 92400.0 if (y, m) < (2026, 4) else 101640.0
        if (y, m) == (2025, 7):
            # July 2025 salary delayed into August -> July is a zero-income month.
            sal_date = date(2025, 8, 1)
            meta["events"].append("July 2025 salary credited on 2025-08-01 (zero-income month)")
        else:
            sal_date = _last_working_day(y, m)
        g.add(sal_date, g.choice([f"NEFT CR-NIMB0000123-NIMBUS TECHNOLOGIES PVT LTD-SALARY {mon}{yy}",
                                  f"SAL CR NIMBUS TECHNOLOGIES {mon} {y}",
                                  f"NIMBUS TECH PVT LTD SALARY FOR {mon}{yy}"]),
              "Nimbus Technologies Pvt Ltd (Employer)", salary, "income", "SAV-001", "Salary", "NEFT")
        if (y, m) == (2025, 10):
            g.add(date(2025, 10, 17), "NEFT CR-NIMB0000123-NIMBUS TECHNOLOGIES-FESTIVE BONUS",
                  "Nimbus Technologies Pvt Ltd (Employer)", 40000.0, "income", "SAV-001", "Salary", "NEFT")
        if (y, m) in freelance_months:
            g.add(g.day_in(y, m, 8, 25), f"UPI/CR/{g.ref()}/ORBIT DESIGN STUDIO/freelance invoice",
                  "Orbit Design Studio (Client)", float(round(g.rng.uniform(8000, 20000), -2)), "income",
                  "SAV-001", "Other Income", "UPI")
        if m in (3, 6, 9, 12):
            g.add(date(y, m, calendar.monthrange(y, m)[1]), g.choice(["INT.PD:01-%s-%s" % (mon, yy), "INTEREST CREDIT SB A/C"]),
                  "Bank Interest", round(float(g.rng.uniform(900, 1500)), 2), "income", "SAV-001", "Interest", "Bank Credit")
            g.add(date(y, m, calendar.monthrange(y, m)[1]), "INT.PD SB A/C XX2002",
                  "Bank Interest", round(float(g.rng.uniform(600, 1100)), 2), "income", "SAV-002", "Interest", "Bank Credit")
        if g.r() < 0.35 and (y, m) != (2025, 7):
            g.add(g.day_in(y, m, 5, 25), g.choice(["CASHBACK CREDITED", "REWARD CASHBACK CR"]), "Card Cashback",
                  float(round(g.rng.uniform(50, 400))), "income", "CC-001", "Other Income", "Bank Credit")

        # ---------- housing ----------
        rent = 22000.0 if (y, m) < (2025, 12) else 23500.0
        g.spend(g.day_in(y, m, 1, 3), "R Venkatesh (Landlord)", rent, "IMPS")
        if m in (1, 4, 7, 10):
            g.spend(g.day_in(y, m, 5, 12), "Greenwood Residency Owners Assn", 3000.0, "UPI")

        # ---------- utilities ----------
        season = {3: 1.6, 4: 1.9, 5: 1.8, 6: 1.3}.get(m, 1.0)
        g.spend(g.day_in(y, m, 10, 15), "Namma Power Distribution", round(950 * season * g.rng.uniform(0.9, 1.15), 0))
        g.spend(g.day_in(y, m, 3, 4), "Fibernet Speedlink", 799.0, "Auto-debit")
        g.spend(g.day_in(y, m, 18, 19), "TeleWave Mobile", 449.0, "Auto-debit")
        if m % 2 == 0:
            g.spend(g.day_in(y, m, 15, 22), "Jalnidhi Water Services", float(round(g.rng.uniform(320, 380))), "UPI")
        if m % 3 != 2:
            g.spend(g.day_in(y, m, 1, 28), "Agni LPG Distributors", float(g.choice([905, 918, 930, 945])), "UPI")

        # ---------- subscriptions ----------
        g.spend(g.day_in(y, m, 7, 7), "StreamNest", 499.0, "Credit Card")
        g.spend(g.day_in(y, m, 14, 14), "TuneLoop Music", 119.0, "Credit Card")
        if (y, m) >= (2025, 6):
            g.spend(g.day_in(y, m, 21, 21), "SkyVault Cloud", 130.0, "Credit Card")
        if (y, m) <= (2025, 9):
            g.spend(g.day_in(y, m, 2, 2), "IronCore Fitness", 1800.0, "Auto-debit")
        if (y, m) >= (2026, 2):
            g.spend(g.day_in(y, m, 9, 9), "PaperLeaf News", 149.0, "Credit Card")
        if m == 3:
            g.spend(date(y, 3, 12), "CodeForge Pro", 4999.0, "Credit Card")

        # ---------- insurance ----------
        g.spend(g.day_in(y, m, 5, 5), "Kavach Life Assurance", 1250.0, "Auto-debit")
        if m == 4:
            g.spend(date(y, 4, 20), "SurakshaShield Health Insurance", 18500.0 if y == 2025 else 19800.0, "Credit Card")

        # ---------- groceries ----------
        g.spend(g.day_in(y, m, 1, 5), "Gokul Dairy", float(g.choice([1740, 1800, 1860])), "UPI")
        for _ in range(int(g.rng.integers(4, 6))):
            g.spend(g.day_in(y, m), g.choice(["FreshBasket Mart", "DailyNeeds Supermart", "GreenLeaf Organics"]), g.amount(1500, 0.3))
        for _ in range(int(g.rng.integers(3, 7))):
            g.spend(g.day_in(y, m), g.choice(["Annapurna Kirana Store", "Sabzi Wala Ramesh"]), g.amount(350, 0.45, integer=True))

        # ---------- food & dining ----------
        food_mult = 1.35 if (y, m) in {(2025, 10), (2025, 12), (2026, 5)} else 1.0
        for _ in range(int(g.rng.integers(6, 11) * food_mult)):
            g.spend(g.day_in(y, m), g.choice(["Zappeat", "TiffinRush", "Zappeat"]), g.amount(380, 0.35), refund_p=0.05)
        for _ in range(int(g.rng.integers(2, 5) * food_mult)):
            g.spend(g.day_in(y, m), g.choice(["Spice Route Kitchen", "Cafe Mocha Bean", "Biryani Junction"]), g.amount(900, 0.45))
        for _ in range(int(g.rng.integers(4, 9))):
            g.spend(g.day_in(y, m), g.choice(["Udupi Sagar Tiffins", "Office Canteen Coop"]), g.amount(120, 0.4, integer=True))

        # ---------- transportation ----------
        for _ in range(int(g.rng.integers(5, 10))):
            g.spend(g.day_in(y, m), g.choice(["Rydo Cabs", "ZipAuto"]), g.amount(240, 0.45, integer=True))
        for _ in range(2):
            g.spend(g.day_in(y, m), "MetroLink Card Recharge", float(g.choice([500, 500, 1000])))
        for _ in range(int(g.rng.integers(1, 3))):
            g.spend(g.day_in(y, m), "Highway Fuels", g.amount(1200, 0.25))
        if g.r() < 0.3:
            g.spend(g.day_in(y, m), "CityPark Parking", float(g.choice([40, 60, 100])))
        if m in (5, 12) or (y, m) == (2025, 10):
            g.spend(g.day_in(y, m, 1, 20), "TrainTix Booking", g.amount(2400, 0.2))

        # ---------- shopping ----------
        shop_n = int(g.rng.integers(2, 5)) + (4 if (y, m) == (2025, 10) else 0)
        for _ in range(shop_n):
            mn = g.choice(["Kartify", "Kartify", "StyleBazaar", "HomeNest Decor", "Chappal Corner"])
            g.spend(g.day_in(y, m), mn, g.amount(1600, 0.6), refund_p=0.15 if mn in {"Kartify", "StyleBazaar"} else 0.0,
                    partial_refund_p=0.3)
        if g.r() < 0.25:
            g.spend(g.day_in(y, m), "ElectroHub", g.amount(2500, 0.5), refund_p=0.1)
        if (y, m) == (2025, 11):
            g.spend(date(2025, 11, 14), "ElectroHub", 68499.0, "Credit Card")
            meta["events"].append("2025-11-14 laptop purchase ₹68,499 at ElectroHub (largest expense)")

        # ---------- education ----------
        if (2025, 8) <= (y, m) <= (2026, 3):
            g.spend(g.day_in(y, m, 1, 6), "Lingua Academy", 2000.0, "UPI")
        if m in (2, 6, 9):
            g.spend(g.day_in(y, m), "SkillSpring Online", 3499.0, "Credit Card")
        if g.r() < 0.35:
            g.spend(g.day_in(y, m), "Pustak Book Depot", g.amount(800, 0.4, integer=True))
        if (y, m) == (2026, 2):
            g.spend(date(2026, 2, 6), "CertiPro Exam Board", 9500.0, "Credit Card")

        # ---------- health ----------
        for _ in range(int(g.rng.integers(0, 3))):
            g.spend(g.day_in(y, m), "CareWell Chemist", g.amount(450, 0.5, integer=True))
        if g.r() < 0.3:
            g.spend(g.day_in(y, m), "Sanjeevani Clinic", float(g.choice([500, 600, 800])))
        if g.r() < 0.15:
            g.spend(g.day_in(y, m), "ClearPath Diagnostics", g.amount(1800, 0.3))

        # ---------- entertainment ----------
        for _ in range(int(g.rng.integers(0, 3))):
            g.spend(g.day_in(y, m), "Reelhouse Cinemas", g.amount(600, 0.3))
        if g.r() < 0.2:
            g.spend(g.day_in(y, m), "PlayArena Gaming", g.amount(700, 0.3))
        if g.r() < 0.12:
            g.spend(g.day_in(y, m), "LiveBeat Events", g.amount(2500, 0.3))

        # ---------- cash & fees ----------
        for _ in range(int(g.rng.integers(1, 3))):
            g.spend(g.day_in(y, m), g.choice(["ATM MG Road", "ATM Koramangala", "ATM Indiranagar"]),
                    float(g.choice([1000, 2000, 3000, 5000])), "ATM")
        if m in (3, 6, 9, 12):
            g.spend(date(y, m, 28), "SMS Alert Charges", 17.70, "Bank Charge")
        if m == 8:
            g.spend(date(y, 8, 25), "Card Annual Fee", 589.82, "Credit Card")

        # ---------- transfers / investments ----------
        g.transfer(g.day_in(y, m, 2, 4), "SAV-001", "SAV-002", 5000.0, "Transfer",
                   g.choice([f"IMPS/P2A/{g.ref()}/SELF/OWN AC XX2002", "TRF TO OWN A/C XXXX2002", "SELF TRANSFER TO SAVINGS 2002"]),
                   g.choice(["IMPS CR FROM OWN A/C XXXX1001", "TRF FROM OWN A/C XX1001", "SELF TRANSFER RECEIVED"]), "IMPS")
        g.add(date(y, m, 10), g.choice(["ACH D- VRIKSHA MUTUAL FUND SIP", f"NACH DR VRIKSHA MF SIP {g.ref(8)}", "SIP VRIKSHA AMC"]),
              "Vriksha Mutual Fund (SIP)", -10000.0, "transfer", "SAV-001", "Investments", "Auto-debit")
        if (y, m) == (2025, 11):
            g.transfer(date(2025, 11, 13), "SAV-002", "SAV-001", 15000.0, "Transfer",
                       "TRF TO OWN A/C XXXX1001", "TRF FROM OWN A/C XX2002", "IMPS")

    # ---------- wallet top-ups: simulate wallet balance ----------
    wallet = sorted([r for r in g.rows if r["account_id"] == "WAL-001"], key=lambda r: (r["date"], r["_seq"]))
    bal = 600.0
    for r in wallet:
        if r["amount"] < 0 and bal + r["amount"] < 0:
            top = float(g.choice([1000, 2000, 2000, 3000]))
            while bal + r["amount"] + top < 0:
                top += 1000
            g.transfer(r["date"], "SAV-001", "WAL-001", top, "Transfer",
                       g.choice([f"UPI/DR/{g.ref()}/WALLETPAY TOPUP/self", "ADD MONEY TO WALLET", f"UPI-WALLET LOAD-{g.ref(10)}"]),
                       g.choice(["Added money from bank a/c XX1001", "Wallet top-up from linked bank", "Money added - bank"]), "UPI")
            # ensure the top-up sorts before the spend on the same day
            g.rows[-1]["_seq"] = r["_seq"] - 0.5
            g.rows[-2]["_seq"] = r["_seq"] - 0.6
            bal += top
        bal += r["amount"]

    # ---------- credit-card bill payments (full statement, paid next month) ----------
    cc = pd.DataFrame([r for r in g.rows if r["account_id"] == "CC-001" and r["transaction_type"] != "transfer"])
    cc["ym"] = cc["date"].map(lambda d: (d.year, d.month))
    stmt = cc.groupby("ym")["amount"].sum()
    opening = 21437.50  # statement from Dec 2024 (outside the data window)
    g.transfer(date(2025, 1, 6), "SAV-001", "CC-001", opening, "Credit Card Payment",
               "CC BILL PAY XX4321 NETBANKING", "PAYMENT RECEIVED - THANK YOU", "NEFT")
    for (y, m), total in stmt.items():
        due = -round(float(total), 2)
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        pay_date = date(ny, nm, int(g.rng.integers(5, 9)))
        if pay_date > END or due <= 0:
            continue
        g.transfer(pay_date, "SAV-001", "CC-001", due, "Credit Card Payment",
                   g.choice(["CC BILL PAY XX4321 NETBANKING", f"CREDIT CARD PAYMENT XXXX4321 {g.ref(6)}", "CARD DUES PAID XX4321"]),
                   g.choice(["PAYMENT RECEIVED - THANK YOU", "PAYMENT RECEIVED BBPS", "CC PAYMENT CREDIT"]), "NEFT")

    df = pd.DataFrame(g.rows).sort_values(["date", "_seq"], kind="mergesort").reset_index(drop=True)
    df["transaction_id"] = [f"TXN-{i:06d}" for i in range(1, len(df) + 1)]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["data_source"] = "SYNTHETIC"
    cols = ["transaction_id", "date", "description", "merchant", "amount", "transaction_type",
            "account_id", "category", "payment_method", "data_source"]
    df = df[cols]

    meta["n_rows"] = int(len(df))
    meta["recurring_merchants_by_construction"] = sorted([
        "R Venkatesh (Landlord)", "Namma Power Distribution", "Fibernet Speedlink", "TeleWave Mobile",
        "StreamNest", "TuneLoop Music", "SkyVault Cloud", "IronCore Fitness", "PaperLeaf News",
        "Kavach Life Assurance", "Gokul Dairy", "Lingua Academy",
        "Jalnidhi Water Services", "Greenwood Residency Owners Assn", "SMS Alert Charges",
    ])
    meta["recurring_note"] = ("Monthly except Jalnidhi Water Services (every 2 months) and Greenwood Residency "
                              "Owners Assn and SMS Alert Charges (quarterly). IronCore Fitness stopped after Sep 2025; Lingua Academy ran "
                              "Aug 2025-Mar 2026. CodeForge Pro is annual (2 occurrences) and therefore not included.")
    meta["merchants"] = {m.name: m.category for m in MERCHANTS.values()}
    return df, meta


def write_messy_example(df: pd.DataFrame, path: Path, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Produce a deliberately messy 'bank export' style CSV for ingestion demos/tests.

    Uses bank-style column names, dd/mm/yyyy dates, separate withdrawal/deposit columns,
    rupee-formatted strings, exact duplicates, a bad date, a missing amount, and a blank
    description. Only SAV-001 rows from two months are used.
    """
    rng = np.random.default_rng(seed + 7)
    sub = df[(df["account_id"] == "SAV-001") & (df["date"] >= "2026-05-01")].head(60).copy()
    out = pd.DataFrame({
        "Txn Date": pd.to_datetime(sub["date"]).dt.strftime("%d/%m/%Y"),
        "Narration": sub["description"],
        "Withdrawal Amt": sub["amount"].where(sub["amount"] < 0).abs().map(lambda v: "" if pd.isna(v) else f"₹{v:,.2f}"),
        "Deposit Amt": sub["amount"].where(sub["amount"] > 0).map(lambda v: "" if pd.isna(v) else f"{v:,.2f}"),
        "Account": "SAV-001",
    })
    dups = out.sample(3, random_state=int(rng.integers(0, 1000)))
    out = pd.concat([out, dups], ignore_index=True)
    out.loc[len(out)] = ["31/02/2026", "INVALID DATE ROW", "100.00", "", "SAV-001"]
    out.loc[len(out)] = ["15/05/2026", "MISSING AMOUNT ROW", "", "", "SAV-001"]
    out.loc[len(out)] = ["16/05/2026", "", "250.00", "", "SAV-001"]
    out.to_csv(path, index=False)
    return out


def write_template(path: Path) -> None:
    rows = [
        ["", "2026-01-05", "UPI/DR/123456789012/EXAMPLE GROCER/okfin/groceries", "Example Grocer", "-1250.00", "", "SAV-001", "", "UPI"],
        ["", "2026-01-31", "NEFT CR-EXAMPLE EMPLOYER-SALARY JAN26", "Example Employer", "85000.00", "income", "SAV-001", "Salary", "NEFT"],
        ["", "2026-02-06", "CC BILL PAY XX0000", "", "-15000.00", "transfer", "SAV-001", "Credit Card Payment", "NEFT"],
    ]
    cols = ["transaction_id", "date", "description", "merchant", "amount", "transaction_type", "account_id", "category", "payment_method"]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def write_all(out_dir: Path, seed: int = DEFAULT_SEED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df, meta = generate(seed)
    df.to_csv(out_dir / "synthetic_transactions.csv", index=False)
    with open(out_dir / "generation_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    write_messy_example(df, out_dir / "messy_upload_example.csv", seed)
    write_template(out_dir / "transactions_template.csv")
    return meta
