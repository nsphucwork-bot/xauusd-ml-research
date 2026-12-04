"""Post-hoc, descriptive: risk against the always-short benchmark and a rough power calculation.

Uses only committed files in results/. Usage: python posthoc_risk_power.py [repo_root]
"""
import csv
import json
import sys
from datetime import datetime
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
with open(root / "results" / "directional_decomposition.csv", encoding="utf-8") as f:
    rows = {(r["group"], r["side"]): r for r in csv.DictReader(f)}
chosen = json.loads((root / "results" / "chosen.json").read_text(encoding="utf-8"))

bh = rows[("buy_and_hold", "long")]
window_bars = float(bh["avg_holding_bars"])

print("Risk (USD per ounce, closed trades)")
for label, key in (("Strategy", ("strategy", "all")), ("Always short", ("always_short", "all")),
                   ("Always long", ("always_long", "all"))):
    r = rows[key]
    n, total = int(r["trades"]), float(r["total_net"])
    dd = -float(r["pnl_in_max_drawdown"])
    held = n * float(r["avg_holding_bars"])
    print(f"{label}: trades={n} net/trade={float(r['net_per_trade']):.3f} total={total:.1f} "
          f"maxDD={dd:.1f} total/DD={total / dd:.2f} PF={float(r['profit_factor']):.2f} "
          f"bars_held={held:.0f} time_in_market={held / window_bars:.1%} net/bar={total / held:.3f}")
m = rows[("matched_entries_all_short", "short")]
print(f"Strategy entries, all forced short: total={float(m['total_net']):.1f} "
      f"net/trade={float(m['net_per_trade']):.3f}")

z = NormalDist().inv_cdf
n_obs = chosen["test_trades"]
lo, hi = chosen["net_ci"]
se = (hi - lo) / (2 * z(0.975))
sd = se * sqrt(n_obs)
days = (datetime.fromisoformat(bh["end"]) - datetime.fromisoformat(bh["start"])).total_seconds() / 86400
per_month = n_obs / days * 365.25 / 12
k = z(0.975) + z(0.80)
print(f"\nPower: SE={se:.3f} effective_sd={sd:.2f} window_days={days:.1f} trades/month={per_month:.1f}")
for delta in (0.5, 1, 2, 3, 5):
    n = ceil((k * sd / delta) ** 2)
    print(f"delta={delta}: trades={n} months={n / per_month:.1f}")
print(f"Smallest effect detectable with 80% power at 200 trades: {k * sd / sqrt(200):.2f}")
