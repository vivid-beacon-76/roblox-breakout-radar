"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from every file in /input and writes a
ranked shortlist of at most 10 eligible game ids (visits under 25,000) to
/output, most likely to pass 100,000 total visits within 30 days first.

Model: a ridge regression fitted on the 12 public practice snapshots
predicts each eligible game's log1p(visits gained over the next 30 days)
from its trailing 14 days of daily visits, its favorites share and its
average session length, plus snapshot-wide drift features.  A normal
tail probability turns the predicted gain into P(final total >= 100k).
Picks are the highest-probability games; the list length maximises the
expected contest score, and a snapshot whose best candidate is too weak
gets an empty list (some weeks nothing breaks out).
"""

import json
import math
import os
import sys

# Ridge fit on the practice snapshots (eligible games only, lambda 3).
MU = [4.750243, 4.727516, 4.767969, 0.019496, 0.013751, 0.046987, 0.052467, 13.89871, 3.651685, 8.060291, 2.070771, 11.931613, 0.455682, 0.303625, 0.001931, 0.867821, 5.790997, 1.009326, 5.243498, 8.149041, 8.287468, 8.234207, 0.724381, 0.712283, 0.001402, 0.281724, 0.985296, 0.018085, 0.12305, 0.010916, 0.029889, 0.131148, 0.000587, 0.009538, 0.006385]
SD = [1.56017, 1.571009, 1.549517, 0.100272, 0.160575, 0.606274, 0.029847, 7.748136, 1.480906, 1.31499, 2.740095, 4.02776, 0.193915, 0.227294, 0.18544, 0.8429, 1.573843, 0.291322, 1.677768, 1.693532, 1.853991, 1.771849, 0.163645, 0.149715, 0.020548, 0.149856, 0.064162, 0.026245, 0.054701, 0.060077, 0.159987, 0.611345, 0.00219, 0.035301, 0.102469]
W = [1.255808, 1.383664, -0.577076, -0.283437, 0.575623, -0.270943, 0.106922, 0.095479, -0.068993, -0.042083, 0.056567, 0.1863, 0.095124, -0.230821, -0.653313, -0.083299, -0.40357, -0.146882, -0.71696, 0.047342, 0.269682, 0.221649, 0.166094, -0.028985, -0.080331, -0.047481, 0.02837, -0.008138, 0.06468, 0.085467, 0.092239, -0.044394, 0.102313, -0.033069, 0.128149]
INTERCEPT = 8.00947
SIGMA = 0.611484
TOP_P_MIN = 0.46
T_FLOOR = 3.5
TARGET = 100000
ELIGIBLE_UNDER = 25000


def slope_of(xs, width=10):
    tail = xs[-width:]
    n = len(tail)
    if n < 3:
        return 0.0
    ys = [math.log(max(1.0, float(x))) for x in tail]
    mean_i = (n - 1) / 2.0
    mean_y = sum(ys) / n
    num = sum((i - mean_i) * (y - mean_y) for i, y in enumerate(ys))
    den = sum((i - mean_i) ** 2 for i in range(n))
    return num / den if den else 0.0


def projected_gain(level, slope, cap, half_life, days=30):
    growth = max(-0.05, min(cap, slope))
    current = level
    total = 0.0
    for k in range(1, days + 1):
        factor = 1.0 + growth * (0.5 ** ((k - 1) / half_life))
        current = level * factor if k == 1 else current * factor
        total += current
    return total


def game_features(game):
    daily = [float(x) for x in game["daily_visits"]]
    pos = [x for x in daily if x > 0] or [0.0]
    last1 = pos[-1]
    last3 = sum(pos[-3:]) / len(pos[-3:])
    last7 = sum(pos[-7:]) / len(pos[-7:])
    prev = pos[:-3]
    prev3 = sum(prev[-3:]) / len(prev[-3:]) if prev else last3
    s_all = slope_of(pos)
    s_recent = slope_of(pos, 6)
    s_early = slope_of(pos[:-5]) if len(pos) > 7 else s_all
    if len(pos) > 1:
        logs = [math.log(max(1.0, x)) for x in pos]
        diffs = [logs[i + 1] - logs[i] for i in range(len(logs) - 1)]
    else:
        diffs = [0.0]
    frac_up = sum(1 for d in diffs if d > 0) / len(diffs)
    if len(diffs) > 1:
        mean_d = sum(diffs) / len(diffs)
        diff_std = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / len(diffs))
    else:
        diff_std = 0.0
    fav_share = game["favorites"] / max(1, game["visits"])
    session = float(game["avg_session_min"])
    need = max(1, TARGET - game["visits"])
    pg1 = projected_gain(last3, s_all, 0.05, 12)
    pg2 = projected_gain(last3, s_all, 0.10, 20)
    pg3 = projected_gain(last3, s_recent, 0.10, 12)
    feats = [
        math.log1p(last3),
        math.log1p(last1),
        math.log1p(last7),
        s_all,
        s_recent,
        math.log(max(0.05, last3 / max(1.0, prev3))),
        fav_share,
        session,
        math.log1p(game["days_since_release"]),
        math.log1p(game["visits"]),
        max(pos) / max(1.0, last3),
        float(len(pos)),
        frac_up,
        diff_std,
        s_recent - s_early,
        fav_share * session,
        math.log1p(sum(pos[-3:])),
        last1 / max(1.0, last3),
        math.log1p(max(pos)),
        math.log1p(pg1),
        math.log1p(pg2),
        math.log1p(pg3),
        math.log1p(pg2) / math.log1p(need),
        math.log1p(pg1) / math.log1p(need),
    ]
    return feats, s_all


def snapshot_features(games):
    slopes = []
    ratios = []
    for game in games:
        pos = [float(x) for x in game["daily_visits"] if x > 0]
        if len(pos) >= 5:
            slopes.append(slope_of(pos))
            last3 = sum(pos[-3:]) / 3.0
            prev = pos[:-3]
            prev3 = sum(prev[-3:]) / len(prev[-3:]) if prev else last3
            ratios.append(last3 / max(1.0, prev3))
    if not slopes:
        return [0.0, 0.0, 1.0, 0.0, 0.0]
    ordered = sorted(slopes)
    n = len(ordered)
    median_slope = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    share_growing = sum(1 for s in slopes if s > 0.03) / n
    ordered_r = sorted(ratios)
    m = len(ordered_r)
    median_ratio = ordered_r[m // 2] if m % 2 else (ordered_r[m // 2 - 1] + ordered_r[m // 2]) / 2.0
    mean_slope = sum(slopes) / n
    p90_slope = ordered[min(n - 1, int(0.9 * n))]
    return [median_slope, share_growing, median_ratio, mean_slope, p90_slope]


def breakout_probability(game, snap_feats):
    feats, s_all = game_features(game)
    fav_share = feats[6]
    session = feats[7]
    extra = [
        s_all * fav_share * 10.0,
        s_all * session / 10.0,
        feats[3] * feats[0],
        s_all * snap_feats[0],
        s_all * snap_feats[1],
        feats[0] * snap_feats[0],
    ]
    full = feats + list(snap_feats) + extra
    log_gain = INTERCEPT
    for i, value in enumerate(full):
        log_gain += W[i] * (value - MU[i]) / SD[i]
    need = max(1, TARGET - game["visits"])
    z = (math.log1p(need) - log_gain) / max(0.3, SIGMA)
    return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))


def rank_snapshot(snapshot):
    games = snapshot["games"]
    snap_feats = snapshot_features(games)
    candidates = []
    for game in games:
        if game["visits"] >= ELIGIBLE_UNDER:
            continue
        prob = breakout_probability(game, snap_feats)
        candidates.append((prob, game["id"]))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    if not candidates or candidates[0][0] < TOP_P_MIN:
        return []
    total_prob = sum(p for p, _ in candidates)
    effective_t = max(total_prob, T_FLOOR)
    denom_ranks = min(10, int(round(effective_t)))
    best_len = 1
    best_value = -1.0
    max_len = min(10, len(candidates))
    for length in range(1, max_len + 1):
        numerator = sum(candidates[i][0] / math.log2(i + 2) for i in range(length))
        denom = sum(1.0 / math.log2(i + 2) for i in range(max(length, denom_ranks)))
        value = numerator / denom if denom else 0.0
        if value > best_value:
            best_value = value
            best_len = length
    return [game_id for _, game_id in candidates[:best_len]]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    ranked = rank_snapshot(snapshot)
    # Final safeguard: an answer naming an ineligible, unknown or repeated
    # id fails the whole test, so re-check every pick against the snapshot.
    eligible_ids = {g["id"] for g in snapshot["games"] if g["visits"] < ELIGIBLE_UNDER}
    seen = set()
    safe_ranked = []
    for game_id in ranked:
        if game_id in eligible_ids and game_id not in seen:
            seen.add(game_id)
            safe_ranked.append(game_id)
    payload = json.dumps({"ranked": safe_ranked[:10]}) + "\n"
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(payload)
    os.chmod(out_path, 0o644)


def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "/input"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            process_file(os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
