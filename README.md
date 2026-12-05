# Undervisited Radar

An offline program that reads one snapshot of Roblox game records and
ranks the games under 25,000 visits most likely to pass 100,000 visits
within the next 30 days.

For each test case it reads `/input/<id>.in` and writes
`/output/<id>.out` holding `{"ranked": [...]}` with at most 10 game ids,
likeliest breakout first. A snapshot with no credible candidate gets an
empty list.

The ranking comes from a ridge regression fitted on the 12 public
practice snapshots: it predicts each eligible game's 30-day visit gain
from the shape of its last 14 days (level, log-linear growth, spike
shape), its favorites share and session length as staying-power signals,
and snapshot-wide drift, then converts the prediction into a breakout
probability and picks the list length that maximises the expected score.

Run locally:

    python3 main.py /path/to/input_dir /path/to/output_dir

With no arguments it uses `/input` and `/output`, as the grader mounts
them. Pure Python 3 standard library, deterministic, no network.
