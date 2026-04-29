"""
Parse Cricsheet YAML files into matches.parquet and balls.parquet.

Usage:
    python src/parse_cricsheet.py \
        --odi-dir data/raw/odis \
        --t20-dir data/raw/t20s \
        --out data/parsed/

Cricsheet YAML schema reference: https://cricsheet.org/format/
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm


def parse_yaml_match(path: Path) -> dict | None:
    """Parse one Cricsheet YAML file. Returns None if format unsupported."""
    with open(path, "r") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError:
            return None

    info = data.get("info", {})
    fmt = info.get("match_type")
    if fmt not in ("ODI", "T20"):
        return None

    # Match-level metadata
    match_id = path.stem
    teams = info.get("teams", [None, None])
    gender = info.get("gender", "male")
    venue = info.get("venue", "")
    dates = info.get("dates", [])
    date = pd.to_datetime(dates[0]) if dates else pd.NaT

    outcome = info.get("outcome", {})
    winner = outcome.get("winner")

    # Innings/balls
    balls = []
    for innings_idx, innings_block in enumerate(data.get("innings", []), start=1):
        # YAML structure varies between schema versions
        if isinstance(innings_block, dict):
            inn_data = next(iter(innings_block.values()))
        else:
            inn_data = innings_block
        batting_team = inn_data.get("team")
        deliveries = inn_data.get("deliveries", [])
        for ball_idx, delivery in enumerate(deliveries, start=1):
            ball_key, ball = next(iter(delivery.items()))
            over = int(float(ball_key))
            ball_in_over = round((float(ball_key) - over) * 10) - 1
            runs = ball.get("runs", {})
            wicket = 1 if "wicket" in ball or "wickets" in ball else 0
            balls.append({
                "match_id": match_id,
                "format": fmt,
                "innings": innings_idx,
                "batting_team": batting_team,
                "over": over,
                "ball_in_over": ball_in_over,
                "ball_in_innings": ball_idx,
                "batter": ball.get("batter") or ball.get("batsman"),
                "bowler": ball.get("bowler"),
                "runs_batter": runs.get("batter", runs.get("batsman", 0)),
                "runs_total": runs.get("total", 0),
                "extras": runs.get("extras", 0),
                "wicket": wicket,
            })

    return {
        "match_meta": {
            "match_id": match_id, "format": fmt, "date": date,
            "venue": venue, "team1": teams[0] if len(teams) > 0 else None,
            "team2": teams[1] if len(teams) > 1 else None,
            "winner": winner, "gender": gender,
        },
        "balls": balls,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--odi-dir", type=Path, required=True)
    p.add_argument("--t20-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    all_files = sorted(list(args.odi_dir.glob("*.yaml")) + list(args.t20_dir.glob("*.yaml")))
    print(f"Found {len(all_files):,} YAML files")

    matches, all_balls = [], []
    for path in tqdm(all_files, desc="Parsing"):
        result = parse_yaml_match(path)
        if result is None:
            continue
        matches.append(result["match_meta"])
        all_balls.extend(result["balls"])

    matches_df = pd.DataFrame(matches)
    balls_df = pd.DataFrame(all_balls)

    # Compute cumulative runs/wickets per innings
    balls_df = balls_df.sort_values(["match_id", "innings", "ball_in_innings"]).reset_index(drop=True)
    grp = balls_df.groupby(["match_id", "innings"])
    balls_df["cum_runs"] = grp["runs_total"].cumsum()
    balls_df["cum_wickets"] = grp["wicket"].cumsum()

    matches_df.to_parquet(args.out / "matches.parquet", index=False)
    balls_df.to_parquet(args.out / "balls.parquet", index=False)

    print(f"\nMatches parsed: {len(matches_df):,}")
    print(f"Balls parsed:   {len(balls_df):,}")
    print(f"\nFormat breakdown:\n{matches_df['format'].value_counts().to_string()}")
    print(f"\nGender breakdown:\n{matches_df['gender'].value_counts().to_string()}")
    print(f"\nDate range: {matches_df['date'].min().date()} to {matches_df['date'].max().date()}")


if __name__ == "__main__":
    main()
