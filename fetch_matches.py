import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API = "https://api.deadlock-api.com/v1/matches/metadata"
FIRST_ID = 105_000_000
LAST_ID = 105_299_999
MINIMUM_MATCHES = 10_000
TARGET_MATCHES = 15_000
BATCH_SIZE = 500
OUTPUT = Path(__file__).resolve().parent / "data" / "deadlock_matches.csv"
FIELDS = ("match_id", "start_time", "winning_team", "team0_heroes",
          "team1_heroes", "fallback_hero_count")


def fetch_page(first_id):
    params = {
        "include_info": "true", "include_player_info": "true",
        "match_mode": "ranked", "game_mode": "normal",
        "min_match_id": first_id, "max_match_id": LAST_ID,
        "order_by": "match_id", "order_direction": "asc", "limit": BATCH_SIZE,
    }
    request = Request(f"{API}?{urlencode(params)}",
                      headers={"User-Agent": "DeadlockLineupCourseProject/1.0"})
    try:
        with urlopen(request, timeout=45) as response:
            matches = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return []
        retry_after = error.headers.get("Retry-After")
        detail = f" Retry after {retry_after}." if retry_after else ""
        raise RuntimeError(f"The match API returned HTTP {error.code}.{detail}") from error
    if not isinstance(matches, list):
        raise ValueError("Expected the match API to return a JSON array.")
    return matches


def team_number(value):
    return {"0": 0, "1": 1, "team0": 0, "team1": 1}.get(
        str(value).lower().replace("_", "")
    )


def utc_timestamp(value):
    if isinstance(value, (int, float)) or str(value).isdigit():
        return datetime.fromtimestamp(int(value), timezone.utc)
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp.astimezone(timezone.utc)


def to_csv_row(match):
    outcome = str(match["match_outcome"]).lower().replace("_", "")
    winner = team_number(match["winning_team"])
    if outcome not in {"0", "teamwin"} or winner is None:
        return None

    lineups = {0: [], 1: []}
    fallback_count = 0
    for player in match["players"] or []:
        side = team_number(player["team"])
        if side is None:
            continue
        pregame_hero = int(player.get("pregame_hero_id") or 0)
        hero = pregame_hero or int(player.get("hero_id") or 0)
        if hero <= 0:
            return None
        fallback_count += pregame_hero == 0
        lineups[side].append(hero)

    if any(len(heroes) != 6 or len(set(heroes)) != 6 for heroes in lineups.values()):
        return None
    return (
        int(match["match_id"]), utc_timestamp(match["start_time"]).isoformat(),
        winner, "|".join(map(str, sorted(lineups[0]))),
        "|".join(map(str, sorted(lineups[1]))), fallback_count,
    )


def main():
    rows = {}
    cursor = FIRST_ID
    while cursor <= LAST_ID and len(rows) < TARGET_MATCHES:
        print(f"Requesting matches from ID {cursor:,}...", flush=True)
        matches = fetch_page(cursor)
        if not matches:
            break
        match_ids = [int(match["match_id"]) for match in matches]
        if match_ids != sorted(match_ids) or match_ids[0] < cursor or match_ids[-1] > LAST_ID:
            raise ValueError("The API returned match IDs outside the requested order or range.")
        for match in matches:
            row = to_csv_row(match)
            if row:
                rows[row[0]] = row
        print(f"{len(rows):,} complete unique matches collected.", flush=True)
        cursor = match_ids[-1] + 1

    if len(rows) < MINIMUM_MATCHES:
        raise RuntimeError(
            f"Found {len(rows):,} complete matches in the selected ID range. "
            f"At least {MINIMUM_MATCHES:,} are needed. No CSV was replaced."
        )

    ordered = sorted(rows.values(), key=lambda row: (row[1], row[0]))[:TARGET_MATCHES]
    OUTPUT.parent.mkdir(exist_ok=True)
    temporary = OUTPUT.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(ordered)
    temporary.replace(OUTPUT)
    print(f"Wrote {len(ordered):,} unique matches to {OUTPUT}")
    print(f"Match dates (UTC): {ordered[0][1]} to {ordered[-1][1]}")


if __name__ == "__main__":
    try:
        main()
    except (URLError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Export stopped. {error}") from error
