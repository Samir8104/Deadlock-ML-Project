import csv
from bisect import bisect_right
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parent
MATCHES_CSV = PROJECT / "data" / "deadlock_matches.csv"
FIGURES = PROJECT / "figures"
ICON_CACHE = MATCHES_CSV.parent / "hero_minimap_icons"
ICON_BASE_URL = (
    "https://media.githubusercontent.com/media/0xThiagoAmaral/"
    "deadlock-open-assets/main/images/deadlock/heroes_minimap/"
)
TEAM_NAMES = {0: "Hidden King", 1: "Archmother"}

# Hero IDs in the September 2026 sample: https://deadlock.wiki/Heroes_by_release
HERO_NAMES = {
    1: "Infernus",
    2: "Seven",
    3: "Vindicta",
    4: "Lady Geist",
    6: "Abrams",
    7: "Wraith",
    8: "McGinnis",
    10: "Paradox",
    11: "Dynamo",
    12: "Kelvin",
    13: "Haze",
    14: "Holliday",
    15: "Bebop",
    16: "Calico",
    17: "Grey Talon",
    18: "Mo & Krill",
    19: "Shiv",
    20: "Ivy",
    25: "Warden",
    27: "Yamato",
    31: "Lash",
    35: "Viscous",
    50: "Pocket",
    52: "Mirage",
    58: "Vyper",
    60: "Sinclair",
    63: "Mina",
    64: "Drifter",
    65: "Venator",
    66: "Victor",
    67: "Paige",
    69: "The Doorman",
    72: "Billy",
    76: "Graves",
    77: "Apollo",
    79: "Rem",
    80: "Silver",
    81: "Celeste",
}


def load_matches(path=MATCHES_CSV):
    with path.open(encoding="utf-8-sig", newline="") as file:
        matches = list(csv.DictReader(file))
    for match in matches:
        match["match_id"] = int(match["match_id"])
        match["start_time"] = datetime.fromisoformat(
            match["start_time"].replace("Z", "+00:00")
        )
    return matches


def split_by_time(matches):
    ordered = sorted(matches, key=lambda match: (match["start_time"], match["match_id"]))
    timestamps = [match["start_time"] for match in ordered]
    train_target = len(ordered) * 70 // 100
    validation_target = len(ordered) * 85 // 100
    if not train_target < validation_target < len(ordered) or train_target == 0:
        raise ValueError("The CSV has too few matches to create three time splits.")

    # Keep any matches tied at a boundary in the earlier split.
    train_end = bisect_right(timestamps, timestamps[train_target - 1])
    validation_end = bisect_right(timestamps, timestamps[validation_target - 1])
    if not train_end < validation_end < len(ordered):
        raise ValueError("Tied timestamps leave an empty validation or test split.")
    return ordered[:train_end], ordered[train_end:validation_end], ordered[validation_end:]


def count_training_matches(matches):
    heroes = Counter()
    wins = Counter()
    for match in matches:
        heroes.update(map(int, match["team0_heroes"].split("|")))
        heroes.update(map(int, match["team1_heroes"].split("|")))
        wins[int(match["winning_team"])] += 1
    return heroes, wins


def load_hero_icon(hero_id):
    from PIL import Image

    name = HERO_NAMES.get(hero_id)
    if name is None:
        return None
    filename = "vampirebat" if hero_id == 63 else name.lower().replace("&", "and").replace(" ", "_")
    cached = ICON_CACHE / f"{hero_id}.png"
    try:
        if cached.exists():
            with Image.open(cached) as image:
                return image.convert("RGBA")
        with urlopen(f"{ICON_BASE_URL}{filename}.png", timeout=5) as response:
            with Image.open(BytesIO(response.read())) as image:
                icon = image.convert("RGBA")
        icon.thumbnail((64, 64))
        ICON_CACHE.mkdir(parents=True, exist_ok=True)
        icon.save(cached)
        return icon
    except OSError:
        print(f"Portrait unavailable for {name}.")
        return None


def plot_hero_picks(plt, heroes, match_count):
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    most_picked = sorted(heroes.items(), key=lambda entry: (-entry[1], entry[0]))[:12]
    labels = [
        HERO_NAMES.get(hero_id, f"Unknown hero (ID {hero_id})")
        for hero_id, _ in most_picked
    ]
    counts = [count for _, count in most_picked]

    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    bars = ax.barh(labels, counts, color="#20758a")
    ax.tick_params(axis="y", pad=32, length=0)
    for index, (hero_id, _) in enumerate(most_picked):
        icon = load_hero_icon(hero_id)
        if icon is None:
            continue
        portrait = OffsetImage(icon, zoom=22 / max(icon.size))
        ax.add_artist(AnnotationBbox(
            portrait, (0, index), xycoords=ax.get_yaxis_transform(),
            xybox=(-5, 0), boxcoords="offset points", box_alignment=(1, 0.5),
            frameon=False, annotation_clip=False,
        ))
    ax.invert_yaxis()
    ax.set_title(f"Most picked heroes | {match_count:,} training matches", loc="left")
    ax.set_xlabel("Number of picks across both teams")
    ax.set_xlim(0, max(counts) * 1.17)
    ax.bar_label(bars, fmt=lambda count: f"{count:,.0f}", padding=4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(FIGURES / "training_hero_pick_frequency.png", dpi=220)
    plt.close(fig)


def plot_team_wins(plt, wins, match_count):
    totals = [wins[team] for team in TEAM_NAMES]
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    bars = ax.bar(list(TEAM_NAMES.values()), totals, color=["#a64b27", "#20758a"], width=0.52)
    ax.set_title(f"Winning team | {match_count:,} training matches", loc="left")
    ax.set_ylabel("Matches won")
    ax.set_ylim(0, max(totals) * 1.2)
    labels = [f"{count:,} ({count / match_count:.1%})" for count in totals]
    ax.bar_label(bars, labels=labels, padding=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIGURES / "training_team_wins.png", dpi=220)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    training, validation, test = split_by_time(load_matches())
    heroes, wins = count_training_matches(training)
    FIGURES.mkdir(exist_ok=True)
    plot_hero_picks(plt, heroes, len(training))
    plot_team_wins(plt, wins, len(training))

    print(f"Matches | training: {len(training):,} | validation: {len(validation):,} | test: {len(test):,}")
    print(f"Training hero IDs: {len(heroes)} ({2 * len(heroes)} candidate team/hero features)")
    win_summary = " | ".join(f"{name}: {wins[team]:,}" for team, name in TEAM_NAMES.items())
    print(f"Training wins | {win_summary}")
    print(f"Saved both charts to {FIGURES}")


if __name__ == "__main__":
    main()
