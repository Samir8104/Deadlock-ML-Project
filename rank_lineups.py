from collections import Counter

import numpy as np

from explore_matches import FIGURES, HERO_NAMES, load_matches
from train_logistic import encode_lineups, fit_logistic, sigmoid


PANEL_SIZE = 2048
SEED = 42
MIN_OBSERVED_MATCHES = 5


def lineup_records(matches):
    appearances = []
    wins = Counter()
    for match in matches:
        lineups = [
            tuple(sorted(map(int, match[f"team{side}_heroes"].split("|"))))
            for side in (0, 1)
        ]
        appearances.extend(lineups)
        wins[lineups[int(match["winning_team"])]] += 1
    return appearances, Counter(appearances), wins


def lineup_indicators(lineups, hero_ids):
    columns = {hero_id: column for column, hero_id in enumerate(hero_ids)}
    features = np.zeros((len(lineups), len(hero_ids)))
    for row, lineup in enumerate(lineups):
        for hero in lineup:
            features[row, columns[hero]] = 1
    return features


def rank_lineups(matches, appearances, candidates):
    hero_ids = sorted({hero for lineup in candidates for hero in lineup})
    if len(hero_ids) > 64:
        raise ValueError("Opponent eligibility supports up to 64 distinct heroes.")
    features, labels = encode_lineups(matches, hero_ids)
    weights, intercept = fit_logistic(features, labels)
    candidate_features = lineup_indicators(candidates, hero_ids)
    rng = np.random.default_rng(SEED)
    opponent_indices = rng.choice(len(appearances), PANEL_SIZE, replace=False)
    opponent_features = lineup_indicators(
        [appearances[index] for index in opponent_indices], hero_ids
    )

    side0, side1 = np.split(weights, 2)
    opponent0 = opponent_features @ side0
    opponent1 = opponent_features @ side1
    candidate0 = candidate_features @ side0
    candidate1 = candidate_features @ side1
    bits = np.left_shift(np.uint64(1), np.arange(len(hero_ids), dtype=np.uint64))
    opponent_masks = opponent_features.astype(np.uint64) @ bits
    candidate_masks = candidate_features.astype(np.uint64) @ bits

    ranking = []
    for start in range(0, len(candidates), 256):
        batch = slice(start, start + 256)
        eligible = (candidate_masks[batch, None] & opponent_masks[None, :]) == 0
        as_side0 = sigmoid(-(candidate0[batch, None] + opponent1 + intercept))
        as_side1 = sigmoid(candidate1[batch, None] + opponent0 + intercept)
        counts = eligible.sum(axis=1)
        totals = ((as_side0 + as_side1) * eligible).sum(axis=1)
        for lineup, total, count in zip(candidates[batch], totals, counts):
            if count:
                ranking.append((lineup, float(total / (2 * count)), int(count)))
    return sorted(ranking, key=lambda entry: (-entry[1], entry[0]))


def names(lineup):
    return [HERO_NAMES.get(hero, f"Hero {hero}") for hero in lineup]


def plot_rankings(plt, ranking, picks, wins):
    rows = ranking[:6]
    labels = [" / ".join(names(lineup)[:3]) + "\n" + " / ".join(names(lineup)[3:])
              for lineup, _, _ in rows]
    scores = [100 * score for _, score, _ in rows]
    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    fig.set_facecolor("#fbf5e7")
    ax.set_facecolor("#fbf5e7")
    bars = ax.barh(labels, scores, color="#906038")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.axvline(50, color="#6a584a", linestyle="--", linewidth=1)
    ax.set_title("Highest-ranked observed lineups", loc="left")
    ax.set_xlabel("Model-estimated win rate against eligible opponents (%)")
    ax.bar_label(
        bars,
        labels=[f"{score:.2f}% | observed {wins[lineup]}/{picks[lineup]}"
                for (lineup, _, _), score in zip(rows, scores)],
        padding=4,
        fontsize=9,
    )
    fig.savefig(FIGURES / "lineup_win_rates.png", dpi=220)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    matches = load_matches()
    appearances, picks, wins = lineup_records(matches)
    observed = sorted(
        (lineup for lineup in picks if picks[lineup] >= MIN_OBSERVED_MATCHES),
        key=lambda lineup: (-wins[lineup] / picks[lineup], -picks[lineup], lineup),
    )
    print(f"{len(matches):,} matches | {len(picks):,} distinct lineups | "
          f"{sum(count == 1 for count in picks.values()):,} appeared once.")
    print(f"Observed win rates (at least {MIN_OBSERVED_MATCHES} appearances):")
    for lineup in observed[:6]:
        print(f"{wins[lineup] / picks[lineup]:.1%} ({wins[lineup]}/{picks[lineup]}) "
              f"| {', '.join(names(lineup))}")

    ranking = rank_lineups(matches, appearances, sorted(picks))
    print(f"\nModel ranking ({len(ranking):,} lineups, {PANEL_SIZE:,} sampled opponent appearances):")
    for lineup, rate, opponents in ranking[:6]:
        print(f"{rate:.2%} estimated | observed {wins[lineup]}/{picks[lineup]} "
              f"| {opponents:,} eligible opponents | {', '.join(names(lineup))}")
    FIGURES.mkdir(exist_ok=True)
    plot_rankings(plt, ranking, picks, wins)


if __name__ == "__main__":
    main()
