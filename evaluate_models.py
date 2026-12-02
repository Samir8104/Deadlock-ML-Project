from dataclasses import dataclass
from math import isqrt

import numpy as np

from explore_matches import count_training_matches, load_matches, split_by_time
from train_logistic import encode_lineups, fit_logistic, print_metrics, roc_auc, sigmoid


SEED = 42
TREES = 100
MIN_LEAF = 20
DEPTHS = (6, 10, 14)


@dataclass
class Node:
    probability: float
    feature: int | None = None
    absent: "Node | None" = None
    present: "Node | None" = None


def fit_forest(features, labels, max_depth):
    rng = np.random.default_rng(SEED)
    candidate_count = isqrt(features.shape[1])

    def grow(rows, depth):
        outcomes = labels[rows]
        positive = outcomes.sum()
        leaf = Node(float(positive / len(rows)))
        if depth == max_depth or len(rows) < 2 * MIN_LEAF or positive in (0, len(rows)):
            return leaf

        candidates = rng.choice(features.shape[1], candidate_count, replace=False)
        values = features[np.ix_(rows, candidates)]
        present_count = values.sum(axis=0)
        absent_count = len(rows) - present_count
        valid = (present_count >= MIN_LEAF) & (absent_count >= MIN_LEAF)
        if not valid.any():
            return leaf

        present_positive = values.T @ outcomes
        absent_positive = positive - present_positive
        # For binary outcomes, this score increases as weighted Gini impurity falls.
        scores = np.full(candidate_count, -np.inf)
        scores[valid] = (
            present_positive[valid] ** 2 / present_count[valid]
            + absent_positive[valid] ** 2 / absent_count[valid]
        )
        best = scores.argmax()
        if scores[best] <= positive ** 2 / len(rows):
            return leaf

        present = values[:, best] == 1
        return Node(
            leaf.probability,
            int(candidates[best]),
            grow(rows[~present], depth + 1),
            grow(rows[present], depth + 1),
        )

    return [grow(rng.integers(len(labels), size=len(labels)), 0) for _ in range(TREES)]


def forest_scores(forest, features):
    scores = np.zeros(len(features))

    def add_tree(node, rows):
        if node.feature is None:
            scores[rows] += node.probability
            return
        present = features[rows, node.feature] == 1
        add_tree(node.absent, rows[~present])
        add_tree(node.present, rows[present])

    for tree in forest:
        add_tree(tree, np.arange(len(features)))
    return scores / len(forest)


def confusion(labels, scores):
    predictions = (scores >= 0.5).astype(int)
    return np.bincount(2 * labels + predictions, minlength=4).reshape(2, 2)


def main():
    training, validation, test = split_by_time(load_matches())
    hero_counts, _ = count_training_matches(training)
    hero_ids = sorted(hero_counts)
    x_train, y_train = encode_lineups(training, hero_ids)
    x_validation, y_validation = encode_lineups(validation, hero_ids)

    best_depth = None
    best_auc = -1.0
    print(f"{'Model':<22} {'Split':<12} {'Accuracy':>8}  ROC AUC")
    for depth in DEPTHS:
        forest = fit_forest(x_train, y_train, depth)
        scores = forest_scores(forest, x_validation)
        print_metrics(f"Random forest (d={depth})", "Validation", y_validation, scores)
        auc = roc_auc(y_validation, scores)
        if auc > best_auc:
            best_auc = auc
            best_depth = depth

    development = training + validation
    x_development, y_development = encode_lineups(development, hero_ids)
    x_test, y_test = encode_lineups(test, hero_ids)
    majority = np.bincount(y_development, minlength=2).argmax()
    weights, intercept = fit_logistic(x_development, y_development)
    forest = fit_forest(x_development, y_development, best_depth)

    print(f"\nSelected depth {best_depth} by validation ROC AUC.")
    print(f"Refit on {len(development):,} matches. Held-out test: {len(test):,} matches.")
    print(f"Training vocabulary: {len(hero_ids)} heroes. Test matches with unseen heroes: "
          f"{int((x_test.sum(axis=1) < 12).sum()):,}.")
    results = (
        ("Majority baseline", np.full(len(y_test), majority, dtype=float)),
        ("Logistic regression", sigmoid(x_test @ weights + intercept)),
        ("Random forest", forest_scores(forest, x_test)),
    )
    for name, scores in results:
        print_metrics(name, "Test", y_test, scores)
        print("Confusion matrix (true rows, predicted columns, Team 0 then Team 1):")
        print(confusion(y_test, scores))

    rare_heroes = sorted(hero_counts, key=lambda hero: (hero_counts[hero], hero))[:len(hero_ids) // 4]
    rare_columns = [hero_ids.index(hero) for hero in rare_heroes]
    rare_columns += [column + len(hero_ids) for column in rare_columns]
    has_rare = x_test[:, rare_columns].any(axis=1)
    for name, mask in (("At least one low-frequency hero", has_rare), ("Other lineups", ~has_rare)):
        print(f"\n{name}: {int(mask.sum()):,} test matches")
        for model, scores in results[1:]:
            if mask.any():
                accuracy = ((scores[mask] >= 0.5) == y_test[mask]).mean()
                print(f"{model}: {accuracy:.2%} accuracy")


if __name__ == "__main__":
    main()
