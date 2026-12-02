import numpy as np

from explore_matches import count_training_matches, load_matches, split_by_time


LEARNING_RATE = 0.2
ITERATIONS = 1_000
L2 = 0.01


def encode_lineups(matches, hero_ids):
    columns = {hero_id: index for index, hero_id in enumerate(hero_ids)}
    features = np.zeros((len(matches), 2 * len(columns)))
    labels = np.array([int(match["winning_team"]) for match in matches])

    for row, match in enumerate(matches):
        for side in (0, 1):
            for hero in match[f"team{side}_heroes"].split("|"):
                column = columns.get(int(hero))
                if column is not None:
                    features[row, side * len(columns) + column] = 1.0
    return features, labels


def sigmoid(logits):
    return np.exp(-np.logaddexp(0, -logits))


def fit_logistic(features, labels):
    weights = np.zeros(features.shape[1])
    intercept = 0.0
    for _ in range(ITERATIONS):
        error = sigmoid(features @ weights + intercept) - labels
        gradient = features.T @ error / len(labels) + L2 * weights
        weights -= LEARNING_RATE * gradient
        intercept -= LEARNING_RATE * error.mean()
    return weights, intercept


def roc_auc(labels, scores):
    _, groups = np.unique(scores, return_inverse=True)
    positives = np.bincount(groups, weights=labels)
    negatives = np.bincount(groups, weights=1 - labels)
    pairs = positives.sum() * negatives.sum()
    if pairs == 0:
        raise ValueError("ROC AUC requires wins for both teams.")
    lower_negatives = np.cumsum(negatives) - negatives
    return float(positives @ (lower_negatives + 0.5 * negatives) / pairs)


def print_metrics(model, split, labels, scores):
    accuracy = ((scores >= 0.5) == labels).mean()
    print(f"{model:<22} {split:<12} {accuracy:>8.2%}  {roc_auc(labels, scores):.4f}")


def main():
    training, validation, test = split_by_time(load_matches())
    hero_picks, _ = count_training_matches(training)
    hero_ids = sorted(hero_picks)
    x_train, y_train = encode_lineups(training, hero_ids)
    x_validation, y_validation = encode_lineups(validation, hero_ids)

    weights, intercept = fit_logistic(x_train, y_train)
    majority_winner = np.bincount(y_train, minlength=2).argmax()
    print(f"Matches: {len(training):,} training, {len(validation):,} validation, {len(test):,} held out.")
    print(f"Features: {x_train.shape[1]} team-specific hero indicators.")
    print(f"{'Model':<22} {'Split':<12} {'Accuracy':>8}  ROC AUC")

    for split, features, labels in (
        ("Training", x_train, y_train),
        ("Validation", x_validation, y_validation),
    ):
        baseline = np.full(len(labels), majority_winner, dtype=float)
        probabilities = sigmoid(features @ weights + intercept)
        print_metrics("Majority baseline", split, labels, baseline)
        print_metrics("Logistic regression", split, labels, probabilities)


if __name__ == "__main__":
    main()
