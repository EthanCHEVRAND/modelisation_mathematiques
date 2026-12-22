from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _prepare_path(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def plot_svd(results, output_path, comparison=None):
    output_path = _prepare_path(output_path)
    plt.figure(figsize=(7, 4))
    plt.plot(
        results["ranks"],
        results["errors"],
        marker="o",
        label="Arborescent",
    )
    if comparison is not None:
        plt.plot(
            comparison["ranks"],
            comparison["errors"],
            marker="o",
            label="Avec boucles",
        )
    plt.xlabel("Rang conserve")
    plt.ylabel("Erreur relative")
    plt.title("Erreur de reconstruction de la matrice d'adjacence")
    plt.grid(True, alpha=0.3)
    if comparison is not None:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_convergence(errors, output_path, title="Convergence de la marche aleatoire"):
    output_path = _prepare_path(output_path)
    plt.figure(figsize=(7, 4))
    plt.semilogy(range(1, len(errors) + 1), errors)
    plt.xlabel("Iteration")
    plt.ylabel("Ecart entre deux distributions")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_room_scores(scores, output_path, title):
    output_path = _prepare_path(output_path)
    room_ids = list(scores)
    values = [scores[room_id] for room_id in room_ids]

    plt.figure(figsize=(9, 4))
    plt.bar(room_ids, values, color="#5b9bd5")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Score")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_score_comparison(first_scores, second_scores, output_path, title):
    output_path = _prepare_path(output_path)
    room_ids = list(first_scores)
    positions = list(range(len(room_ids)))
    width = 0.4
    first_values = [first_scores[room_id] for room_id in room_ids]
    second_values = [second_scores[room_id] for room_id in room_ids]
    first_positions = [position - width / 2 for position in positions]
    second_positions = [position + width / 2 for position in positions]

    plt.figure(figsize=(9, 4))
    plt.bar(first_positions, first_values, width, label="Arborescent")
    plt.bar(second_positions, second_values, width, label="Avec boucles")
    plt.xticks(positions, room_ids, rotation=35, ha="right")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_entropies(results, output_path):
    output_path = _prepare_path(output_path)
    labels = ["Types de salles", "Type suivant"]
    values = [
        results["marginal_entropy"],
        results["conditional_entropy"],
    ]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=["#e6b84a", "#5b9bd5"])
    plt.ylabel("Entropie (bits)")
    plt.title("Diversite des parcours")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_entropy_comparison(first, second, output_path):
    output_path = _prepare_path(output_path)
    labels = ["Types de salles", "Type suivant"]
    first_values = [
        first["marginal_entropy"],
        first["conditional_entropy"],
    ]
    second_values = [
        second["marginal_entropy"],
        second["conditional_entropy"],
    ]
    positions = [0, 1]
    width = 0.35

    plt.figure(figsize=(7, 4))
    plt.bar(
        [position - width / 2 for position in positions],
        first_values,
        width,
        label="Arborescent",
    )
    plt.bar(
        [position + width / 2 for position in positions],
        second_values,
        width,
        label="Avec boucles",
    )
    plt.xticks(positions, labels)
    plt.ylabel("Entropie (bits)")
    plt.title("Diversite comparee des parcours")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_optimization(cost_history, output_path):
    output_path = _prepare_path(output_path)
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(cost_history) + 1), cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Fonction de cout")
    plt.title("Descente de gradient sur les probabilites")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_generator_comparison(rows, output_path):
    output_path = _prepare_path(output_path)
    methods = ["arborescent", "boucles"]
    average_steps = []

    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        if method_rows:
            total = sum(row["mean_steps_to_boss"] for row in method_rows)
            average_steps.append(total / len(method_rows))
        else:
            average_steps.append(0)

    plt.figure(figsize=(6, 4))
    plt.bar(methods, average_steps, color=["#4c9f70", "#d9534f"])
    plt.ylabel("Deplacements moyens jusqu'au boss")
    plt.title("Comparaison des generateurs")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
