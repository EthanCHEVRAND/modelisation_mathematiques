from copy import deepcopy
from pathlib import Path
import webbrowser

import networkx as nx
import numpy as np

from experiments.compare_generators import (
    compare_optimized_probabilities,
    run_generator_comparison,
    save_comparison,
)
from generation.generator import generate_loop_dungeon, generate_tree_dungeon
from mathematics.conditioning import (
    compare_edge_perturbation,
    condition_number,
    room_feature_matrix,
)
from mathematics.entropy import analyze_sequences
from mathematics.graph_analysis import graph_summary
from mathematics.optimization import optimize_type_probabilities
from mathematics.pagerank import calculate_pagerank, degree_scores
from mathematics.random_walk import (
    simulate_to_boss,
    simulate_type_sequences,
    stationary_distribution,
    transition_matrix,
)
from mathematics.svd_analysis import analyze_svd
from visualization.graph_visualization import draw_dungeon
from visualization.interactive_dashboard import create_dashboard
from visualization.results_visualization import (
    plot_convergence,
    plot_entropy_comparison,
    plot_generator_comparison,
    plot_optimization,
    plot_room_scores,
    plot_score_comparison,
    plot_svd,
)


def _print_structure(dungeon):
    results = graph_summary(dungeon)
    print("\n" + dungeon.name)
    print(dungeon.describe())
    print("Salles :", results["rooms"])
    print("Connexions :", results["connections"])
    print("Cycles :", results["cycles"])
    print("Longueur moyenne des chemins :", round(results["average_path_length"], 3))
    print("Difficulte moyenne :", round(results["average_difficulty"], 3))


def _print_top_scores(scores, title):
    print("\n" + title)
    room_ids = sorted(scores, key=scores.get, reverse=True)
    for room_id in room_ids[:5]:
        print(" ", room_id, ":", round(scores[room_id], 4))


def _find_missing_connection(dungeon):
    room_ids = list(dungeon.rooms)
    for first_index in range(len(room_ids)):
        for second_index in range(first_index + 1, len(room_ids)):
            first_id = room_ids[first_index]
            second_id = room_ids[second_index]
            if second_id not in dungeon.rooms[first_id].neighbors:
                return first_id, second_id
    return None


def _ask_to_open_dashboard(dashboard_path):
    try:
        answer = input(
            "\nSouhaitez-vous ouvrir le tableau de bord dans votre navigateur ? [o/N] "
        )
    except EOFError:
        print("Aucune reponse recue. Le dashboard est disponible ici :", dashboard_path)
        return

    if answer.strip().lower() not in {"o", "oui"}:
        return

    dashboard_url = Path(dashboard_path).resolve().as_uri()
    if webbrowser.open(dashboard_url):
        print("Dashboard ouvert dans le navigateur.")
    else:
        print(
            "Ouverture automatique impossible. Ouvrez le tableau de bord ici :",
            dashboard_path,
        )


def main():
    results_folder = Path(__file__).parent / "results"
    results_folder.mkdir(parents=True, exist_ok=True)

    tree = generate_tree_dungeon(number_of_rooms=12, seed=7)
    looped = generate_loop_dungeon(
        number_of_rooms=12,
        extra_connections=4,
        seed=7,
    )

    _print_structure(tree)
    _print_structure(looped)
    draw_dungeon(tree, results_folder / "donjon_arborescent.png")
    draw_dungeon(looped, results_folder / "donjon_avec_boucles.png")

    print(
        "\nChemin entree-boss :",
        " -> ".join(
            nx.shortest_path(
                tree.to_networkx(), tree.entrance_id, tree.boss_id
            )
        ),
    )

    tree_svd = analyze_svd(tree)
    svd_results = analyze_svd(looped)
    plot_svd(
        tree_svd,
        results_folder / "erreur_svd.png",
        comparison=svd_results,
    )
    retained_ratio = svd_results["retained_edges"] / svd_results["original_edges"]
    print("\nSVD au rang", svd_results["selected_rank"])
    print("Erreur relative (arborescent) :", round(tree_svd["errors"][2], 4))
    print("Erreur relative (avec boucles) :", round(svd_results["errors"][2], 4))
    print(
        "Connexions originales conservees apres seuillage :",
        f"{svd_results['retained_edges']}/{svd_results['original_edges']}",
        f"({retained_ratio:.1%})",
    )
    print("Connexions ajoutees par le seuillage :", svd_results["added_edges"])
    print("Effet du seuil de reconstruction :")
    for result in svd_results["threshold_results"]:
        print(
            " seuil =",
            result["threshold"],
            "- liens conserves :",
            result["retained_edges"],
            "- liens ajoutes :",
            result["added_edges"],
        )

    stationary, room_ids, iterations, errors = stationary_distribution(tree)
    _, _, loop_iterations, loop_errors = stationary_distribution(looped)
    stationary_scores = {}
    total_degree = 0
    for room in tree.rooms.values():
        total_degree += len(room.neighbors)

    largest_stationary_error = 0.0
    for index, room_id in enumerate(room_ids):
        stationary_scores[room_id] = stationary[index]
        expected_probability = len(tree.rooms[room_id].neighbors) / total_degree
        error = abs(stationary[index] - expected_probability)
        if error > largest_stationary_error:
            largest_stationary_error = error

    plot_convergence(errors, results_folder / "convergence_marche.png")
    plot_convergence(
        loop_errors,
        results_folder / "convergence_marche_boucles.png",
        title="Convergence de la marche avec boucles",
    )
    _print_top_scores(stationary_scores, "Salles les plus presentes a l'equilibre")
    print("Convergence de la marche en", iterations, "iterations")
    print("Convergence de la marche avec boucles en", loop_iterations, "iterations")
    print(
        "Ecart avec la loi stationnaire theorique (degre / somme des degres) :",
        largest_stationary_error,
    )

    tree_walks = simulate_to_boss(tree, trials=1000, seed=10)
    loop_walks = simulate_to_boss(looped, trials=1000, seed=10)
    print("\nMarches aleatoires jusqu'au boss")
    for label, walks in [
        ("Arborescent", tree_walks),
        ("Avec boucles", loop_walks),
    ]:
        print(
            label,
            "- succes :",
            f"{walks['success_rate']:.1%}",
            "- pas moyens :",
            round(walks["mean_steps_to_boss"], 2),
            "- salles uniques :",
            round(walks["mean_unique_rooms"], 2),
        )
    plot_room_scores(
        loop_walks["visit_counts"],
        results_folder / "visites_salles.png",
        "Nombre de visites dans le donjon avec boucles",
    )

    tree_page_scores, tree_page_iterations, tree_page_errors = calculate_pagerank(tree)
    page_scores, page_iterations, page_errors = calculate_pagerank(looped)
    degrees = degree_scores(looped)
    _print_top_scores(tree_page_scores, "PageRank du donjon arborescent")
    _print_top_scores(page_scores, "PageRank")
    _print_top_scores(degrees, "Centralite de degre")
    print("Convergence de PageRank en", page_iterations, "iterations")
    page_values = np.array([page_scores[room_id] for room_id in looped.rooms])
    visit_values = np.array(
        [loop_walks["visit_counts"][room_id] for room_id in looped.rooms]
    )
    degree_values = np.array([degrees[room_id] for room_id in looped.rooms])
    pagerank_visit_correlation = np.corrcoef(page_values, visit_values)[0, 1]
    pagerank_degree_correlation = np.corrcoef(page_values, degree_values)[0, 1]
    print("Correlation PageRank / visites avant le boss :",
          round(float(pagerank_visit_correlation), 4))
    print("Correlation PageRank / degre :", round(float(pagerank_degree_correlation), 4))
    plot_convergence(
        page_errors,
        results_folder / "convergence_pagerank.png",
        title="Convergence de PageRank",
    )
    plot_convergence(
        tree_page_errors,
        results_folder / "convergence_pagerank_arborescent.png",
        title="Convergence de PageRank arborescent",
    )
    plot_score_comparison(
        tree_page_scores,
        page_scores,
        results_folder / "comparaison_pagerank.png",
        "PageRank selon le type de generation",
    )
    plot_room_scores(
        page_scores,
        results_folder / "pagerank.png",
        "PageRank des salles",
    )

    tree_sequences = simulate_type_sequences(tree, number_of_walks=500, seed=12)
    loop_sequences = simulate_type_sequences(looped, number_of_walks=500, seed=12)
    tree_entropy = analyze_sequences(tree_sequences)
    entropy_results = analyze_sequences(loop_sequences)
    print("\nEntropie des parcours")
    print(
        "Donjon arborescent :",
        round(tree_entropy["marginal_entropy"], 4),
        "bits, entropie conditionnelle :",
        round(tree_entropy["conditional_entropy"], 4),
    )
    print(
        "Donjon avec boucles :",
        round(entropy_results["marginal_entropy"], 4),
        "bits, entropie conditionnelle :",
        round(entropy_results["conditional_entropy"], 4),
    )
    plot_entropy_comparison(
        tree_entropy,
        entropy_results,
        results_folder / "entropie_parcours.png",
    )

    optimization = optimize_type_probabilities()
    print("\nOptimisation des probabilites de types")
    print("Cout initial :", round(optimization["initial_cost"], 6))
    print("Cout final :", round(optimization["final_cost"], 6))
    print("Probabilites optimisees :", optimization["probabilities"])
    plot_optimization(
        optimization["cost_history"],
        results_folder / "descente_gradient.png",
    )

    optimized_rows = compare_optimized_probabilities(
        optimization["probabilities"],
        number_of_dungeons=10,
    )
    save_comparison(optimized_rows, results_folder / "optimisation.csv")
    for row in optimized_rows:
        print(
            row["parameters"],
            ": difficulte moyenne =",
            round(row["average_room_difficulty"], 3),
            ", entropie conditionnelle =",
            round(row["average_conditional_entropy"], 3),
        )

    tree_feature_matrix = room_feature_matrix(tree)
    feature_matrix = room_feature_matrix(looped)
    transition, _ = transition_matrix(looped)
    print(
        "\nConditionnement de la matrice des caracteristiques arborescente :",
        round(condition_number(tree_feature_matrix), 4),
    )
    print("\nConditionnement de la matrice des caracteristiques :",
          round(condition_number(feature_matrix), 4))
    print("Conditionnement non nul de la matrice de transition :",
          round(condition_number(transition), 4))

    perturbed = deepcopy(looped)
    missing_connection = _find_missing_connection(perturbed)
    if missing_connection is not None:
        first_id, second_id = missing_connection
        scores_before, _, _ = calculate_pagerank(perturbed)
        perturbation = compare_edge_perturbation(perturbed, first_id, second_id)
        scores_after, _, _ = calculate_pagerank(perturbed)
        pagerank_change = 0.0
        for room_id in scores_before:
            pagerank_change += abs(scores_before[room_id] - scores_after[room_id])
        print(
            "Conditionnement avant/apres ajout d'une connexion :",
            round(perturbation["before_condition"], 4),
            "->",
            round(perturbation["after_condition"], 4),
        )
        print("Ecart L1 de PageRank apres perturbation :", pagerank_change)

    comparison = run_generator_comparison(
        number_of_dungeons=10,
        number_of_rooms=12,
        extra_connections=4,
        simulations=300,
    )
    save_comparison(comparison, results_folder / "comparaison_generateurs.csv")
    plot_generator_comparison(
        comparison,
        results_folder / "comparaison_generateurs.png",
    )
    dashboard_path = create_dashboard(
        tree,
        looped,
        tree_page_scores,
        page_scores,
        tree_walks,
        loop_walks,
        tree_svd,
        svd_results,
        comparison,
        results_folder / "dashboard.html",
    )
    print("\nResultats enregistres dans", results_folder)
    print("Ouvrir le tableau de bord interactif :", dashboard_path)
    _ask_to_open_dashboard(dashboard_path)


if __name__ == "__main__":
    main()
