import csv
from pathlib import Path

from generation.generator import generate_loop_dungeon, generate_tree_dungeon
from mathematics.graph_analysis import graph_summary
from mathematics.random_walk import simulate_to_boss


def run_generator_comparison(
    number_of_dungeons=10,
    number_of_rooms=12,
    extra_connections=4,
    simulations=300,
):
    rows = []

    for index in range(number_of_dungeons):
        seed = 100 + index
        tree = generate_tree_dungeon(number_of_rooms, seed=seed)
        looped = generate_loop_dungeon(
            number_of_rooms,
            extra_connections=extra_connections,
            seed=seed,
        )

        for method, dungeon in [
            ("arborescent", tree),
            ("boucles", looped),
        ]:
            structure = graph_summary(dungeon)
            walks = simulate_to_boss(
                dungeon,
                trials=simulations,
                seed=seed,
            )
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "rooms": structure["rooms"],
                    "connections": structure["connections"],
                    "cycles": structure["cycles"],
                    "average_degree": structure["average_degree"],
                    "average_path_length": structure["average_path_length"],
                    "average_difficulty": structure["average_difficulty"],
                    "success_rate": walks["success_rate"],
                    "mean_steps_to_boss": walks["mean_steps_to_boss"],
                    "mean_unique_rooms": walks["mean_unique_rooms"],
                }
            )

    return rows


def save_comparison(rows, output_path):
    if not rows:
        raise ValueError("Il n'y a aucun resultat a enregistrer.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_optimized_probabilities(
    optimized_probabilities,
    number_of_dungeons=10,
    number_of_rooms=12,
    extra_connections=4,
):
    from mathematics.entropy import analyze_sequences
    from mathematics.random_walk import simulate_type_sequences

    probability_sets = [
        ("initiales", None),
        ("optimisees", optimized_probabilities),
    ]
    rows = []

    for label, probabilities in probability_sets:
        total_difficulty = 0.0
        total_entropy = 0.0

        for index in range(number_of_dungeons):
            dungeon = generate_loop_dungeon(
                number_of_rooms,
                extra_connections=extra_connections,
                seed=500 + index,
                type_probabilities=probabilities,
            )
            interior_difficulty = 0.0
            interior_count = 0

            for room in dungeon.rooms.values():
                if room.room_type not in ["entree", "boss"]:
                    interior_difficulty += room.difficulty
                    interior_count += 1

            if interior_count:
                total_difficulty += interior_difficulty / interior_count

            sequences = simulate_type_sequences(
                dungeon,
                number_of_walks=80,
                seed=800 + index,
            )
            entropy = analyze_sequences(sequences)
            total_entropy += entropy["conditional_entropy"]

        rows.append(
            {
                "parameters": label,
                "average_room_difficulty": total_difficulty / number_of_dungeons,
                "average_conditional_entropy": total_entropy / number_of_dungeons,
            }
        )

    return rows
