import numpy as np


def adjacency_matrix(dungeon):
    room_ids = list(dungeon.rooms)
    room_index = {}

    for index, room_id in enumerate(room_ids):
        room_index[room_id] = index

    matrix = np.zeros((len(room_ids), len(room_ids)))
    for room_id, room in dungeon.rooms.items():
        row = room_index[room_id]
        for neighbor_id in room.neighbors:
            column = room_index[neighbor_id]
            matrix[row, column] = 1

    return matrix, room_ids


def analyze_svd(dungeon, threshold=0.5):
    matrix, room_ids = adjacency_matrix(dungeon)
    left_vectors, singular_values, right_vectors = np.linalg.svd(
        matrix, full_matrices=False
    )
    matrix_norm = np.linalg.norm(matrix, "fro")

    if matrix_norm == 0:
        raise ValueError("La matrice d'adjacence ne contient aucune connexion.")

    ranks = []
    errors = []
    reconstructions = {}

    for rank in range(1, len(singular_values) + 1):
        left_part = left_vectors[:, :rank]
        middle_part = np.diag(singular_values[:rank])
        right_part = right_vectors[:rank, :]
        approximation = left_part @ middle_part @ right_part

        error = np.linalg.norm(matrix - approximation, "fro") / matrix_norm
        ranks.append(rank)
        errors.append(error)
        reconstructions[rank] = approximation

    # Le seuil transforme la matrice reelle approchee en graphe binaire.
    selected_rank = min(3, len(singular_values))
    threshold_values = sorted(set([0.25, threshold, 0.75]))
    threshold_results = []

    for current_threshold in threshold_values:
        binary_matrix = reconstructions[selected_rank] >= current_threshold
        original_edges = 0
        retained_edges = 0
        added_edges = 0

        for row in range(len(room_ids)):
            for column in range(row + 1, len(room_ids)):
                if matrix[row, column] == 1:
                    original_edges += 1
                    if binary_matrix[row, column]:
                        retained_edges += 1
                elif binary_matrix[row, column]:
                    added_edges += 1

        threshold_results.append(
            {
                "threshold": current_threshold,
                "retained_edges": retained_edges,
                "original_edges": original_edges,
                "added_edges": added_edges,
            }
        )

    selected_threshold = None
    for result in threshold_results:
        if result["threshold"] == threshold:
            selected_threshold = result
            break

    return {
        "matrix": matrix,
        "room_ids": room_ids,
        "singular_values": singular_values,
        "ranks": ranks,
        "errors": errors,
        "selected_rank": selected_rank,
        "threshold": threshold,
        "retained_edges": selected_threshold["retained_edges"],
        "original_edges": selected_threshold["original_edges"],
        "added_edges": selected_threshold["added_edges"],
        "threshold_results": threshold_results,
    }
