import numpy as np

from mathematics.random_walk import transition_matrix


def calculate_pagerank(dungeon, damping=0.85, tolerance=1e-12, max_iterations=10000):
    if not 0 <= damping < 1:
        raise ValueError("Le facteur d'amortissement doit etre entre 0 inclus et 1 exclu.")

    matrix, room_ids = transition_matrix(dungeon)
    number_of_rooms = len(room_ids)
    scores = np.ones(number_of_rooms) / number_of_rooms
    errors = []

    # Une salle sans sortie distribue son rang uniformement a toutes les salles.
    for index, room_id in enumerate(room_ids):
        if not dungeon.rooms[room_id].neighbors:
            matrix[index] = 1 / number_of_rooms

    for iteration in range(1, max_iterations + 1):
        next_scores = damping * (scores @ matrix)
        next_scores += (1 - damping) / number_of_rooms

        difference = np.max(np.abs(next_scores - scores))
        errors.append(difference)
        scores = next_scores

        if difference < tolerance:
            result = {}
            for index, room_id in enumerate(room_ids):
                result[room_id] = scores[index]
            return result, iteration, errors

    result = {}
    for index, room_id in enumerate(room_ids):
        result[room_id] = scores[index]
    return result, max_iterations, errors


def degree_scores(dungeon):
    graph = dungeon.to_networkx()
    number_of_rooms = graph.number_of_nodes()
    scores = {}

    for room_id in graph.nodes:
        scores[room_id] = graph.degree[room_id] / max(1, number_of_rooms - 1)

    return scores
