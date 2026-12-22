import numpy as np


def condition_number(matrix, tolerance=1e-12):
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if len(singular_values) == 0 or singular_values[0] == 0:
        return float("inf")

    nonzero_values = []
    threshold = singular_values[0] * tolerance
    for value in singular_values:
        if value > threshold:
            nonzero_values.append(value)

    if not nonzero_values:
        return float("inf")

    return float(nonzero_values[0] / nonzero_values[-1])


def room_feature_matrix(dungeon):
    room_ids = list(dungeon.rooms)
    room_types = []

    for room in dungeon.rooms.values():
        if room.room_type not in room_types:
            room_types.append(room.room_type)

    features = np.zeros((len(room_ids), 2 + len(room_types)))
    for row, room_id in enumerate(room_ids):
        room = dungeon.rooms[room_id]
        features[row, 0] = len(room.neighbors)
        features[row, 1] = room.difficulty

        type_column = room_types.index(room.room_type) + 2
        features[row, type_column] = 1

    return features


def compare_edge_perturbation(dungeon, first_id, second_id):
    if second_id in dungeon.rooms[first_id].neighbors:
        raise ValueError("La connexion existe deja.")

    before_matrix = room_feature_matrix(dungeon)
    before_condition = condition_number(before_matrix)
    before_graph = dungeon.to_networkx()

    dungeon.connect_rooms(first_id, second_id)

    after_matrix = room_feature_matrix(dungeon)
    after_condition = condition_number(after_matrix)
    after_graph = dungeon.to_networkx()

    return {
        "before_condition": before_condition,
        "after_condition": after_condition,
        "before_edges": before_graph.number_of_edges(),
        "after_edges": after_graph.number_of_edges(),
    }
