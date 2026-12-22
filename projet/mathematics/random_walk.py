import numpy as np


def transition_matrix(dungeon, absorbing_boss=False, lazy=False):
    room_ids = list(dungeon.rooms)
    room_index = {}

    for index, room_id in enumerate(room_ids):
        room_index[room_id] = index

    matrix = np.zeros((len(room_ids), len(room_ids)))

    for room_id, room in dungeon.rooms.items():
        row = room_index[room_id]

        if absorbing_boss and room_id == dungeon.boss_id:
            matrix[row, row] = 1
        elif room.neighbors:
            probability = 1 / len(room.neighbors)
            for neighbor_id in room.neighbors:
                column = room_index[neighbor_id]
                matrix[row, column] = probability
        else:
            matrix[row, row] = 1

    if lazy and not absorbing_boss:
        matrix = 0.5 * matrix + 0.5 * np.eye(len(room_ids))

    return matrix, room_ids


def stationary_distribution(dungeon, tolerance=1e-12, max_iterations=10000):
    matrix, room_ids = transition_matrix(dungeon, lazy=True)
    distribution = np.ones(len(room_ids)) / len(room_ids)
    errors = []

    for iteration in range(1, max_iterations + 1):
        next_distribution = distribution @ matrix
        error = np.max(np.abs(next_distribution - distribution))
        errors.append(error)
        distribution = next_distribution

        if error < tolerance:
            return distribution, room_ids, iteration, errors

    return distribution, room_ids, max_iterations, errors


def simulate_to_boss(dungeon, trials=1000, max_steps=500, seed=0):
    if trials < 1 or max_steps < 1:
        raise ValueError("Il faut au moins une simulation et un pas autorise.")

    rng = np.random.default_rng(seed)
    room_ids = list(dungeon.rooms)
    visit_counts = {room_id: 0 for room_id in room_ids}
    successful_steps = []
    unique_room_counts = []
    successes = 0

    for _ in range(trials):
        current_room = dungeon.entrance_id
        visited = {current_room}
        visit_counts[current_room] += 1
        steps = 0

        while current_room != dungeon.boss_id and steps < max_steps:
            neighbors = dungeon.rooms[current_room].neighbors
            if not neighbors:
                break

            next_index = rng.integers(len(neighbors))
            current_room = neighbors[next_index]
            visited.add(current_room)
            visit_counts[current_room] += 1
            steps += 1

        unique_room_counts.append(len(visited))
        if current_room == dungeon.boss_id:
            successes += 1
            successful_steps.append(steps)

    mean_steps = 0.0
    if successful_steps:
        mean_steps = float(np.mean(successful_steps))

    return {
        "success_rate": successes / trials,
        "mean_steps_to_boss": mean_steps,
        "mean_unique_rooms": float(np.mean(unique_room_counts)),
        "visit_counts": visit_counts,
        "successful_steps": successful_steps,
        "trials": trials,
        "max_steps": max_steps,
    }


def simulate_type_sequences(dungeon, number_of_walks=500, max_steps=100, seed=0):
    rng = np.random.default_rng(seed)
    sequences = []

    for _ in range(number_of_walks):
        current_room = dungeon.entrance_id
        sequence = [dungeon.rooms[current_room].room_type]

        for _ in range(max_steps):
            if current_room == dungeon.boss_id:
                break

            neighbors = dungeon.rooms[current_room].neighbors
            if not neighbors:
                break

            next_index = rng.integers(len(neighbors))
            current_room = neighbors[next_index]
            sequence.append(dungeon.rooms[current_room].room_type)

        sequences.append(sequence)

    return sequences
