import random

from generation.dungeon import Dungeon
from generation.room import Room


DEFAULT_TYPE_PROBABILITIES = {
    "combat": 0.6,
    "tresor": 0.2,
    "repos": 0.2,
}


def _validate_probabilities(probabilities):
    if not probabilities:
        raise ValueError("Il faut fournir au moins un type de salle.")

    if any(value < 0 for value in probabilities.values()):
        raise ValueError("Les probabilites ne peuvent pas etre negatives.")

    if sum(probabilities.values()) <= 0:
        raise ValueError("La somme des probabilites doit etre positive.")


def _create_rooms(
    number_of_rooms,
    average_difficulty,
    rng,
    probabilities,
    special_room_counts,
):
    _validate_probabilities(probabilities)

    dungeon = Dungeon("Donjon genere")
    dungeon.add_room(Room("entree", "entree", difficulty=0))

    interior_count = number_of_rooms - 2
    possible_types = list(probabilities.keys())
    room_types = [None] * interior_count
    available_indexes = list(range(interior_count))
    rng.shuffle(available_indexes)

    if special_room_counts:
        requested_total = 0
        for room_type, count in special_room_counts.items():
            if room_type not in probabilities:
                raise ValueError("Le type special doit apparaitre dans les probabilites.")
            if not isinstance(count, int):
                raise ValueError("Le nombre de salles speciales doit etre entier.")
            if count < 0:
                raise ValueError("Le nombre de salles speciales ne peut pas etre negatif.")
            requested_total += count

        if requested_total > interior_count:
            raise ValueError("Il n'y a pas assez de salles interieures.")

        for room_type, count in special_room_counts.items():
            selected_indexes = available_indexes[:count]
            available_indexes = available_indexes[count:]
            for index in selected_indexes:
                room_types[index] = room_type

    remaining_types = []
    remaining_weights = []
    for room_type, weight in probabilities.items():
        if not special_room_counts or room_type not in special_room_counts:
            remaining_types.append(room_type)
            remaining_weights.append(weight)

    if available_indexes and not remaining_types:
        raise ValueError("Il faut definir un type pour les salles restantes.")

    for index in available_indexes:
        room_types[index] = rng.choices(
            remaining_types,
            weights=remaining_weights,
            k=1,
        )[0]

    room_ids = ["entree"]
    for number, room_type in enumerate(room_types, start=1):
        room_id = f"salle_{number}"

        if room_type == "combat":
            difficulty = max(1, round(rng.gauss(average_difficulty, 0.7)))
        else:
            difficulty = 0

        reward = "Potion" if room_type == "tresor" else None
        dungeon.add_room(Room(room_id, room_type, difficulty, reward))
        room_ids.append(room_id)

    dungeon.add_room(Room("boss", "boss", difficulty=8))
    room_ids.append("boss")
    return dungeon, room_ids


def generate_tree_dungeon(
    number_of_rooms=12,
    average_difficulty=3,
    seed=0,
    type_probabilities=None,
    special_room_counts=None,
):
    """Construit un donjon connexe sans boucle."""
    if number_of_rooms < 2:
        raise ValueError("Un donjon doit contenir au moins une entree et un boss.")
    if average_difficulty < 0:
        raise ValueError("La difficulte moyenne ne peut pas etre negative.")

    rng = random.Random(seed)
    probabilities = type_probabilities or DEFAULT_TYPE_PROBABILITIES
    dungeon, room_ids = _create_rooms(
        number_of_rooms,
        average_difficulty,
        rng,
        probabilities,
        special_room_counts,
    )

    for index in range(1, len(room_ids)):
        parent_index = rng.randrange(index)
        dungeon.connect_rooms(room_ids[index], room_ids[parent_index])

    dungeon.name = "Donjon arborescent"
    return dungeon


def generate_loop_dungeon(
    number_of_rooms=12,
    extra_connections=3,
    average_difficulty=3,
    seed=0,
    type_probabilities=None,
    special_room_counts=None,
):
    """Part d'un arbre puis ajoute des passages alternatifs."""
    if extra_connections < 0:
        raise ValueError("Le nombre de connexions supplementaires doit etre positif.")

    dungeon = generate_tree_dungeon(
        number_of_rooms=number_of_rooms,
        average_difficulty=average_difficulty,
        seed=seed,
        type_probabilities=type_probabilities,
        special_room_counts=special_room_counts,
    )

    possible_connections = []
    room_ids = list(dungeon.rooms)

    for first_index in range(len(room_ids)):
        for second_index in range(first_index + 1, len(room_ids)):
            first_id = room_ids[first_index]
            second_id = room_ids[second_index]
            if second_id not in dungeon.rooms[first_id].neighbors:
                possible_connections.append((first_id, second_id))

    if extra_connections > len(possible_connections):
        raise ValueError("Il n'y a pas assez de paires de salles a relier.")

    rng = random.Random(seed + 1)
    rng.shuffle(possible_connections)

    for first_id, second_id in possible_connections[:extra_connections]:
        dungeon.connect_rooms(first_id, second_id)

    dungeon.name = "Donjon avec boucles"
    return dungeon
