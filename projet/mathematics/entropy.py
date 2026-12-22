import math

import numpy as np


def analyze_sequences(sequences):
    room_types = []
    for sequence in sequences:
        for room_type in sequence:
            if room_type not in room_types:
                room_types.append(room_type)

    if not room_types:
        raise ValueError("Aucune salle n'a ete donnee.")

    type_index = {}
    for index, room_type in enumerate(room_types):
        type_index[room_type] = index

    type_counts = np.zeros(len(room_types))
    bigram_counts = np.zeros((len(room_types), len(room_types)))

    for sequence in sequences:
        for room_type in sequence:
            type_counts[type_index[room_type]] += 1

        for index in range(len(sequence) - 1):
            before = type_index[sequence[index]]
            after = type_index[sequence[index + 1]]
            bigram_counts[before, after] += 1

    type_probabilities = type_counts / np.sum(type_counts)
    marginal_entropy = 0.0
    for probability in type_probabilities:
        if probability > 0:
            marginal_entropy -= probability * math.log2(probability)

    bigram_probabilities = np.zeros_like(bigram_counts)
    conditional_entropy = 0.0
    total_bigrams = np.sum(bigram_counts)

    for row in range(len(room_types)):
        row_total = np.sum(bigram_counts[row])
        if row_total == 0:
            continue

        bigram_probabilities[row] = bigram_counts[row] / row_total
        previous_type_probability = row_total / total_bigrams
        for column in range(len(room_types)):
            probability = bigram_probabilities[row, column]
            if probability > 0:
                conditional_entropy -= (
                    previous_type_probability
                    * probability
                    * math.log2(probability)
                )

    return {
        "room_types": room_types,
        "type_probabilities": type_probabilities,
        "bigram_counts": bigram_counts,
        "bigram_probabilities": bigram_probabilities,
        "marginal_entropy": marginal_entropy,
        "conditional_entropy": conditional_entropy,
    }
