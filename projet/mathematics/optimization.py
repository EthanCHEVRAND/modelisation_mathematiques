import jax
import jax.numpy as jnp
import numpy as np


ROOM_TYPES = ["combat", "tresor", "repos"]
ROOM_DIFFICULTIES = jnp.array([3.0, 0.0, 0.0])


def _cost(logits, target_difficulty, target_entropy):
    probabilities = jax.nn.softmax(logits)
    average_difficulty = jnp.sum(probabilities * ROOM_DIFFICULTIES)
    entropy = -jnp.sum(probabilities * jnp.log2(probabilities + 1e-12))

    difficulty_error = average_difficulty - target_difficulty
    entropy_error = entropy - target_entropy
    return difficulty_error ** 2 + entropy_error ** 2


def optimize_type_probabilities(
    target_difficulty=1.2,
    target_entropy=1.0,
    steps=300,
    learning_rate=0.05,
):
    if steps < 1:
        raise ValueError("Il faut effectuer au moins une iteration.")
    if learning_rate <= 0:
        raise ValueError("Le taux d'apprentissage doit etre positif.")

    logits = jnp.zeros(len(ROOM_TYPES))
    gradient_function = jax.grad(_cost)
    cost_history = []

    for _ in range(steps):
        gradient = gradient_function(logits, target_difficulty, target_entropy)
        logits = logits - learning_rate * gradient
        cost_history.append(
            float(_cost(logits, target_difficulty, target_entropy))
        )

    probabilities = jax.nn.softmax(logits)
    probability_values = np.asarray(probabilities)
    result = {}

    for index, room_type in enumerate(ROOM_TYPES):
        result[room_type] = float(probability_values[index])

    return {
        "probabilities": result,
        "cost_history": cost_history,
        "initial_cost": float(
            _cost(jnp.zeros(len(ROOM_TYPES)), target_difficulty, target_entropy)
        ),
        "final_cost": cost_history[-1],
    }
