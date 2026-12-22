import networkx as nx


def graph_summary(dungeon):
    graph = dungeon.to_networkx()
    room_count = graph.number_of_nodes()
    connection_count = graph.number_of_edges()

    if room_count == 0:
        raise ValueError("Le donjon ne contient aucune salle.")

    if nx.is_connected(graph):
        average_path_length = nx.average_shortest_path_length(graph)
    else:
        average_path_length = float("inf")

    total_difficulty = 0
    for room in dungeon.rooms.values():
        total_difficulty += room.difficulty

    cycle_count = connection_count - room_count + nx.number_connected_components(graph)
    return {
        "rooms": room_count,
        "connections": connection_count,
        "average_degree": 2 * connection_count / room_count,
        "average_path_length": average_path_length,
        "cycles": cycle_count,
        "average_difficulty": total_difficulty / room_count,
        "connected": nx.is_connected(graph),
    }
