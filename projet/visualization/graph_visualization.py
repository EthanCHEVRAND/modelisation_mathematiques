from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


ROOM_COLORS = {
    "entree": "#4c9f70",
    "combat": "#d9534f",
    "tresor": "#e6b84a",
    "repos": "#5b9bd5",
    "boss": "#7d3c98",
}


def draw_dungeon(dungeon, output_path):
    graph = dungeon.to_networkx()
    positions = nx.spring_layout(graph, seed=0)
    colors = []

    for room_id in graph.nodes:
        room_type = graph.nodes[room_id]["room_type"]
        colors.append(ROOM_COLORS.get(room_type, "#999999"))

    plt.figure(figsize=(9, 6))
    nx.draw_networkx(
        graph,
        positions,
        labels={room_id: room_id for room_id in graph.nodes},
        node_color=colors,
        node_size=1400,
        font_size=8,
        edge_color="#777777",
    )
    plt.title(dungeon.name)
    plt.axis("off")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
