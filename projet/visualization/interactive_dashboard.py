import statistics
from pathlib import Path

import networkx as nx
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from mathematics.graph_analysis import graph_summary


ROOM_COLORS = {
    "entree": "#2f855a",
    "combat": "#d64545",
    "tresor": "#d69e2e",
    "repos": "#3182ce",
    "boss": "#805ad5",
}


def _add_dungeon_traces(figure, dungeon, scores, walks, visible):
    graph = dungeon.to_networkx()
    positions = nx.spring_layout(graph, seed=7)
    edge_x = []
    edge_y = []

    for first_id, second_id in graph.edges:
        edge_x.extend(
            [positions[first_id][0], positions[second_id][0], None]
        )
        edge_y.extend(
            [positions[first_id][1], positions[second_id][1], None]
        )

    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 2, "color": "#a0aec0"},
            hoverinfo="skip",
            showlegend=False,
            visible=visible,
        )
    )

    room_ids = list(dungeon.rooms)
    node_x = []
    node_y = []
    node_colors = []
    room_details = []

    for room_id in room_ids:
        room = dungeon.rooms[room_id]
        node_x.append(positions[room_id][0])
        node_y.append(positions[room_id][1])
        node_colors.append(ROOM_COLORS.get(room.room_type, "#718096"))
        room_details.append(
            [
                room.room_type,
                room.difficulty,
                scores.get(room_id, 0.0),
                walks["visit_counts"].get(room_id, 0),
                room.reward or "Aucune",
            ]
        )

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=room_ids,
            textposition="middle center",
            customdata=room_details,
            marker={
                "size": 42,
                "color": node_colors,
                "line": {"width": 2, "color": "white"},
            },
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Type : %{customdata[0]}<br>"
                "Difficulte : %{customdata[1]}<br>"
                "PageRank : %{customdata[2]:.4f}<br>"
                "Visites simulees : %{customdata[3]}<br>"
                "Recompense : %{customdata[4]}"
                "<extra></extra>"
            ),
            showlegend=False,
            visible=visible,
        )
    )


def _make_graph_figure(tree, looped, tree_scores, loop_scores, tree_walks, loop_walks):
    figure = go.Figure()
    _add_dungeon_traces(figure, tree, tree_scores, tree_walks, True)
    _add_dungeon_traces(figure, looped, loop_scores, loop_walks, False)

    figure.update_layout(
        title="Donjon arborescent",
        height=650,
        margin={"l": 10, "r": 10, "t": 80, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="#f7fafc",
        xaxis={"visible": False, "range": [-1.25, 1.25]},
        yaxis={
            "visible": False,
            "range": [-1.25, 1.25],
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        hoverlabel={"bgcolor": "white", "font_size": 14},
        updatemenus=[
            {
                "buttons": [
                    {
                        "label": "Arborescent",
                        "method": "update",
                        "args": [
                            {"visible": [True, True, False, False]},
                            {"title": "Donjon arborescent"},
                        ],
                    },
                    {
                        "label": "Avec boucles",
                        "method": "update",
                        "args": [
                            {"visible": [False, False, True, True]},
                            {"title": "Donjon avec boucles"},
                        ],
                    },
                ],
                "direction": "down",
                "showactive": True,
                "x": 0,
                "xanchor": "left",
                "y": 1.12,
                "yanchor": "top",
            }
        ],
    )
    return figure


def _make_generator_figure(comparison_rows):
    methods = ["arborescent", "boucles"]
    metric_names = [
        ("average_path_length", "Longueur moyenne des chemins"),
        ("mean_steps_to_boss", "Pas moyens jusqu'au boss"),
        ("mean_unique_rooms", "Salles uniques visitees"),
    ]
    figure = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[title for _, title in metric_names],
    )

    for column, (key, _) in enumerate(metric_names, start=1):
        for method, color in zip(methods, ["#2f855a", "#d64545"]):
            values = []
            selected_rows = []
            for row in comparison_rows:
                if row["method"] == method:
                    selected_rows.append(row)
                    values.append(float(row[key]))

            average = statistics.mean(values)
            deviation = statistics.pstdev(values)
            figure.add_trace(
                go.Bar(
                    x=[method],
                    y=[average],
                    name=method,
                    marker_color=color,
                    error_y={
                        "type": "data",
                        "array": [deviation],
                        "visible": True,
                    },
                    showlegend=column == 1,
                    hovertemplate=(
                        "%{x}<br>Moyenne : %{y:.2f}<extra></extra>"
                    ),
                ),
                row=1,
                col=column,
            )

    figure.update_layout(
        title="Comparaison sur plusieurs donjons",
        height=420,
        barmode="group",
        legend_title="Generation",
    )
    return figure


def _make_page_rank_figure(dungeon, scores, walks):
    room_ids = list(dungeon.rooms)
    total_visits = sum(walks["visit_counts"].values())
    visit_probabilities = []

    for room_id in room_ids:
        visit_probabilities.append(
            walks["visit_counts"][room_id] / max(1, total_visits)
        )

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=room_ids,
            y=[scores[room_id] for room_id in room_ids],
            name="PageRank",
        )
    )
    figure.add_trace(
        go.Bar(
            x=room_ids,
            y=visit_probabilities,
            name="Part des visites",
        )
    )
    figure.update_layout(
        title="PageRank et visites simulees — donjon avec boucles",
        xaxis_title="Salle",
        yaxis_title="Part du score / des visites",
        barmode="group",
        height=430,
    )
    return figure


def _make_svd_figure(tree_svd, loop_svd):
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=tree_svd["ranks"],
            y=tree_svd["errors"],
            mode="lines+markers",
            name="Arborescent",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=loop_svd["ranks"],
            y=loop_svd["errors"],
            mode="lines+markers",
            name="Avec boucles",
        )
    )
    figure.update_layout(
        title="Approximation SVD des matrices d'adjacence",
        xaxis_title="Rang conserve",
        yaxis_title="Erreur relative",
        height=430,
    )
    return figure


def _metric_card(label, tree_value, loop_value):
    return (
        '<article class="card">'
        f"<h3>{label}</h3>"
        f'<p>Arborescent <strong>{tree_value}</strong></p>'
        f'<p>Avec boucles <strong>{loop_value}</strong></p>'
        "</article>"
    )


def create_dashboard(
    tree,
    looped,
    tree_scores,
    loop_scores,
    tree_walks,
    loop_walks,
    tree_svd,
    loop_svd,
    comparison_rows,
    output_path,
):
    tree_structure = graph_summary(tree)
    loop_structure = graph_summary(looped)
    cards = [
        _metric_card("Salles", tree_structure["rooms"], loop_structure["rooms"]),
        _metric_card(
            "Connexions",
            tree_structure["connections"],
            loop_structure["connections"],
        ),
        _metric_card("Cycles", tree_structure["cycles"], loop_structure["cycles"]),
        _metric_card(
            "Succes jusqu'au boss",
            f"{tree_walks['success_rate']:.1%}",
            f"{loop_walks['success_rate']:.1%}",
        ),
    ]

    figures = [
        _make_graph_figure(
            tree,
            looped,
            tree_scores,
            loop_scores,
            tree_walks,
            loop_walks,
        ),
        _make_generator_figure(comparison_rows),
        _make_page_rank_figure(looped, loop_scores, loop_walks),
        _make_svd_figure(tree_svd, loop_svd),
    ]

    figure_html = []
    for index, figure in enumerate(figures):
        figure_html.append(
            pio.to_html(
                figure,
                full_html=False,
                include_plotlyjs=True if index == 0 else False,
                config={
                    "responsive": True,
                    "scrollZoom": True,
                    "displaylogo": False,
                },
            )
        )

    legend = []
    for room_type, color in ROOM_COLORS.items():
        legend.append(
            f'<span><i style="background:{color}"></i>{room_type}</span>'
        )

    html = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Exploration visuelle des donjons</title>
  <style>
    body {{
      margin: 0;
      background: #edf2f7;
      color: #1a202c;
      font: 16px/1.5 system-ui, sans-serif;
    }}
    main {{ max-width: 1180px; margin: auto; padding: 28px 20px 60px; }}
    h1 {{ margin-bottom: 4px; }}
    .subtitle {{ color: #4a5568; margin-top: 0; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin: 22px 0;
    }}
    .card, section {{
      background: white;
      border-radius: 12px;
      box-shadow: 0 2px 10px #0000000d;
      padding: 16px 20px;
      margin-bottom: 18px;
    }}
    .card h3 {{ color: #4a5568; font-size: 14px; margin: 0 0 6px; }}
    .card p {{ display: flex; justify-content: space-between; margin: 4px 0; }}
    section h2 {{ margin: 4px 0; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; color: #4a5568; }}
    .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
    .legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%; }}
    .hint {{ color: #4a5568; font-size: 14px; }}
    @media (max-width: 600px) {{ main {{ padding: 18px 10px; }} }}
  </style>
</head>
<body>
  <main>
    <h1>Exploration visuelle des donjons</h1>
    <p class="subtitle">Comparaison interactive des structures et des analyses mathématiques.</p>
    <div class="cards">{''.join(cards)}</div>
    <section>
      <h2>Carte du donjon</h2>
      <p class="hint">Choisissez une structure dans le menu. Survolez une salle pour afficher son type, sa difficulté, son PageRank et ses visites.</p>
      <div class="legend">{''.join(legend)}</div>
      {figure_html[0]}
    </section>
    <section>
      <h2>Comparaison des générateurs</h2>
      <p class="hint">Les barres montrent la moyenne sur plusieurs donjons ; les traits indiquent l'écart-type.</p>
      {figure_html[1]}
    </section>
    <section>
      <h2>Importance et approximation</h2>
      <p class="hint">Compare les visites simulées avec PageRank, puis observe l'erreur SVD selon le rang conservé.</p>
      {figure_html[2]}
      {figure_html[3]}
    </section>
  </main>
</body>
</html>
"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
