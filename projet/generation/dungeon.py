from generation.room import Room


class Dungeon:
    def __init__(self, name, entrance_id="entree", boss_id="boss"):
        self.name = name
        self.entrance_id = entrance_id
        self.boss_id = boss_id
        self.rooms = {}

    def add_room(self, room):
        if not isinstance(room, Room):
            raise TypeError("Une salle doit être un objet Room.")

        if room.id in self.rooms:
            raise ValueError("Cet identifiant de salle existe déjà.")

        self.rooms[room.id] = room

    def connect_rooms(self, first_id, second_id):
        if first_id == second_id:
            raise ValueError("Une salle ne peut pas être reliée à elle-même.")

        if first_id not in self.rooms or second_id not in self.rooms:
            raise ValueError("Les deux salles doivent exister dans le donjon.")

        first_room = self.rooms[first_id]
        second_room = self.rooms[second_id]

        if second_id not in first_room.neighbors:
            first_room.neighbors.append(second_id)

        if first_id not in second_room.neighbors:
            second_room.neighbors.append(first_id)

    def describe(self):
        lines = []

        for room in self.rooms.values():
            if room.neighbors:
                neighbors = ", ".join(room.neighbors)
            else:
                neighbors = "aucune"

            lines.append(
                f"{room.id} ({room.room_type}) -> {neighbors}"
            )

        return "\n".join(lines)

    def to_networkx(self):
        import networkx as nx

        graph = nx.Graph(name=self.name)

        for room in self.rooms.values():
            graph.add_node(
                room.id,
                room_type=room.room_type,
                difficulty=room.difficulty,
                reward=room.reward,
            )

        for room in self.rooms.values():
            for neighbor_id in room.neighbors:
                graph.add_edge(room.id, neighbor_id)

        return graph
