class Room:
    def __init__(self, room_id, room_type, difficulty=1, reward=None):
        self.id = room_id
        self.room_type = room_type
        self.difficulty = difficulty
        self.reward = reward
        self.neighbors = []
