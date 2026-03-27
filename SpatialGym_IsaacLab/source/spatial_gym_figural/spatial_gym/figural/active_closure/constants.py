"""Constants for the Active Closure task."""

# Scene geometry
OBJECT_CENTER = (0.0, 0.0, 0.5)

# 6 fixed viewpoints — octahedron vertices (±X, ±Y, ±Z)
VIEW_DIRS: list[tuple[float, float, float]] = [
    (1, 0, 0),   # 0: front  (+X)
    (-1, 0, 0),  # 1: back   (-X)
    (0, 1, 0),   # 2: right  (+Y)
    (0, -1, 0),  # 3: left   (-Y)
    (0, 0, 1),   # 4: top    (+Z)
    (0, 0, -1),  # 5: bottom (-Z)
]
NUM_VIEWPOINTS = len(VIEW_DIRS)

# Action indices — must match action_set: ["noop", "view", "reveal", "submit"]
ACTION_NOOP, ACTION_VIEW, ACTION_REVEAL, ACTION_SUBMIT = 0, 1, 2, 3

# Difficulty presets: difficulty → removal_rate
DIFFICULTY_PRESETS: dict[int, float] = {
    1: 0.4,
    2: 0.6,
    3: 0.75,
}
