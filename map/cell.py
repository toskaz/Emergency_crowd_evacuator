from enum import IntEnum

class CellType(IntEnum):
    EMPTY = 0
    WALL = 1
    EXIT = 2
    EVACUEE = 3
    DRONE = 4
    STAIRS = 5
    SMART_EVACUEE = 6

    @classmethod
    def _missing_(cls, value):
        if value == 7:  # Projects saved with the previous uneducated marker.
            return cls.EVACUEE
        return None


EVACUEE_CELLS = (CellType.EVACUEE, CellType.SMART_EVACUEE)
