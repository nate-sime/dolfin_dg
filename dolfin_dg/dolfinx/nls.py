import enum


class MatrixType(enum.Enum):
    monolithic = enum.auto()
    block = enum.auto()
    nest = enum.auto()

    def is_block_type(self):
        return self is not MatrixType.monolithic
