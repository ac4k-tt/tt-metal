# SPDX-License-Identifier: Apache-2.0
"""CBs shared by Engram projection, network receivers and gate reduction."""

from typing import NamedTuple


class Buffer(NamedTuple):
    group: str
    index: int
    pages: int
    page_size: int = 4096
    dtype: str = "float32"


SHORT_ALIASES = {14: 21, 15: 22, 16: 23}
DEPTH = 3


def plan(t):
    height = 16 if t == 12 else 32
    operand = height * 64
    operands = ("proj2", "proj4")
    return [
        Buffer("grid", 11, 2 if t == 12 else 4, 2048, "bfloat16"),
        Buffer("net", 0, 9, operand, "bfloat16"),
        *(
            Buffer(group, index, 96 if group == "proj2" else DEPTH * 4, operand, "bfloat16")
            for index in (14, 15)
            for group in operands
        ),
        Buffer("net", 7, 512, 128, "uint32"),
        Buffer("net", 4, 2, 128),
        Buffer("gates", 9, 1),
        Buffer("roots", 9, 20),
        Buffer("gates", 1, 8),
        Buffer("gates", 2, 1),
        Buffer("gates", 3, 2),
        Buffer("gates", 5, 8),
        Buffer("gates", 6, 1, 128, "uint32"),
        Buffer("gates", 8, 1, 128, "uint32"),
        Buffer("roots", 10, 1),
        *(Buffer(group, 16, 2 if group == "proj2" else 4, operand, "bfloat16") for group in operands),
        *(
            Buffer(group, index, 56 if group == "proj2" else DEPTH * 16, 1088, "bfloat8_b")
            for index in (12, 13)
            for group in operands
        ),
        Buffer("gates", 18, 1),
        Buffer("gates", 20, 1),
        Buffer("gates", 19, 2 + t // 12),
    ]
