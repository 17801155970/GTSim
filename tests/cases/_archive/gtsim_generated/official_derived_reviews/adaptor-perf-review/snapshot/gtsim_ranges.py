"""Exact byte-range partitions for dependency and register lifetime analysis.

Each boundary is introduced by an actual access. Splitting copies immutable
state, so differently typed and partially overlapping views still alias by byte.
"""
from bisect import bisect_right
from functools import lru_cache
from typing import NamedTuple


class Span(NamedTuple):
    space: tuple
    begin: int
    end: int


def footprint(spans):
    """Union overlapping spans per address space; accept legacy byte slots too."""
    spaces = {}
    for span in spans:
        if len(span) == 2:
            space, begin = span
            end = begin + 1
        else:
            space, begin, end = span
        if begin < end:
            spaces.setdefault(space, []).append((begin, end))
    for space, intervals in spaces.items():
        intervals.sort()
        lo, hi = intervals[0]
        for begin, end in intervals[1:]:
            if begin <= hi:
                hi = max(hi, end)
            else:
                yield Span(space, lo, hi)
                lo, hi = begin, end
        yield Span(space, lo, hi)


class State(NamedTuple):
    writer: object = None
    readers: frozenset = frozenset()
    live_end: int = 0


class Partition:
    def __init__(self):
        self.bounds = [0]
        self.states = [State()]

    def copy(self):
        other = Partition()
        other.bounds, other.states = self.bounds.copy(), self.states.copy()
        return other

    def split(self, address):
        index = bisect_right(self.bounds, address) - 1
        if self.bounds[index] != address:
            self.bounds.insert(index + 1, address)
            self.states.insert(index + 1, self.states[index])
            index += 1
        return index

    def segments(self, begin, end):
        first = self.split(begin)
        last = self.split(end)
        for index in range(first, last):
            yield index, self.bounds[index + 1] - self.bounds[index], self.states[index]


class Dependencies:
    def __init__(self):
        self.spaces = {}

    def access(self, spans, node, *, write=False, release="R", pressure=None, local=False, normalized=False):
        deps = set()
        for span in spans if normalized else footprint(spans):
            table = self.spaces.get(span.space)
            if table is None:
                table = self.spaces[span.space] = Partition()
            for index, size, state in table.segments(span.begin, span.end):
                if local and not write and state.writer is None:
                    raise ValueError(f"uninitialized local operand in {span}")
                if state.writer is not None:
                    deps.add(("D", state.writer))
                if write:
                    deps.update(reader for reader in state.readers if reader[1] != node)
                    if pressure is not None:
                        pressure.interval(span.space[2], size, 2 * node + 1, 2 * node + 2)
                    table.states[index] = State(node, frozenset(), 2 * node + 2)
                else:
                    end = state.live_end
                    if pressure is not None and end <= 2 * node:
                        pressure.interval(span.space[2], size, end, 2 * node + 1)
                        end = 2 * node + 1
                    table.states[index] = State(state.writer, state.readers | {(release, node)}, end)
        return deps


@lru_cache(maxsize=1024)
def memory_footprint(space, starts, width, element_bytes):
    return tuple(footprint(Span(space, start * element_bytes, (start + width) * element_bytes)
                           for start in starts))


@lru_cache(maxsize=4096)
def register_footprint(spans):
    """Union by byte first, then group lanes with identical accessed intervals."""
    grouped = {}
    for span in footprint(spans):
        kind, allocation, lane = span.space
        key = ((kind, allocation), span.begin, span.end)
        grouped[key] = grouped.get(key, 0) | (1 << lane)
    return tuple((space, begin, end, mask) for (space, begin, end), mask in grouped.items())


@lru_cache(maxsize=256)
def lanes_in(mask):
    return tuple(lane for lane in range(32) if mask & (1 << lane))


class RegisterDependencies:
    """Share register state across lanes until an access makes them diverge.

    Splitting a lane group copies its interval partition. At most 32 groups
    exist per allocation, with exact byte aliasing inside each group.
    """
    def __init__(self):
        self.allocations = {}

    def access(self, spans, node, *, write=False, pressure=None):
        deps = set()
        for space, begin, end, mask in register_footprint(tuple(spans)):
            groups = self.allocations.setdefault(space, [((1 << 32) - 1, Partition())])
            for position in range(len(groups)):
                group_mask, table = groups[position]
                active = group_mask & mask
                if not active:
                    continue
                if active != group_mask:
                    groups.append((group_mask ^ active, table.copy()))
                    groups[position] = (active, table)
                for index, size, state in table.segments(begin, end):
                    if not write and state.writer is None:
                        raise ValueError(f"uninitialized local operand in {space} [{begin},{end})")
                    if state.writer is not None:
                        deps.add(("D", state.writer))
                    if write:
                        deps.update(reader for reader in state.readers if reader[1] != node)
                        if pressure is not None:
                            pressure.lane_interval(lanes_in(active), size, 2 * node + 1, 2 * node + 2)
                        table.states[index] = State(node, frozenset(), 2 * node + 2)
                    else:
                        last = state.live_end
                        if pressure is not None and last <= 2 * node:
                            pressure.lane_interval(lanes_in(active), size, last, 2 * node + 1)
                            last = 2 * node + 1
                        table.states[index] = State(state.writer, state.readers | {("R", node)}, last)
        return deps
