"""Differential checks against byte-wise dependencies and interpreted integers."""
from collections import defaultdict
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gtsim_ranges import Dependencies, RegisterDependencies, Span
from gtsim_scalar import ScalarEvaluator
from gtsim_tilelang import INTEGER_TYPES, RegisterPressure, ScalarBinding, TIR, dtype_shape


def ranges():
    rng = random.Random(219)
    for local in (False, True):
        tracker = RegisterDependencies() if local else Dependencies()
        pressure = RegisterPressure() if local else None
        writers, readers, ends = {}, defaultdict(set), {}
        changes = defaultdict(lambda: [0] * 32)
        spaces = [("local", ptr, lane) for ptr in range(2) for lane in (0,1,7,31)]
        def bytes_of(spans):
            return {(span.space, byte) for span in spans for byte in range(span.begin, span.end)}
        def delta(lane, count, first, last):
            changes[first][lane] += count
            changes[last][lane] -= count
        for node in range(1000):
            def accesses():
                result = []
                for _ in range(rng.randrange(5)):
                    begin = rng.randrange(64)
                    result.append(Span(rng.choice(spaces), begin, min(64, begin + rng.randrange(1,17))))
                return result
            read = accesses() if node else []
            write = accesses() if node else [Span(space, 0, 64) for space in spaces]
            release = "R" if local or rng.randrange(2) else "D"
            r, w = bytes_of(read), bytes_of(write)
            expected = {("D", writers[slot]) for slot in r | w if slot in writers}
            if local:
                for slot in r:
                    if ends[slot] <= 2 * node:
                        delta(slot[0][2], 1, ends[slot], 2 * node + 1)
                        ends[slot] = 2 * node + 1
                for slot in w:
                    delta(slot[0][2], 1, 2 * node + 1, 2 * node + 2)
                    ends[slot] = 2 * node + 2
            for slot in w:
                expected.update(reader for reader in readers.pop(slot, ()) if reader[1] != node)
                writers[slot] = node
            for slot in r - w:
                readers[slot].add((release, node))
            options = dict(pressure=pressure) if local else dict(release=release)
            actual = tracker.access(read, node, **options)
            actual |= tracker.access(write, node, write=True, **options)
            assert actual == expected, (node, actual ^ expected)
        if local:
            assert dict(pressure.changes) == dict(changes)
    try:
        tracker = RegisterDependencies()
        tracker.access([Span(("local",0,0),4,8)],0,write=True)
        tracker.access([Span(("local",0,31),4,8)],1)
    except ValueError:
        pass
    else:
        raise AssertionError("uninitialized partial range accepted")


def expressions():
    rng = random.Random(713)
    ir = TIR.__new__(TIR)
    ir.nodes = []
    def add(kind, **data):
        ir.nodes.append(dict(type=kind, data=data)); return len(ir.nodes)-1
    name = add("ffi.String", value="x")
    ir.nodes[name]["data"] = "x"
    var = add("tirx.Var", name=name, dtype="int32")
    refs = [var] + [add("ir.IntImm", dtype="int32", value=n) for n in (-257,-129,-1,0,1,127,255,65537)]
    for _ in range(80):
        kind = rng.choice(["tirx.Add","tirx.Sub","tirx.Mul","tirx.FloorDiv","tirx.FloorMod"])
        # Limit expression depth while exercising overflow at intermediate nodes.
        left, right = rng.choice(refs[-12:]), rng.choice(refs[:9])
        node = add(kind, dtype="int32", a=left, b=right)
        refs.append(add("tirx.Cast", dtype=rng.choice(["int8","uint8","int32","uint32"]), value=node))
    zero = add("ir.IntImm", dtype="int32", value=0)
    one = add("ir.IntImm", dtype="int32", value=1)
    bad = add("tirx.FloorDiv", dtype="int32", a=one, b=zero)
    condition = add("tirx.LT", dtype="bool", a=var, b=zero)
    refs += [add("tirx.And",dtype="bool",a=condition,b=bad),
             add("tirx.Or",dtype="bool",a=condition,b=bad)]
    op = add("ir.Op"); ir.nodes[op]["data"] = "tirx.if_then_else"
    arguments = add("ffi.Array"); ir.nodes[arguments]["data"] = [condition,one,bad]
    refs.append(add("tirx.Call",dtype="int32",op=op,args=arguments))
    evaluator = ScalarEvaluator(ir,INTEGER_TYPES,dtype_shape)
    for x in (-2**31,-65537,-1,0,1,255,2**31-1):
        for ref in refs:
            results=[]
            for evaluate in (ir.scalar,evaluator):
                try:
                    results.append(("value",evaluate(ref,{var:x})))
                except ArithmeticError as error:
                    results.append((type(error).__name__,))
            assert results[0] == results[1], (x,ref,results)
    assert not evaluator.lane_invariant(var,{var:0},[var])
    assert evaluator.lane_invariant(var,{var:0},[])
    binding=ScalarBinding(refs[1],{},values={0:(7,11)},slots={0:[Span(("binding",var,0),0,8)]})
    for index in (0,1):
        reads=set()
        assert evaluator(var,{var:binding,"vector_index":index,"address_reads":reads}) == (7,11)[index]
        assert reads == set(binding.slots[0])
    assert not evaluator.lane_invariant(var,{var:binding},[])


if __name__ == "__main__":
    ranges()
    expressions()
    print("Exact interval dependencies, lifetimes and compiled integer semantics passed")
