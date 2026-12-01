"""Conservative proof of CTA equivalence under uniform global-address translation.

This is a sufficient condition, not a pattern match for GEMM. All uses of block
coordinates must be accounted for. Integer arithmetic is checked over the whole
launch, including loop/thread ranges; wrapping or unknown bounds reject reuse.
The ordinary builder remains the authority for unsupported programs.
"""
from dataclasses import dataclass
from math import prod


class NotTranslatable(Exception):
    pass


ZERO = (0, 0, 0)


@dataclass(frozen=True)
class Affine:
    """Whole-launch bounds plus a constant derivative for each block axis.

    The block-independent remainder may still depend on thread/loop indices.
    Bounds describe the entire expression, not just its value in CTA zero.
    """
    low: int
    high: int
    shift: tuple = ZERO


def check(ok, reason):
    if not ok:
        raise NotTranslatable(reason)


def coordinates(block, grid, swizzle=0):
    nx, ny, _ = grid
    z, linear = divmod(block, nx * ny)
    y, x = divmod(linear, nx)
    if swizzle:
        panel, offset = divmod(linear, nx * swizzle)
        height = min(swizzle, ny - panel * swizzle)
        x, y = divmod(offset, height)
        if panel % 2:
            x = nx - 1 - x
        y += panel * swizzle
    return x, y, z


class TranslationProof:
    def __init__(self, ir, grid, element_bits):
        self.ir, self.grid, self.bits = ir, grid, element_bits
        self.shifts = {}
        self.env = {ref: Affine(value, value) for ref, value in ir.bindings.items()}

    def bounded(self, value, dtype):
        check(dtype.startswith(('int', 'uint')) and 'x' not in dtype, 'non-scalar address arithmetic')
        unsigned = dtype.startswith('u')
        bits = int(dtype[4:] if unsigned else dtype[3:])
        low, high = (0, 2**bits-1) if unsigned else (-2**(bits-1), 2**(bits-1)-1)
        check(low <= value.low <= value.high <= high, 'address arithmetic may wrap')
        return value

    def affine(self, ref, env):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind == 'ir.IntImm':
            value = ir.scalar(ref, {})
            return Affine(value, value)
        if kind == 'tirx.Var':
            check(ref in env, 'unbounded address variable')
            return env[ref]
        if kind == 'tirx.Cast':
            return self.bounded(self.affine(d['value'], env), d['dtype'])
        if kind == 'tirx.Call':
            name, args = ir.call(ref)
            if name == 'tl.ppu_to_uniform_b32' and len(args) == 1:
                return self.bounded(self.affine(args[0], env), d['dtype'])
        check(kind in ('tirx.Add', 'tirx.Sub', 'tirx.Mul', 'tirx.FloorDiv', 'tirx.FloorMod',
                       'tirx.Min', 'tirx.Max'), 'non-affine address expression: ' + kind)
        a, b = self.affine(d['a'], env), self.affine(d['b'], env)
        if kind == 'tirx.Add':
            result = Affine(a.low+b.low, a.high+b.high, tuple(x+y for x,y in zip(a.shift,b.shift)))
        elif kind == 'tirx.Sub':
            result = Affine(a.low-b.high, a.high-b.low, tuple(x-y for x,y in zip(a.shift,b.shift)))
        elif kind == 'tirx.Mul':
            check(a.shift == ZERO or b.low == b.high, 'block coefficient varies within CTA')
            check(b.shift == ZERO or a.low == a.high, 'block coefficient varies within CTA')
            values = [x*y for x in (a.low,a.high) for y in (b.low,b.high)]
            result = Affine(min(values), max(values), tuple(x*b.low+y*a.low for x,y in zip(a.shift,b.shift)))
        elif kind in ('tirx.FloorDiv', 'tirx.FloorMod'):
            check(b.low == b.high and b.low > 0 and all(x % b.low == 0 for x in a.shift),
                  'block-dependent division or remainder')
            result = (Affine(a.low//b.low, a.high//b.low, tuple(x//b.low for x in a.shift))
                      if kind == 'tirx.FloorDiv' else Affine(0, b.low-1))
        else:
            check(a.shift == b.shift == ZERO, 'block-dependent min/max')
            op = min if kind == 'tirx.Min' else max
            result = Affine(op(a.low,b.low), op(a.high,b.high))
        return self.bounded(result, d['dtype'])

    def constant(self, ref, env):
        a = self.affine(ref, env)
        check(a.low == a.high and a.shift == ZERO, 'nonconstant extent or stride')
        return a.low

    def record(self, ptr, coefficients):
        # One translation per allocation preserves all pairwise overlap tests
        # within a CTA, including reads, writes and atomics through its views.
        check(ptr in self.ir.tensors, 'non-parameter global pointer')
        bits = self.bits[self.ir.types[ptr]]
        check(all(x*bits % 8 == 0 for x in coefficients), 'sub-byte global translation')
        shifts = tuple(x*bits//8 for x in coefficients)
        check(ptr not in self.shifts or self.shifts[ptr] == shifts,
              'accesses to one tensor translate differently')
        self.shifts[ptr] = shifts

    def buffer(self, ref, env):
        d = self.ir.data(ref, 'tirx.Buffer')
        shape = [self.constant(r, env) for r in self.ir.data(d['shape'])]
        strides = [self.constant(r, env) for r in self.ir.data(d['strides'])]
        offset = self.constant(d['elem_offset'], env)
        check(shape and min(shape) > 0 and offset >= 0, 'invalid buffer extent')
        if not strides:
            strides = [prod(shape[i+1:]) for i in range(len(shape))]
        check(len(shape) == len(strides) and min(strides) > 0, 'invalid strides')
        check(d['dtype'] in self.bits, 'packed buffer dtype')
        return d, shape, strides

    def access(self, d, env):
        ir = self.ir
        buf, shape, strides = self.buffer(d['buffer'], env)
        ptr = buf['data']
        if ptr not in ir.tensors:
            for index in ir.data(d['indices']):
                self.independent(index, env)
            if d.get('predicate'):
                self.independent(d['predicate'], env)
            return
        check(not d.get('predicate'), 'inline memory predicate')
        indices = ir.data(d['indices'])
        check(len(indices) == len(shape), 'buffer rank mismatch')
        shifts = [0, 0, 0]
        for ref, extent, stride in zip(indices, shape, strides):
            width = 1
            if ir.kind(ref) == 'tirx.Ramp':
                ramp = ir.data(ref)
                check(self.constant(ramp['stride'], env)*stride == 1, 'noncontiguous vector')
                width = self.constant(ramp['lanes'], env)
                ref = ramp['base']
            a = self.affine(ref, env)
            check(width > 0 and a.low >= 0 and a.high+width <= extent,
                  'cannot prove global bounds for every CTA')
            shifts = [x+y*stride for x,y in zip(shifts,a.shift)]
        check(buf['dtype'] == ir.types[ptr], 'reinterpreted global buffer')
        self.record(ptr, shifts)

    def independent(self, ref, env):
        """Visit every semantic operand. Unknown syntax fails closed."""
        if not ref:
            return
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind in ('ir.IntImm', 'ir.FloatImm', 'tirx.StringImm'):
            return
        if kind == 'tirx.Var':
            check(ref not in env or env[ref].shift == ZERO, 'block coordinate used outside global address')
            return
        if kind == 'tirx.BufferLoad':
            self.access(d, env)
            check(not d['dtype'].startswith(('int', 'uint', 'bool')), 'integer data may change control or addresses')
            return
        if kind == 'tirx.Call':
            name, args = ir.call(ref)
            # Annotations can affect lowering/validation (e.g. AIU commit/wait).
            # They are semantic operands too, even when no DAG field stores them.
            if d.get('annotations'):
                for value in ir.mapping(d['annotations']).values():
                    self.independent(value, env)
            if name == 'tl.ppu_aiu_load':
                check(len(args) == 12, 'AIU argument count')
                for i, arg in enumerate(args):
                    if i not in (7, 8):
                        self.independent(arg, env)
                x, y = (self.affine(args[i], env) for i in (7, 8))
                dimx, dimy, width, height, pitch = (self.constant(args[i], env) for i in range(2, 7))
                check(min(width,height)>0 and pitch >= dimx and pitch%2 == 0 and
                      x.low >= 0 and x.high+width <= dimx and y.low >= 0 and y.high+height <= dimy and
                      all(c%2 == 0 for c in x.shift), 'cannot prove AIU rectangle bounds')
                self.record(args[1], tuple(a//2+b*(pitch//2) for a,b in zip(x.shift,y.shift)))
                return
            if name == 'tirx.tvm_access_ptr' and len(args) == 5 and args[1] in ir.tensors:
                check(ir.data(args[0])['dtype'] == ir.types[args[1]],
                      'reinterpreted global intrinsic pointer')
                check(ir.types[args[1]] in ('float16','bfloat16','float32','float64','custom[tfloat32]',
                                         'float8_e4m3','float8_e8m0fnu'), 'integer intrinsic source')
                for i in (0, 3, 4):
                    self.independent(args[i], env)
                a = self.affine(args[2], env)
                check(a.low >= 0, 'negative intrinsic source')
                # The builder validates access width; cap relocation to int64 bytes here.
                check(a.high < 2**60, 'intrinsic address overflow')
                self.record(args[1], a.shift)
                return
            for arg in args:
                self.independent(arg, env)
            return
        fields = {
            'tirx.Cast': ('value',), 'tirx.Broadcast': ('value','lanes'),
            'tirx.Ramp': ('base','stride','lanes'), 'tirx.Not': ('a',),
            'tirx.Select': ('condition','true_value','false_value'),
        }
        binary = ('Add','Sub','Mul','Div','FloorDiv','FloorMod','Min','Max','LT','LE','GT','GE','EQ','NE','And','Or')
        keys = fields.get(kind, ('a','b') if kind in ('tirx.'+s for s in binary) else None)
        check(keys is not None, 'unhandled expression: ' + kind)
        for key in keys:
            self.independent(d[key], env)

    def walk(self, ref, env):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind == 'tirx.SeqStmt':
            for child in ir.data(d['seq']):
                self.walk(child, env)
        elif kind == 'tirx.AttrStmt':
            attr = ir.data(d['attr_key'])
            nested = dict(env)
            if attr == 'thread_extent':
                axis = ir.data(d['node'])
                tag = ir.data(axis['thread_tag'])
                count = self.constant(d['value'], env)
                check(tag in ir.launch and count == ir.launch[tag], 'launch declaration mismatch')
                shift = tuple(int(tag == 'blockIdx.'+c) for c in 'xyz')
                nested[axis['var']] = Affine(0, count-1, shift)
            else:
                self.independent(d['value'], env)
                if attr == 'tl.assume':
                    self.independent(d['node'], env)
            self.walk(d['body'], nested)
        elif kind == 'tirx.For':
            lo, count = self.constant(d['min'], env), self.constant(d['extent'], env)
            check(count > 0, 'empty or variable loop')
            if d.get('step'):
                check(self.constant(d['step'], env) == 1, 'nonunit loop step')
            self.walk(d['body'], {**env, d['loop_var']: Affine(lo,lo+count-1)})
        elif kind == 'tirx.IfThenElse':
            self.independent(d['condition'], env)
            self.walk(d['then_case'], dict(env))
            if d['else_case']:
                self.walk(d['else_case'], dict(env))
        elif kind in ('tirx.DeclBuffer','tirx.AllocBuffer'):
            buf, _, _ = self.buffer(d['buffer'], env)
            check(kind != 'tirx.AllocBuffer' or buf['data'] not in ir.tensors,
                  'global allocation requires per-CTA validation')
        elif kind == 'tirx.Bind':
            self.independent(d['value'], env)
            try:
                env[d['var']] = self.affine(d['value'], env)
            except NotTranslatable:
                env.pop(d['var'], None)
        elif kind == 'tirx.BufferStore':
            self.access(d, env)
            self.independent(d['value'], env)
        elif kind == 'tirx.Evaluate':
            self.independent(d['value'], env)
        else:
            raise NotTranslatable('unhandled statement: ' + kind)

    def prove(self):
        check(tuple(self.grid) == tuple(self.ir.launch.get('blockIdx.'+c, 1) for c in 'xyz'),
              'grid does not match IR launch')
        check(not self.ir.input_values, 'integer input tensors require per-CTA evaluation')
        self.walk(self.ir.body, dict(self.env))
        return {self.ir.tensors[ptr]: value for ptr,value in sorted(self.shifts.items())}


def translation_plan(ir, grid, element_bits):
    try:
        return TranslationProof(ir, grid, element_bits).prove(), None
    except NotTranslatable as error:
        return None, str(error)
