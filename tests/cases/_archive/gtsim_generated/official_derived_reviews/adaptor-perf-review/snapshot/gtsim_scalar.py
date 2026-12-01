"""Compile supported integer address expressions to Python bytecode.

Only whitelisted AST nodes are constructed; serialized IR text is never Python
source. Unhandled expressions retain the interpreter and its diagnostics.
Plans live for one block build, during which the device IR is immutable.
"""
import ast


class ScalarEvaluator:
    BINARY = {"tirx.Add": ast.Add, "tirx.Sub": ast.Sub, "tirx.Mul": ast.Mult,
              "tirx.FloorDiv": ast.FloorDiv, "tirx.FloorMod": ast.Mod}
    COMPARE = {"tirx.LT": ast.Lt, "tirx.LE": ast.LtE, "tirx.GT": ast.Gt,
               "tirx.GE": ast.GtE, "tirx.EQ": ast.Eq, "tirx.NE": ast.NotEq}
    BIT = {"tirx.bitwise_and": ast.BitAnd, "tirx.bitwise_or": ast.BitOr,
           "tirx.bitwise_xor": ast.BitXor, "tirx.shift_left": ast.LShift,
           "tirx.shift_right": ast.RShift}

    def __init__(self, ir, integer_types, dtype_shape):
        self.ir, self.integer_types, self.dtype_shape = ir, integer_types, dtype_shape
        self.integer_dtypes = set(integer_types) | {"bool"}
        self.slow = ir.scalar
        self.plans = {}
        self.trees = {}
        self.variables = {}

    @staticmethod
    def call(name, *args):
        return ast.Call(ast.Name(name, ast.Load()), list(args), [])

    def integer(self, value, dtype):
        dtype = self.dtype_shape(dtype)[0]
        if dtype == "bool":
            return self.call("bool", value)
        modulus, unsigned = self.integer_types[dtype]
        if unsigned:
            return ast.BinOp(value, ast.BitAnd(), ast.Constant(modulus - 1))
        bias = modulus // 2
        return ast.BinOp(ast.BinOp(ast.BinOp(value, ast.Add(), ast.Constant(bias)),
                                  ast.BitAnd(), ast.Constant(modulus - 1)), ast.Sub(), ast.Constant(bias))

    def tree(self, ref):
        if ref in self.trees:
            return self.trees[ref]
        kind, data = self.ir.kind(ref), self.ir.data(ref)
        variables = set()
        def child(index):
            result = self.tree(index)
            variables.update(self.variables[index])
            return result
        env = ast.Name("env", ast.Load())
        fallback = self.call("slow", ast.Constant(ref), env)
        tree = fallback
        if kind == "ir.IntImm":
            tree = ast.Constant(self.slow(ref, {}))
        elif kind == "tirx.StringImm":
            tree = ast.Constant(self.ir.data(data["value"]))
        elif kind == "tirx.Var" and self.dtype_shape(data["dtype"])[0] in self.integer_dtypes:
            variables.add(ref)
            tree = self.integer(self.call("variable", ast.Constant(ref), env), data["dtype"])
        elif kind in self.BINARY and self.dtype_shape(data["dtype"])[0] in self.integer_dtypes:
            tree = self.integer(ast.BinOp(child(data["a"]), self.BINARY[kind](), child(data["b"])), data["dtype"])
        elif kind in self.COMPARE:
            tree = ast.Compare(child(data["a"]), [self.COMPARE[kind]()], [child(data["b"])])
        elif kind in ("tirx.And", "tirx.Or"):
            tree = ast.BoolOp(ast.And() if kind == "tirx.And" else ast.Or(),
                             [self.call("bool", child(data[key])) for key in ("a", "b")])
        elif kind == "tirx.Not":
            tree = ast.UnaryOp(ast.Not(), child(data["a"]))
        elif kind == "tirx.Cast" and self.dtype_shape(data["dtype"])[0] in self.integer_dtypes:
            tree = self.integer(child(data["value"]), data["dtype"])
        elif kind == "tirx.Call":
            name, args = self.ir.call(ref)
            if name in self.BIT and len(args) == 2:
                tree = self.integer(ast.BinOp(child(args[0]), self.BIT[name](), child(args[1])), data["dtype"])
            elif name == "tirx.if_then_else" and len(args) == 3:
                tree = ast.IfExp(child(args[0]), child(args[1]), child(args[2]))
        if tree is fallback:
            # Memory, bindings and special calls can depend on the lane or
            # mutate address dependency sets. Never classify these as constant.
            variables.add(None)
        self.trees[ref], self.variables[ref] = tree, variables
        return tree

    def variable(self, ref, env):
        value = env.get(ref)
        if type(value) in (int, bool):
            return value
        return self.slow(ref, env)

    def __call__(self, ref, env):
        plan = self.plans.get(ref)
        if plan is None:
            body = self.tree(ref)
            args = ast.arguments(posonlyargs=[], args=[ast.arg(arg="env")], vararg=None,
                                 kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
            expression = ast.fix_missing_locations(ast.Expression(ast.Lambda(args, body)))
            plan = eval(compile(expression, "<TIR integer expression>", "eval"),
                        {"__builtins__": {}, "bool": bool, "variable": self.variable, "slow": self.slow})
            self.plans[ref] = plan
        return plan(env)

    def lane_invariant(self, ref, env, thread_variables):
        self.tree(ref)
        variables = self.variables[ref]
        return None not in variables and not variables.intersection(thread_variables) and all(
            type(env.get(var)) in (int, bool) for var in variables)
