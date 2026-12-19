import inspect
import itertools
import operator

import pytest

import mytorch as torch
from mytorch._backend import xp
from mytorch.tensor import Tensor

# Unary operations. Example sum, exp, max.
# If you want to test one, just add its name here: its arguments are derived from
# its signature, and the reference is the backend function of the same name.
UNARY_OPS = ["exp", "sum", "max", "transpose"]

# Backend functions whose name differs from the Tensor method.
REFERENCE_NAMES = {"transpose": "swapaxes"}

# Values tried for every parameter a unary op declares. A parameter missing from
# this table fails collection instead of going silently untested.
PARAM_CANDIDATES = {
    "axis": [None, 0, -1, (0, 1)],
    "keepdims": [False, True],
    "dim0": [0, -1],
    "dim1": [1, -2],
}

# Operators apply to raw arrays too, so each is its own reference.
OPERATOR_CASES = [(operator.neg, ()), (operator.pow, (2,)), (operator.pow, (3,))]

UNARY_OP_SHAPES = [
    (4, 3),
    (2,),
    (2, 3),
    (1, 1, 1, 3),
    (4, 3, 2),
]


def _argument_combinations(method):
    """Every combination of candidate values for the parameters ``method`` declares.

    Required parameters go positionally, since the backend may name them
    differently (``dim0`` vs ``axis1``).
    """
    params = list(inspect.signature(method).parameters.values())[1:]  # skip self
    unknown = [p.name for p in params if p.name not in PARAM_CANDIDATES]
    if unknown:
        raise ValueError(f"add {unknown} to PARAM_CANDIDATES to cover {method.__qualname__}")

    n = sum(p.default is p.empty for p in params)
    for values in itertools.product(*(PARAM_CANDIDATES[p.name] for p in params)):
        yield values[:n], {p.name: v for p, v in zip(params[n:], values[n:], strict=True)}


def _cases():
    for name in UNARY_OPS:
        op, ref = getattr(torch, name), getattr(xp, REFERENCE_NAMES.get(name, name))
        for args, kwargs in _argument_combinations(getattr(Tensor, name)):
            yield pytest.param(op, ref, args, kwargs, id=f"{name}-{args}-{kwargs}")
    for op, args in OPERATOR_CASES:
        yield pytest.param(op, op, args, {}, id=f"{op.__name__}-{args}")


@pytest.fixture
def rng():
    return xp.random.default_rng(1234)


@pytest.mark.parametrize("shape", UNARY_OP_SHAPES)
@pytest.mark.parametrize("op, ref, args, kwargs", list(_cases()))
def test_unary_op_matches_backend(op, ref, args, kwargs, shape, rng):
    print((op, ref, args, kwargs, shape, rng))
    a = rng.standard_normal(shape)
    try:
        expected = ref(a, *args, **kwargs)
    except Exception as err:
        # Arguments the backend rejects for this shape must be rejected by Tensor too.
        with pytest.raises(type(err)):
            op(Tensor(a), *args, **kwargs)
        return

    out = op(Tensor(a), *args, **kwargs)
    assert isinstance(out, Tensor)
    assert torch.equal(out, Tensor(expected))
