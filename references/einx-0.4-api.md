# einx 0.4.x API and backend reference

Companion to `SKILL.md` and `einx-cookbook.md`. Everything here is written against **einx 0.4.3** (the version currently documented at https://einx.readthedocs.io/en/latest/). Where behaviour is not stated on the documentation pages it was read from the 0.4.3 source (`einx/__init__.py`, `einx/_src/frontend/ops.py`, `einx/_src/frontend/removed_ops.py`, `einx/_src/frontend/util.py`, `einx/_src/frontend/backend.py`).

## Install and requirements

```bash
pip install einx                    # 0.4.x requires Python >= 3.10
pip install git+https://github.com/fferflo/einx.git   # latest source
pip install einx[torch]             # pulls PyTorch >= 2.2 and enforces the version
```

- Runtime dependencies: numpy, sympy (plus frozendict in the published 0.4.3 metadata).
- Other frameworks are optional and auto-detected; a missing framework surfaces as a backend error at call time, not at install time.
- Array API frameworks (Dask, CuPy via array-api-compat, ...) need `pip install array-api-compat`; the `arrayapi` backends are registered only once that module is importable.
- Only PyTorch has a version gate (`>= 2.2`, otherwise `ImportBackendError`). `einx[mlx]` exists in the packaging metadata but is undocumented.

## Operations

All operations accept `backend=None` (keyword-only on single-tensor ops) and `**parameters` for axis-size constraints. `graph=True` may be passed for any operation to return the compiled backend code instead of the result.

### Miscellaneous

| Operation | Signature | Purpose |
| --- | --- | --- |
| `einx.id` | `id(description, *tensors, backend=None, **parameters)` | Identity map; the elementary signature is `[] -> []`. Drives all shape transforms (permute, reshape, broadcast, stack/split/concat via `+`, diagonal). |
| `einx.dot` | `dot(description, *tensors, backend=None, **parameters)` | Dot product, elementary signature `[a], [a] -> []`. Multiple contraction axes/tensors contract sequentially in an unspecified order. |
| `einx.flip` | `flip(description, tensor, *, backend=None, **parameters)` | Reverse element order along all bracketed axes. |
| `einx.roll` | `roll(description, tensor, *, shift, backend=None, **parameters)` | Roll elements; `shift` is required and may be an int or a list matching the axes. |
| `einx.sort` | `sort(description, tensor, *, backend=None, **parameters)` | Ascending sort along the single bracketed axis. |
| `einx.softmax` | `softmax(description, tensor, *, backend=None, **parameters)` | Softmax over all values of the bracketed sub-tensor. |
| `einx.log_softmax` | `log_softmax(description, tensor, *, backend=None, **parameters)` | Log-softmax over all values of the bracketed sub-tensor. |

### Scalar (all take `*tensors` except `where`)

`add`, `subtract`, `multiply`, `true_divide`, `floor_divide`, `divide`, `logical_and`, `logical_or`, `where`, `less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `maximum`, `minimum`, `logaddexp` — signature `op(description, *tensors, backend=None, **parameters)`, except `where(description, mask, x, y, *, backend=None, **parameters)`.

Elementary operations: n-ary sum/product/max/min/logsumexp/AND/OR; binary subtract, divide (`true_divide`, `floor_divide`, `divide`), comparisons; ternary `where` (mask, true value, false value). Implicit output: use an input expression as output if it contains all axis names of the other inputs and the choice is unique.

### Reductions

`sum`, `mean`, `var`, `std`, `prod`, `count_nonzero`, `any`, `all`, `max`, `min`, `logsumexp` — signature `op(description, tensor, *, keepdims=None, backend=None, **parameters)`; elementary signature `[...] -> []`.

`keepdims` is deprecated: it emits a `DeprecationWarning` and will be removed. Use a flattened bracket axis `"a ([b])"` instead.

### Indexing

| Operation | Elementary signature | Notes |
| --- | --- | --- |
| `einx.get_at` | `[...], [n] -> []` | Value tensor first, then the coordinate tensor(s). 1-D value tensors also accept `[...], [] -> []`. Multiple coordinate tensors are concatenated; total length must equal the value tensor's bracketed rank. |
| `einx.set_at` | `[...], [n], [] -> [...]` | Update tensor last; implicit output = value tensor's input expression. |
| `einx.add_at` | `[...], [n], [] -> [...]` | Additive scatter. |
| `einx.subtract_at` | `[...], [n], [] -> [...]` | Subtractive scatter. |
| `einx.argmax` | `[...] -> [n]` | 1-D shorthand `[a] -> []`; implicit output replaces one bracketed expression with `[n]`. |
| `einx.argmin` | `[...] -> [n]` | As `argmax`. |
| `einx.argsort` | `[a] -> [a]` | Indices that would sort the single bracketed axis. |

There is no `update=`/`initial=` keyword and no `op=` parameter anywhere in 0.4.x.

## Expression solvers

The documented solvers are `einx.solve_shapes`, `einx.solve_axes` and `einx.matches` (docs page: `api/others/solvers.html`). They solve an expression against tensor shapes without computing any operation: no backend is selected, no tensor data is read (only `.shape`), and `None` may be passed for any unknown tensor.

Common parameters for all three:

- `description` (`str`) — comma-separated list of tensor expressions in einx notation. **Inputs only:** it must not contain `->`, otherwise `einx.errors.SyntaxError: The expression must not contain a '->' operator.` is raised.
- `*tensors` (`Tensor`) — tensors matching the description; accepts `None` for unknown shapes.
- `**parameters` — additional parameters that specify dimension sizes, e.g. `a=4`. They must be integral; a float constraint (`a=3.0`) fails to match. Unused integer constraints are ignored.

### `einx.solve_shapes(description, *tensors, **parameters) -> tuple[tuple[int, ...], ...]`

"Solve for the shapes of the einx expressions under the given constraints." Returns a tuple of shapes corresponding to the input tensors.

```python
>>> x = np.random.rand(3, 4)
>>> einx.solve_shapes("a b, c b a", x, None, c=3)
((3, 4), (3, 4, 3))
>>> einx.solve_shapes("a b, b c", None, None, a=3, b=4, c=5)   # nothing to pass in
((3, 4), (4, 5))
```

(The rendered docs print `((3, 4), (5, 4, 3))` for the first example — that is a documentation typo; `3` is correct.)

### `einx.solve_axes(description, *tensors, **parameters) -> Mapping[str, ArrayLike]`

"Solve for the length of all axes in an expression under the given constraints." Returns a mapping from axis name to length. If an axis is used with an ellipsis, its lengths are given as a list/array with one entry per repetition.

```python
>>> x = np.random.rand(3, 4)
>>> einx.solve_axes("a b, c b a", x, None, c=3)
{'a': 3, 'b': 4, 'c': 3}
>>> einx.solve_axes("a..., c a...", x, None, c=3)
{'a': array([3, 4], dtype=int32), 'c': 3}
>>> einx.solve_axes("a (b c)", np.zeros((3, 8)), b=2)          # compositions are solved too
{'a': 3, 'b': 2, 'c': 4}
```

Brackets in the expression are permitted and ignored while solving. Unnamed (numeric and `1`) axes are not reportable here: because the result maps axis *names* to lengths, `einx.solve_axes("a b 3", np.zeros((3, 4, 3)))` raises `ValueError: Maximum allowed dimension exceeded` even when the named axes are constrained. `solve_shapes`/`matches` do handle such expressions (`einx.matches("a b 3", np.zeros((3, 4, 3)))` is `True`; a mismatch raises `AxisSizeError`).

### `einx.matches(description, *tensors, **parameters) -> bool`

"Returns whether the given tensors match the einx expression description under the given constraints." `True` if they match, `False` otherwise.

```python
>>> x = np.random.rand(3, 4)
>>> einx.matches("a b", x)
True
>>> einx.matches("a b c", x)
False
>>> einx.matches("a b, b c", x, np.zeros((4, 5)))
True
```

`matches` is implemented as `solve_shapes` inside a bare `try/except`, so **every** failure becomes `False` — malformed syntax (`"a (b"`), rank mismatches, non-tensor arguments (lists), conflicting constraints, and even a stray `backend=...` keyword (read as an axis constraint named `backend`, which then fails). It is the right tool for assertions, but use `solve_shapes`/`solve_axes` when you need the underlying error.

### Related, undocumented in the API index

| Function | Behaviour |
| --- | --- |
| `einx.solve(description, *tensors, **parameters)` | Alias of `solve_axes`. |
| `einx.check(description, *tensors, **parameters)` | Deprecated: emits `DeprecationWarning`; use `einx.id` or `einx.matches`. |

## Adapters

Adapters turn an ordinary Python function into an einx operation. The wrapped function receives the *bracketed* sub-tensors.

| Namespace | `adapt_with_vmap` | `adapt_numpylike_reduce` | `adapt_numpylike_elementwise` |
| --- | --- | --- | --- |
| `einx.numpy` | — | yes | yes |
| `einx.jax` | yes | yes | yes |
| `einx.torch` | yes | yes | yes |
| `einx.tensorflow` | — | yes | yes |
| `einx.mlx` | yes | yes | yes |
| `einx.tinygrad` | — | yes | yes |
| `einx.arrayapi` | — | yes | yes |

`adapt_with_vmap` exists only where the framework provides `vmap` (JAX, PyTorch, MLX). Note that there is **no** `numpy.vmap`, `tensorflow.vmap`, `tinygrad.vmap` or `arrayapi.vmap` backend either.

Expected wrapped-function signatures:

```python
# adapt_with_vmap(op, signature=None): op sees only the non-vectorized dimensions
# requires jax (or torch / mlx)
@einx.jax.adapt_with_vmap
def einop(x, y):
    # shape of x is (b, c); shape of y is (c)
    return ...   # result shape must match the bracketed output expression

z = einop("a [b c] x, d [c] -> a d x [c b]", x, y)
```

```python
# adapt_numpylike_reduce(op): op(tensor, axis: tuple[int]) -> tensor with those axes removed
@einx.numpy.adapt_numpylike_reduce
def einreduce(x, axis):
    return 0.5 * np.sum(x ** 2, axis=axis)

y = einreduce("a [b] c -> c a", x)

# adapt_numpylike_elementwise(op): op(*tensors) -> tensor; inputs are equal-rank and broadcastable
@einx.numpy.adapt_numpylike_elementwise
def einelementwise(x, y):
    return np.where(x > 0, x, y)

z = einelementwise("b c, c -> b c", x, y)
```

Decorator and call form are equivalent. Framework builtins without an einx entry point can be wrapped directly, e.g. `einsolve = einx.jax.adapt_with_vmap(jnp.linalg.solve)`. `signature=` is accepted by `adapt_with_vmap` (undocumented in the parameters table) and is useful when the wrapped function's own signature is variadic or ambiguous, e.g. `einx.jax.adapt_with_vmap(normalize, signature="... -> ...")`.

The pre-0.4 generic entry points are gone: `einx.vmap` → `adapt_with_vmap`, `einx.reduce` → `adapt_numpylike_reduce`, `einx.elementwise` → `adapt_numpylike_elementwise`, `einx.vmap_with_axis` → one of the adapters.

## Backends

Every operation accepts `backend=`; when omitted, the backend is inferred from the argument tensor types.

| Framework | Backend names | Notes |
| --- | --- | --- |
| NumPy | `numpy`, `numpy.numpylike`, `numpy.einsum` | No `vmap` backend. |
| PyTorch | `torch`, `torch.numpylike`, `torch.einsum`, `torch.vmap` | Requires torch >= 2.2. `torch.vmap` does not support `get_at`. |
| JAX | `jax`, `jax.numpylike`, `jax.einsum`, `jax.vmap` | |
| TensorFlow | `tensorflow`, `tensorflow.numpylike`, `tensorflow.einsum` | No `vmap` backend; scatter ops are functional. |
| MLX | `mlx`, `mlx.numpylike`, `mlx.einsum`, `mlx.vmap` | |
| Tinygrad | `tinygrad`, `tinygrad.numpylike`, `tinygrad.einsum` | `tinygrad.numpylike` lacks `diagonal`. |
| Array API | `arrayapi`, `arrayapi.numpylike`, `arrayapi.einsum` | Needs `array-api-compat`; no update ops, no classical `split`. |

Facts worth relying on:

- The default `"{framework}"` backend is a hybrid: `numpylike` for most operations, `einsum` for `dot`. Forcing `"{framework}.numpylike"` rarely changes results; forcing `"{framework}.einsum"` narrows the supported operation set to `id`, `sum`, `multiply`, `dot` and raises `OperationNotSupportedError` for anything else.
- `*.vmap` backends do not implement the update ops (`set_at`, `add_at`, `subtract_at`), and `get_at` is unsupported on `*.einsum` backends.
- Backend inference: all-Python/NumPy scalar arguments select `numpy`; NumPy tensors may be mixed with exactly one other framework, whose default backend wins; two or more non-NumPy frameworks raise `BackendResolutionError`.
- Update ops are backend-dependent for duplicate indices and in-place behaviour: NumPy and PyTorch compile to in-place scatters and return the same tensor object; TensorFlow is functional. `graph=True` is the way to see which one runs.
- `with einx.backend.get("jax.vmap"): ...` sets a scoped default backend for the block.
- An unavailable backend *name* raises a plain `ValueError: Backend with name ... not found. Currently registered backends are: [...]`, which is distinct from `OperationNotSupportedError`.
- Compiled operations are cached per signature, so repeated calls have no interpretation overhead; under `jax.jit`, einx disappears from the traced program.

### Inspecting generated code

```python
>>> x = np.ones((2, 3))
>>> print(einx.sum("a [b]", x, graph=True))
import numpy as np
def op(a):
    a = np.sum(a, axis=1)
    return a
```

Shape of the output differs by backend family: `numpylike` emits reshape/transpose/matmul (and hand-built flat index arithmetic for `get_at`), `einsum` emits a single `np.einsum(...)`, `vmap` emits nested `jax.vmap(..., in_axes=..., out_axes=...)`. A pure identity such as `einx.id("a b -> a b", x)` compiles to `def op(a): return a`. Do not assert on this text in tests — the vmap nesting order is an implementation detail and differs even between doc pages.

## Errors

| Class | Raised when |
| --- | --- |
| `einx.errors.SyntaxError` | invalid expression syntax |
| `einx.errors.RankError` | expression rank cannot be determined |
| `einx.errors.AxisSizeError` | axis sizes cannot be determined or conflict |
| `einx.errors.SemanticError` | operation-specific requirements are violated |
| `einx.errors.OperationNotSupportedError` | the selected backend cannot implement the operation |
| `einx.errors.ImportBackendError` | a requested backend failed to import or initialise |
| `einx.errors.BackendResolutionError` | no (or several equally ranked) backends match the argument types |
| `einx.errors.CallOperationError` | the compiled function failed at runtime |
| `RemovedOperationError` | a pre-0.4 entry point was called; the message names the replacement. Defined in `einx/_src/frontend/removed_ops.py`, **not** exported through `einx` or `einx.errors` in 0.4.3 |

The docs do not document base classes, so do not assume these subclass builtin exceptions. Constructor parameter orders differ between classes (`SemanticError(message, invocation=None, pos=None)` vs `RankError(invocation, message, pos=None, constraints=None)`) — catch them by name rather than reconstructing them.

## Removed and deprecated in 0.4

| Name | Status | Replacement |
| --- | --- | --- |
| `einx.rearrange` | deprecated (`DeprecationWarning`), still functional | `einx.id` |
| `einx.check` | deprecated (`DeprecationWarning`) | `einx.id` / `einx.matches` |
| `keepdims=` on reductions | deprecated (`DeprecationWarning`) | flattened axis `"a ([b])"` |
| `einx.vmap` | removed (`RemovedOperationError`) | `einx.{framework}.adapt_with_vmap` |
| `einx.vmap_with_axis` | removed | one of the adapters |
| `einx.reduce` | removed | `einx.{framework}.adapt_numpylike_reduce` |
| `einx.elementwise` | removed | `einx.{framework}.adapt_numpylike_elementwise` |
| `einx.arange` | removed | `einx.id("a, b -> a b (1 + 1)", np.arange(5), np.arange(10))` |
| `einx.nn`, `einx.experimental.shard` | removed | implement directly |
| `cse=`, `op=`, `|` for `->`, list/tuple tensor args, implicit second input expressions | removed | explicit expressions / `np.asarray` |

## Known documentation bugs (do not copy)

These appear on the rendered 0.4.3 docs pages but are wrong or inconsistent with the library:

- `einx.argmax`/`einx.argmin` pages render the first example as `einx.argmaargmaxx(...)` / `einx.argmaargminx(...)`.
- The `einx.not_equal` page's examples all call `einx.equal(...)`.
- The `einx.solve_shapes` example prints `((3, 4), (5, 4, 3))` where the second shape should be `(3, 4, 3)`.
- The backends page passes an extra, undefined `y` in its `einx.sum("a [b]", x, y, ...)` examples.
- `gettingstarted/basics.html` passes two tensors to a one-argument `adapt_with_vmap` example.
- The `np.concatenate` mapping example assigns its einx result to `y`, shadowing the input named `y`.
