---
name: einx
description: Use when writing, refactoring, debugging, or reviewing Python tensor code that uses einx 0.4.x across NumPy, PyTorch, JAX, TensorFlow, MLX, Tinygrad, or the Python Array API. Translates reshape/permute/einsum/einops/vmap/gather/scatter/reduction/sort code into einx expressions, selects backends, adapts custom operations, checks shapes with the expression solvers, and fixes shape, bracket, adapter, and axis-constraint errors.
---

# einx

Use this skill when the task involves authoring, translating, optimizing, or debugging tensor code with `einx`.

## Version scope

Targets **einx 0.4.x** (0.4.3 is current; `pip install einx`, Python ≥ 3.10). Version 0.4.0 was a breaking release: `einx.rearrange` was renamed to `einx.id`, `keepdims` was deprecated, and `einx.{vmap,reduce,elementwise,vmap_with_axis,arange,check}` were removed or deprecated in favour of adapters and solvers.

- Write only 0.4 forms. Never emit `op=`, `cse=`, `keepdims=`, an implicit second input expression, or `|` instead of `->`.
- When touching older code, migrate it with the table in "Migration from einx < 0.4".
- Details: `references/einx-cookbook.md` (patterns, translation tables, error triage) and `references/einx-0.4-api.md` (full API, backends, adapters, errors).

## Core model

Every einx call has the form

```python
outputs = einx.OP("input_exprs -> output_exprs", *tensors, backend=None, **axis_sizes)
```

The expression is a *vectorization* of an elementary operation, defined by analogy with loop notation:

1. **Full signature** — names are tensor dimensions, `,` separates tensors, `->` separates inputs from outputs.
2. **Elementary signature** — sub-expressions in `[...]` are the tensors handed to the elementary operation.
3. **Vectorization** — every unbracketed axis becomes one loop; the loop indices index into the bracketed sub-tensors.

For example, `einx.dot("b q [k] h, b [k] h c -> b q h c", x, y)` has elementary signature `[k], [k] -> []` and is read as:

```python
# loop notation: one loop per vectorized axis
for b in range(...):
    for q in range(...):
        for h in range(...):
            for c in range(...):
                z[b, q, h, c] = dot(x[b, q, :, h], y[b, :, h, c])
```

Rules that follow from this analogy:

- Reusing an axis name ties its size across tensors, output positions, and constraints.
- The order of **vectorized** axes in the output is a permutation (transpose-like).
- The order of **non-vectorized** (bracketed) axes is only the elementary signature, not a permutation; 0.4 rejects reordering them in some operations, e.g. `einx.softmax("a [b c] -> a [c b]", x)` is invalid.
- Use explicit output expressions while developing; rely on implicit outputs only for simple, unambiguous cases.
- einx never literally runs Python loops: it compiles the expression to backend calls. Pass `graph=True` to inspect the generated code.

## Operation selection

Choose the elementary operation first, then write the vectorization expression.

| Goal | Use | Typical pattern |
| --- | --- | --- |
| Permute, reshape, squeeze, expand, broadcast, flatten, unflatten, stack, split, concatenate, meshgrid, diagonal extraction, identity | `einx.id` | `"b h w c -> b (h w) c"`, `"a b b -> a b"` |
| Elementwise arithmetic, comparison, logic, `where`, min/max, logaddexp | `einx.add`, `einx.multiply`, `einx.where`, ... | `"b h w c, c -> b h w c"` |
| Reduce axes | `einx.sum`, `mean`, `var`, `std`, `prod`, `count_nonzero`, `any`, `all`, `max`, `min`, `logsumexp` | `"b [h w] c -> b c"` |
| Dot-like contraction | `einx.dot` | `"... [c_in], [c_in] c_out -> ... c_out"` |
| Axis-local, shape-preserving ops | `einx.softmax`, `log_softmax`, `sort`, `argsort`, `flip`, `roll(shift=...)` | `"b q [k] h"` |
| Gather/index lookup | `einx.get_at` | `"b [h w] c, b p [2] -> b p c"` |
| Scatter/update (set, add, subtract) | `einx.set_at`, `add_at`, `subtract_at` | `"b [h w] c, b p [2], b p c -> b [h w] c"` |
| Arg coordinates | `einx.argmax`, `einx.argmin` | `"a [b c] -> a [2]"` |
| Shape checking / axis solving | `einx.matches`, `einx.solve_shapes`, `einx.solve_axes` | `einx.matches("b t c", x)` |
| Custom elementary operation | backend adapter | `einx.torch.adapt_with_vmap(op)`, `einx.numpy.adapt_numpylike_reduce(op)` |

These are the complete built-in namespaces: scalar (`add`, `subtract`, `multiply`, `true_divide`, `floor_divide`, `divide`, `logical_and`, `logical_or`, `where`, `less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `maximum`, `minimum`, `logaddexp`), reduction (`sum`, `mean`, `var`, `std`, `prod`, `count_nonzero`, `any`, `all`, `max`, `min`, `logsumexp`), indexing (`get_at`, `set_at`, `add_at`, `subtract_at`, `argmax`, `argmin`, `argsort`) and misc (`id`, `dot`, `flip`, `roll`, `sort`, `softmax`, `log_softmax`). Do not invent operations.

## Expression rules to preserve

1. **Brackets are semantic, not decorative.** They identify the sub-tensor consumed by the elementary operation, and their count must match its signature: `einx.sum("a b [c] -> a b", x)` is valid, `einx.sum("a b [c] -> a b [c]", x)` raises. Brackets within one tensor may be non-adjacent (`einx.sum("[a] b [c] -> b", x)`).
2. **Scalar elementwise ops normally have no brackets.** Example: `einx.multiply("b h w c, c -> b h w c", x, scale)`.
3. **Reductions bracket the reduced axes.** `einx.mean("b [h w] c", x)` implicitly returns `b c`; `einx.mean("b [h w] c -> b c", x)` is the explicit form. With no brackets, brackets are placed implicitly around the axes missing from the output: `einx.sum("a b -> a", x)` is `einx.sum("a [b] -> a", x)`.
4. **Keep reduced axes with a flattened bracket axis, not `keepdims`.** `keepdims` is deprecated (emits `DeprecationWarning`); write `einx.sum("a ([b])", x)` instead of `einx.sum("a [b]", x, keepdims=True)`.
5. **Dot contracts same-named bracketed axes** and always has elementary signature `[a], [a] -> []` (several axes or tensors contract sequentially in an unspecified order — do not rely on that order). If there are no brackets, brackets are placed implicitly around axes missing from the output: `einx.dot("a b, b c -> a c", x, y)` equals `einx.dot("a [b], [b] c -> a c", x, y)`. Explicit brackets are clearer in reviews.
6. **Repeated vectorized axis names in one input extract the diagonal** before the operation: `einx.id("a b b c -> a b c", x)`, `einx.sum("[a] b b c", x)`. Inside brackets the rule does not apply — `einx.sum("a [b b] c", x)` still sums two distinct axes.
7. **Every input expression must be written out.** The 0.4 removal of implicit second inputs means `einx.dot("b [c_in] -> b [c_out]", x, w)` and `einx.add("b [c]", x, b)` are gone; write `"b [c_in], [c_in] c_out -> b c_out"` and `"b c, c -> b c"`.
8. **Indexing uses coordinate vectors.** `get_at` has elementary signature `[...], [n] -> []`; for 1-D value tensors scalar indices are accepted (`[...], [] -> []`). Multiple coordinate tensors are concatenated, and their total length must equal the number of bracketed value axes. `get_at` is not supported by `*.einsum` backends.
9. **Update ops take the update tensor last.** `set_at`/`add_at`/`subtract_at` have signature `[...], [n], [] -> [...]` (no `update=`/`initial=` keyword); the implicit output is the value tensor's input expression. Update order and in-place behaviour are backend-dependent — inspect with `graph=True`.
10. **Arg ops return coordinates.** `argmax`/`argmin` have signature `[...] -> [n]`, e.g. `einx.argmax("a [b c] -> a [2]", x)`; for a single axis `"a [b] -> a [1]"` may be shortened to `"a [b] -> a"`. `sort`/`argsort` operate on exactly one bracketed axis.
11. **Axis length 1 is squeezable.** Any vectorized axis of length 1 may be dropped, including named ones: `einx.id("a 1 c -> a c", x)` and `einx.id("a b c -> a c", x)` both work when `b == 1`; an axis of another length raises.
12. **No `|` for `->`**, no list/tuple tensor arguments (use `np.asarray`), and no `cse=` argument.

## Axis sizes, compositions, ellipses

Use keyword constraints whenever einx cannot infer an axis length, when decomposing a composition, when a tensor factory is involved, or when a test should assert a length.

```python
y = einx.id("a -> a b", x, b=42)                # create/broadcast a new axis
z = einx.id("a (b c) -> a b c", y, b=6)         # unflatten 42 as (6, 7); c is solved for
einx.id("a b -> b a", x, a=10, b=21)            # raises: conflicting constraints
```

Advanced constructs:

- `(a b)` is a **flattened axis** (row-major); use it to flatten/unflatten. Decomposing requires a constraint for all but one sub-axis.
- `(a + b)` is a **concatenated axis** and is currently only an `einx.id` construct, since it changes the number of tensors: `einx.id("a c, b c -> (a + b) c", x, y)` concatenates and `w1, w2 = einx.id("(a + b) c -> a c, b c", z, a=3)` splits. `(1 + 1)` therefore means stacking: `einx.id("a b, a b -> a b (1 + 1)", x, y)`.
- `...` repeats the *preceding sub-expression* zero or more times, inferred from shapes; it may appear in brackets and compositions (`"b [s]... c"`, `"(s [ds])... c"`). A named ellipsis must repeat equally often everywhere. Anonymous `...` is one fresh axis name shared by all its occurrences: `einx.add("..., ... -> ...", x, y)`.
- Constraints for ellipsis axes accept an int (all repetitions) or a tuple (per repetition): `einx.id("a -> a b...", x, b=(5, 6))`.
- Numerical axes such as `3` create a fresh constrained axis per occurrence. Repeating `3` does not tie one axis: `einx.id("a b 3 -> b a 3", x)` drops the input `3` and raises. Use a named axis with an explicit constraint when identity across positions matters.
- `,` and `->` may be nested and are hoisted to the top level: `einx.{...}("a [b -> c]", x)` means `einx.{...}("a [b] -> a [c]", x)`, and `einx.{...}("b p [i,->]", x, y)` means `einx.{...}("b p [i], b p -> b p", x, y)`.
- Tensor factories are callables that receive a resolved `shape` tuple: `einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, w, c_out=64)` with `w = lambda shape: init(shape)`. They constrain nothing, so pass the remaining sizes explicitly.

## Common patterns

```python
# Channel affine/broadcast
x = einx.add("b h w c, c -> b h w c", x, bias)

# Matrix multiply / dense layer
x = einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, weight)
x = einx.add("... c_out, c_out -> ... c_out", x, bias)

# Global spatial mean, any number of spatial dimensions
x = einx.mean("b [...] c -> b c", x)

# Mean pooling over each spatial axis with kernel size k (sizes must divide evenly)
x = einx.mean("b (s [ds])... c", x, ds=k)
x = einx.mean("b (h [dh]) (w [dw]) c -> b h w c", x, dh=k, dw=k)

# Space-to-depth and its inverse (swap the expressions)
y = einx.id("b (s ds)... c -> b s... (ds... c)", x, ds=k)
z = einx.id("b s... (ds... c) -> b (s ds)... c", y, ds=k)

# Repetition and broadcasting to new axes
y = einx.id("a b -> a b c", x, c=3)
y = einx.id("c -> 3 c 5", x)

# Stack / concatenate / append along a composed axis
z = einx.id("a b, a b -> a b (1 + 1)", x, y)
z = einx.id("b c1 h w, c2 -> b (c1 + c2) h w", img, vec)
z = einx.id("b c, -> b (c + 1)", x, 42)

# Split / meshgrid / diagonal
x1, x2, x3 = einx.id("a (b1 + b2 + b3) -> a b1, a b2, a b3", x, b1=4, b2=5)
xn, yn = einx.id("a, b -> a b, a b", x, y)
y = einx.id("a b b -> a b", x)

# Gather colors/values from an image-like tensor at p coordinates
values = einx.get_at("b [h w] c, b p [2] -> b p c", image, coords)
colors = einx.get_at("b [h w] c, p [2] -> b p c", images, coords)  # coords shared across batch
colors = einx.get_at("b [...] c, b p [i] -> b p c", tensor, coords)  # any number of spatial axes

# Embedding lookup
emb = einx.get_at("[v] c, b t -> b t c", table, token_ids)

# Scatter
updated = einx.set_at("b [h w] c, b p [2], b p c -> b [h w] c", image, coords, values)
accum = einx.add_at("b [h w] c, b p [2], b p c -> b [h w] c", image, coords, values)

# Multi-head attention
scores = einx.dot("b q (h [c]), b k (h [c]) -> b q k h", q, k, h=num_heads)
scores = einx.softmax("b q [k] h", scores)
out = einx.dot("b q [k] h, b [k] (h c) -> b q (h c)", scores, v, h=num_heads)
```

For grouped linear layers, normalization-family ops (LayerNorm/BatchNorm/InstanceNorm/GroupNorm), MLP-Mixer spatial dot products, dropout, and adapted elementary attention, see `references/einx-cookbook.md`.

## Translation heuristics

- `reshape`, `transpose`/`permute`, `squeeze`, `unsqueeze`, `expand_dims`, `broadcast_to`, `stack`, `concatenate`, `split`, `meshgrid`, `diagonal` and `zeros`/`ones`/`full` of a known shape become `einx.id`. Concatenation/stacking/splitting use `+` compositions; new axes use numeric axes or `1`.
- `einsum`, `matmul`, `dot`, `inner`, `tensordot` and `outer` become `einx.dot` (or `einx.multiply` when the einsum expression is actually elementwise). Bracket exactly the contracted axes.
- `sum`, `mean`, `max`, `var`, `count_nonzero`, and other reductions become the matching reduction op; bracket exactly the reduced axes.
- `torch.gather`, `take`, `take_along_dim`, `index_select`, `tf.gather`, `tf.gather_nd`, advanced integer indexing and embedding lookup become `einx.get_at`; the vectorization is chosen by where the brackets go.
- `scatter`, indexed assignment and additive scatter become `set_at`, `add_at`, or `subtract_at`.
- Stacked `vmap` code becomes one einx expression; use `adapt_with_vmap` only when the elementary op is genuinely custom.
- einops: `rearrange`/`repeat` → `einx.id` (repetition is an output axis with a size constraint), `reduce(..., reduction=...)` → the matching reduction op, `pack`/`unpack` → `+` compositions.

`references/einx-cookbook.md` carries the full numpy/pytorch/tensorflow/einsum/einops/vmap/named-tensor mapping tables.

Keep shape names domain-specific when helpful: `batch`, `token`, `head`, `channel`, `height`, `width` are easier to audit than arbitrary one-letter names in large code.

## Backends and performance

- Let `backend=None` infer the backend from the tensor types. The default per framework is a mix of specialized backends (`numpylike` for most operations, `einsum` for `dot`).
- Backend names: `"{framework}"`, `"{framework}.numpylike"`, `"{framework}.einsum"`, `"{framework}.vmap"`. Only JAX, PyTorch and MLX have a `.vmap` backend; TensorFlow, Tinygrad, NumPy and Array API do not. Prefer the default unless there is a concrete reason (matching house style, avoiding a framework primitive, inspecting generated code).
- `*.einsum` backends implement only `id`, `sum`, `multiply` and `dot`, and no indexing — anything else raises `OperationNotSupportedError`. `.vmap` backends do not support the update ops, and `torch.vmap` does not support `get_at`.
- NumPy tensors may be mixed with exactly one other framework's tensors (that framework's default backend is selected). Two non-NumPy frameworks in one call raise `BackendResolutionError`.
- Array API frameworks (e.g. Dask) use `backend="arrayapi"` and require the separate `array-api-compat` package; there is no `arrayapi.vmap` and no update-op support.
- Use `graph=True` to inspect the generated backend calls when debugging, benchmarking, reviewing in-place update behaviour, or diagnosing backend-specific behaviour. Compiled operations are cached per signature, so the defaults are cheap.
- `with einx.backend.get("jax.vmap"): ...` sets a scoped default backend for a block.

## Custom operations (adapters)

Prefer built-ins. To use a custom elementary operation, wrap it with the adapter matching the framework and the function's vectorization interface:

```python
# Arbitrary Python function, adapted via vmap: only JAX, PyTorch, MLX
# requires torch (or jax / mlx)
my_op = einx.torch.adapt_with_vmap(my_fn)          # my_fn receives only non-vectorized dims
y = my_op("a [b c], d [c] -> a d [b]", x, w)
```

```python
# NumPy-like signature op(tensor, axis: tuple[int]) -> tensor (axes removed); all frameworks
my_reduce = einx.numpy.adapt_numpylike_reduce(my_reduce_fn)
y = my_reduce("b [h w] c -> b c", x)

# NumPy-like signature op(*tensors) -> tensor; inputs are broadcastable and equal-rank
my_elementwise = einx.numpy.adapt_numpylike_elementwise(my_elementwise_fn)
y = my_elementwise("b c, c -> b c", x, scale)
```

- `adapt_with_vmap(op, signature=None)` exists only in `einx.jax`, `einx.torch` and `einx.mlx`; the wrapped function sees only the bracketed sub-tensors and may return several tensors. `signature=` (e.g. `"... -> ..."`) helps for functions whose signature is not expressible in the default way.
- `adapt_numpylike_reduce` and `adapt_numpylike_elementwise` exist in all seven namespaces (`numpy`, `jax`, `torch`, `tensorflow`, `mlx`, `tinygrad`, `arrayapi`) and receive every dimension plus the vectorization interface (`axis` for reductions).
- Decorator form works too: `@einx.jax.adapt_with_vmap` above the function definition.
- Framework builtins without an einx entry point can be adapted directly, e.g. `einsolve = einx.jax.adapt_with_vmap(jnp.linalg.solve)`.

## Shape checking and expression solvers

`einx.matches`, `einx.solve_shapes` and `einx.solve_axes` solve an expression against shapes without computing anything: they select no backend, read only `.shape`, and accept `None` for unknown tensors.

```python
x = np.random.rand(3, 4)

assert einx.matches("a b", x)                            # cheap shape assertion
einx.solve_shapes("a b, c b a", x, None, c=3)            # ((3, 4), (3, 4, 3)): infer the unknown tensor
einx.solve_axes("a..., c a...", x, None, c=3)            # {'a': array([3, 4]), 'c': 3}
einx.solve_shapes("a b, b c", None, None, a=3, b=4, c=5) # ((3, 4), (4, 5)): no tensors needed
```

- Pass **input** expressions only — a `->` raises `SyntaxError`.
- Keyword constraints apply as in operations (integral values only); conflicts raise `AxisSizeError`.
- `matches` turns *every* failure into `False`, malformed syntax and a stray `backend=` included; call `solve_shapes`/`solve_axes` when you need the real error.
- Numeric and `1` axes are fine for `matches`/`solve_shapes`, but `solve_axes` cannot report them (it needs axis names) and raises `ValueError`; name the axis if you need its length.

The cookbook documents the remaining edge cases (ellipsis axes, compositions, and the `einx.solve`/`einx.check` aliases).

## Migration from einx < 0.4

| Pre-0.4 | 0.4.x |
| --- | --- |
| `einx.rearrange(...)` | `einx.id(...)` (still functional but deprecated) |
| `einx.arange("a b [2]", a=5, b=10)` | `einx.id("a, b -> a b (1 + 1)", np.arange(5), np.arange(10))` |
| `einx.check("a b", x)` | `einx.id("a b", x)` or `einx.matches("a b", x)` |
| `einx.sum("a [b]", x, keepdims=True)` | `einx.sum("a ([b])", x)` |
| `einx.vmap("...", x, op=fn)` | `einx.{framework}.adapt_with_vmap(fn)`, or a built-in op |
| `einx.reduce("...", x, op=fn)` | `einx.{framework}.adapt_numpylike_reduce(fn)` |
| `einx.elementwise("...", x, op=fn)` | `einx.{framework}.adapt_numpylike_elementwise(fn)` |
| `einx.dot("b [c_in] -> b [c_out]", x, w)` | `einx.dot("b [c_in], [c_in] c_out -> b c_out", x, w)` |
| `einx.add("b [c]", x, bias)` | `einx.add("b c, c", x, bias)` |
| `einx.id("a, b -> (b + a)", x, y)` | argument order is no longer fixed up: `einx.id("b, a -> (b + a)", y, x)` |
| `einx.nn.*`, `einx.experimental.shard` | removed; implement the layer directly |
| `cse=`, `|` as `->`, list/tuple tensors | removed |

`einx.{vmap,reduce,elementwise,vmap_with_axis,arange}` now raise a `RemovedOperationError` (an internal class, not exported through `einx.errors`) whose message names the replacement.

## Debugging checklist

When an expression fails or a generated replacement is suspect:

1. Print or assert all input shapes first (`einx.matches` is the cheapest check).
2. Check that each input expression's axis count matches its tensor rank after resolving ellipses and compositions.
3. Check that repeated axis names across tensors imply equal sizes or intentional broadcasting, and that repeated names *within* one tensor are intentional diagonal extraction.
4. Add explicit output expressions and keyword axis constraints.
5. Replace numerical axes with named axes if the same length must refer to the same logical axis.
6. For reductions, verify that only intended axes are bracketed; for keep-dims, use `([b])`.
7. For dot, verify that contracted axes appear bracketed in exactly two inputs and that vectorized axes appear in the output.
8. For `get_at`/`set_at`, ensure the coordinate length equals the number of bracketed value axes.
9. For update ops, remember that duplicate-index order and in-place behaviour are backend-dependent; inspect with `graph=True`.
10. For backend errors, first check the backend name is registered (missing framework installs raise a "backend not found" `ValueError`), then whether the operation is supported by that backend (`OperationNotSupportedError`), then remove the override and retry with the default backend.
11. Catch and report `einx.errors.{SyntaxError,RankError,AxisSizeError,SemanticError,OperationNotSupportedError,ImportBackendError,BackendResolutionError,CallOperationError}` rather than bare `Exception` when handling failures. Error messages reproduce the expression with a caret and list the argument shapes.

## Validation pattern for code changes

For nontrivial rewrites, include a small numerical equivalence test against the original framework operation:

```python
import einx
import numpy as np

x = np.random.default_rng(0).normal(size=(2, 3, 4))
assert einx.matches("b t c", x)

actual = einx.mean("b [t] c -> b c", x)
expected = x.mean(axis=1)
np.testing.assert_allclose(actual, expected)
```

Assert numerical results, not `graph=True` text: the generated code (and vmap nesting in particular) is an implementation detail that varies between backends and versions.

Open `references/einx-cookbook.md` for extended examples, translation tables and error triage, and `references/einx-0.4-api.md` for the complete operation/backend/adapter reference.
