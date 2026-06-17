---
name: einx
description: Use when writing, refactoring, debugging, or reviewing Python tensor code that uses einx notation across NumPy, PyTorch, JAX, TensorFlow, MLX, Tinygrad, or Array API. Helps translate reshape/einsum/einops/vmap/indexing/reduction code into einx expressions and fix shape, bracket, backend, and axis-constraint errors.
---

# einx

Use this skill when the task involves authoring, translating, optimizing, or debugging tensor code with `einx`.

## Core model

Treat every einx call as:

```python
out = einx.OP("input_exprs -> output_exprs", *tensors, backend=None, **axis_sizes)
```

The expression is both a shape contract and a vectorization spec.

- Axes inside `[...]` belong to the elementary operation.
- Axes outside brackets are vectorized, like loop indices.
- Reusing an axis name ties its size across tensors and output positions.
- Use explicit output expressions while developing; rely on implicit outputs only for simple, unambiguous cases.
- Prefer `einx.id` for shape-only transforms. Do not introduce older `einx.rearrange` style in new code unless maintaining legacy code.

Think of an expression as a concise loop nest. For example:

```python
z = einx.dot("a [b], [b] c -> a c", x, y)
```

means: for every `(a, c)`, apply a dot product over the bracketed `b` vectors.

## Operation selection

Choose the elementary operation first, then write the vectorization expression.

| Goal | Use | Typical pattern |
| --- | --- | --- |
| Permute, reshape, squeeze, expand, broadcast, flatten, unflatten, stack, split, concatenate, meshgrid, diagonal extraction | `einx.id` | `"b h w c -> b (h w) c"` |
| Elementwise arithmetic, comparison, logic, `where`, min/max, logaddexp | `einx.add`, `einx.multiply`, `einx.where`, etc. | `"b c, c -> b c"` |
| Reduce axes | `einx.sum`, `mean`, `var`, `std`, `prod`, `any`, `all`, `max`, `min`, `logsumexp`, `count_nonzero` | `"b [h w] c -> b c"` |
| Dot-like contraction | `einx.dot` | `"... [c_in], [c_in] c_out -> ... c_out"` |
| Axis-local shape-preserving ops | `einx.flip`, `roll`, `sort`, `softmax`, `log_softmax` | `"b q [k] h"` |
| Gather/take/index lookup | `einx.get_at` | `"b [h w] c, b p [2] -> b p c"` |
| Scatter/update | `einx.set_at`, `add_at`, `subtract_at` | `"b [h w] c, b p [2], b p c -> b [h w] c"` |
| Arg coordinate ops | `einx.argmax`, `argmin`, `argsort` | `"a [b c] -> a [2]"`, `"a [b] -> a [b]"` |
| Custom elementary operation | backend adapter | `einx.torch.adapt_with_vmap(op)` or `einx.numpy.adapt_numpylike_reduce(op)` |

## Expression rules to preserve

1. **Brackets are semantic, not decorative.** They identify the sub-tensor consumed by the elementary operation. Wrong bracket placement changes the operation or raises a semantic error.
2. **Scalar elementwise ops normally have no brackets.** Example: `einx.multiply("b h w c, c -> b h w c", x, scale)`.
3. **Reductions bracket reduced axes.** `einx.mean("b [h w] c", x)` implicitly returns `b c`; `einx.mean("b [h w] c -> b c", x)` is the explicit form.
4. **Dot contracts same-named bracketed axes.** No-bracket shorthand such as `"a b, b c -> a c"` may be valid, but explicit brackets are clearer in reviews.
5. **Indexing uses coordinate vectors.** `get_at` has elementary shape `[...] , [n] -> []`; for 1-D lookup, scalar indices are accepted.
6. **Argmax/argmin return coordinates.** Bracketed input axes become an output coordinate vector, e.g. `"a [b c] -> a [2]"`.
7. **Argsort is single-axis and shape-preserving on the sorted axis.** Use a single bracketed axis: `einx.argsort("a [b] -> a [b]", x)`.

## Axis sizes, compositions, ellipses

Use keyword constraints whenever einx cannot infer an axis length or when a test should assert a length.

```python
y = einx.id("a -> a b", x, b=42)       # create/broadcast new axis
z = einx.id("a (b c) -> a b c", y, c=4) # unflatten with a constraint
```

Advanced constructs:

- `(a b)` flattens/unflattens axes in row-major order.
- `(a + b)` concatenates axes and is currently an `einx.id` construct.
- `...` repeats a subexpression zero or more times, inferred from shapes.
- Named ellipses such as `s...` tie repeated axis groups across expressions.
- Numerical axes such as `3` create fresh constrained axes each time. Repeating `3` does not tie the same axis; use a named axis with an explicit constraint such as `c=3` when identity across positions matters.
- Tensor factories are callables that receive a resolved `shape` tuple; pass explicit constraints when the factory alone cannot constrain sizes.

## Common patterns

```python
# Channel affine/broadcast
x = einx.add("b h w c, c -> b h w c", x, bias)

# Matrix multiply / dense layer
x = einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, weight)

# Global spatial average, any number of spatial dimensions
x = einx.mean("b [...] c -> b c", x)

# Mean pooling over each spatial axis with kernel size k
x = einx.mean("b (s [ds])... c -> b s... c", x, ds=k)

# Space-to-depth-like reshape
x = einx.id("b (s ds)... c -> b s... (ds... c)", x, ds=k)

# Gather colors/values from image-like tensor at p coordinates
values = einx.get_at("b [h w] c, b p [2] -> b p c", image, coords)

# Embedding lookup
emb = einx.get_at("[v] c, b t -> b t c", table, token_ids)

# Multi-head attention skeleton
scores = einx.dot("b q (h [c]), b k (h [c]) -> b q k h", q, k, h=num_heads)
scores = einx.softmax("b q [k] h", scores)
out = einx.dot("b q [k] h, b [k] (h c) -> b q (h c)", scores, v, h=num_heads)
```

## Translation heuristics

When replacing framework-specific tensor code:

- `reshape`, `transpose`/`permute`, `squeeze`, `unsqueeze`, `expand_dims`, `broadcast_to`, `stack`, `concatenate`, `split`, `meshgrid`, and diagonal-style shape transforms usually become `einx.id`.
- `einsum`, `matmul`, `dot`, `inner`, and `tensordot` usually become `einx.dot`; mark contracted axes with brackets.
- `sum`, `mean`, `max`, `var`, and other reductions become reduction ops; bracket exactly the reduced axes.
- `torch.gather`, `index_select`, `take`, `tf.gather`, advanced integer indexing, and embedding lookup usually become `einx.get_at`.
- `scatter`, indexed assignment, and additive scatter usually become `set_at`, `add_at`, or `subtract_at`.
- Stacked `vmap` code usually becomes one einx expression; use `adapt_with_vmap` only when the elementary op is genuinely custom.

Keep shape names domain-specific when helpful: `batch`, `token`, `head`, `channel`, `height`, `width` are easier to audit than arbitrary one-letter names in large code.

## Backends and performance

- Let `backend=None` infer the backend from tensors by default.
- Avoid mixing non-NumPy framework tensors in a single einx call. NumPy tensors may be mixed with another framework tensor; the non-NumPy framework backend is selected.
- Use backend strings such as `"torch.vmap"`, `"jax.einsum"`, or `"numpy.numpylike"` only when there is a concrete reason.
- If an operation is not supported by a chosen specialized backend, remove the backend override or choose a backend family that supports the elementary op.
- Use `graph=True` to inspect generated backend calls when debugging, benchmarking, reviewing in-place update behavior, or diagnosing backend-specific behavior.

## Custom operations

Prefer built-ins. When adapting custom ops:

```python
# PyTorch/JAX/MLX-style custom elementary op via vmap-capable backend
my_einx_op = einx.torch.adapt_with_vmap(my_op)
y = my_einx_op("a [b c], d [c] -> a d [b]", x, w)

# NumPy-like reduction op: op(tensor, axis=...)
my_reduce = einx.numpy.adapt_numpylike_reduce(my_reduce_fn)
y = my_reduce("b [h w] c -> b c", x)

# NumPy-like elementwise op: op(*broadcastable_tensors)
my_elementwise = einx.numpy.adapt_numpylike_elementwise(my_elementwise_fn)
y = my_elementwise("b c, c -> b c", x, scale)
```

For `adapt_with_vmap`, write the Python function for the bracketed elementary tensors only. The adapter handles the vectorized axes outside brackets.

## Debugging checklist

When an expression fails or a generated replacement is suspect:

1. Print or assert all input shapes first.
2. Check that the number of axes in each input expression matches each tensor rank after resolving ellipses and compositions.
3. Check that repeated axis names imply equal sizes or intentional broadcasting.
4. Add explicit output expressions and keyword axis constraints.
5. Replace numerical axes with named axes if the same length must refer to the same logical axis.
6. For reductions, verify that only intended axes are bracketed.
7. For dot, verify that contracted axes appear in exactly the required bracketed inputs and that preserved axes appear in the output.
8. For `get_at`/`set_at`, ensure the coordinate vector length equals the number of bracketed value axes.
9. For `set_at`/`add_at`/`subtract_at`, remember that duplicate-index update order and in-place behavior may be backend-dependent; inspect with `graph=True`.
10. For backend errors, remove specialized backend overrides before changing the expression.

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

Open `references/einx-cookbook.md` for additional examples, source URLs, and operation notes.
