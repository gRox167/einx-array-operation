# einx cookbook reference

Extended examples, operation semantics and translation tables for the `einx` skill. Written against **einx 0.4.3** (docs: https://einx.readthedocs.io/en/latest/). `SKILL.md` stays the primary behavioural instruction; this file is for detail and edge cases. For the API/backend/adapter reference see `einx-0.4-api.md`.

## Mental model

An einx operation has the form

```python
outputs = einx.operation("input expressions -> output expressions", *inputs, **axis_constraints)
```

Read it in three passes:

1. Full signature: which tensors go in, which come out, with what axes.
2. Elementary signature: the bracketed sub-expressions. These are the shapes the elementary operation sees.
3. Vectorization: every unbracketed axis is a loop index used to slice the elementary sub-tensors.

```python
# Sum over c, vectorized over a and b
einx.sum("a b [c] -> a b", x)

# Matrix multiply, vectorized over a and c
einx.dot("a [b], [b] c -> a c", x, y)

# Elementwise add, NumPy-style broadcasting by named axes
einx.add("a b, b -> a b", x, y)

# Gather: elementary signature [h w], [2] -> []
einx.get_at("b [h w] c, b p [2] -> b p c", x, y)
```

Equivalent loop notation for the last example:

```python
for b in range(...):
    for p in range(...):
        for c in range(...):
            z[b, p, c] = get_at(x[b, :, :, c], y[b, p, :])
```

The order of vectorized axes in the output is a permutation; the order of bracketed axes is only the elementary signature.

## Operation catalog

### Identity map: `einx.id`

Elementary signature `[] -> []`: it returns the input (or the ordered tuple of inputs) unchanged. Use it for every shape-only transform.

```python
einx.id("a b c -> c a b", x)                  # transpose/permute
einx.id("a b c -> a (b c)", x)                # flatten
einx.id("a (b c) -> a b c", x, b=4)           # unflatten (constraint required)
einx.id("a b -> a b 1", x)                    # add unit axis
einx.id("a 1 c -> a c", x)                    # squeeze a unit axis
einx.id("a b c -> a c", x)                    # squeeze when b == 1
einx.id("a -> a b", x, b=10)                  # broadcast new axis
einx.id("c -> 3 c 5", x)                      # broadcast to numeric axes
xn, yn = einx.id("a, b -> a b, a b", x, y)    # meshgrid-like
z = einx.id("a b1, a b2 -> a (b1 + b2)", x, y)   # concatenate along a named axis
w1, w2 = einx.id("a (b1 + b2) -> a b1, a b2", z, b1=3)   # split a concatenated axis
einx.id("a b b -> a b", x)                    # diagonal extraction
einx.id("-> a...", 0.0, a=(3, 4, 5))          # zeros of a known shape
```

Concatenated axes with `+` are an `id` feature because they change the number of tensors. Avoid `+` compositions in other operations.

### Scalar (elementwise) operations

Built-ins: `add`, `subtract`, `multiply`, `true_divide`, `floor_divide`, `divide`, `logical_and`, `logical_or`, `where`, `less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `maximum`, `minimum`, `logaddexp`.

```python
einx.multiply("b h w c, c -> b h w c", x, gamma)
einx.where("b t, b t c, b t c -> b t c", mask, x, y)
einx.maximum("i, j -> i j", x, y)          # outer maximum
einx.add("a b, -> a b", x, scalar)         # 0-dimensional second argument
```

The implicit output is valid only when a unique input expression contains all the axis names of the other inputs:

```python
einx.add("a b c, b c", x, y)   # -> a b c
einx.add("a b, a", x, y)       # -> a b
einx.add("a, b", x, y)         # raises: cannot determine output expression
einx.add("a b, b a", x, y)     # raises: ambiguous output expression
einx.where("a b, a, b", cond, x, y)   # -> a b (three-argument form)
```

`where` is the only scalar op whose tensors are named rather than variadic: `einx.where(description, mask, x, y, *, backend=None, **parameters)`.

### Reductions

Built-ins: `sum`, `mean`, `var`, `std`, `prod`, `count_nonzero`, `any`, `all`, `max`, `min`, `logsumexp`. Elementary signature `[...] -> []`.

```python
einx.mean("b [h w] c", x)                 # implicit output -> b c
einx.mean("b [h w] c -> b c", x)          # explicit output
einx.sum("a b -> a", x)                   # no brackets: implicit brackets on dropped axes
einx.sum("[a] b [c] -> b", x)             # brackets may be non-adjacent
einx.var("[...] c", x)                    # all axes except channel
einx.logsumexp("b q [k] h -> b q h", x)
einx.count_nonzero("b [t] c -> b c", x)
```

Keeping reduced axes: `keepdims` is deprecated (it still works but emits `DeprecationWarning`). Use a flattened bracket axis instead:

```python
einx.sum("a ([b])", x)          # 0.4 replacement for einx.sum("a [b]", x, keepdims=True)
einx.sum("a (b [c]) -> a b", x, c=4)   # sum groups of 4, keep the group axis
```

### Dot product: `einx.dot`

Elementary signature `[a], [a] -> []`, optionally applied sequentially over several contraction axes or tensors **in an unspecified order**. Covers matrix multiply, vector dot, inner, tensordot-like contractions, grouped linear layers and attention contractions.

```python
einx.dot("a [b], [b] c -> a c", x, y)
einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, w)
einx.dot("b q [k] h, b [k] h c -> b q h c", attn, v)
einx.dot("b [x], b [x] -> b", x, y)                       # batched elementwise dot
einx.dot("a b, b c -> a c", x, y)                         # implicit brackets, same result
```

Only dot-product signatures are supported in 0.4; arbitrary einsum-style signatures are not. When the contraction order matters numerically, split the operation into several `einx.dot` calls.

### Shape-preserving axis-local ops

```python
einx.flip("b [t] c", x)
einx.roll("b [t] c", x, shift=1)          # shift is required and keyword-only
einx.sort("b [t] c", x)                   # ascending along the single bracketed axis
einx.argsort("a [b] -> a [b]", x)         # indices, same shape as the sorted axis
einx.softmax("b q [k] h", logits)
einx.log_softmax("b q [k] h", logits)
einx.softmax("a [b c] -> a [b c]", x)     # valid; reordering non-vectorized axes is not
```

### Indexing and updates

`get_at` elementary signature: `[...], [n] -> []`.

```python
# 2-D image coordinates
pixels = einx.get_at("b [h w] c, b p [2] -> b p c", image, coords)

# 1-D embedding lookup; scalar indices accepted for one bracketed value axis
emb = einx.get_at("[v] c, b t -> b t c", table, ids)

# Multiple coordinate tensors are concatenated first
values = einx.get_at("[a b c d], p, p [2], p [1] -> p", volume, i0, i1, i2)

# Arbitrary number of spatial axes
colors = einx.get_at("b [...] c, b p [i] -> b p c", tensor, coords)
```

`set_at`, `add_at` and `subtract_at` have elementary signature `[...], [n], [] -> [...]`; the update tensor is always last, and the implicit output is the value tensor's input expression.

```python
updated = einx.set_at("b [h w] c, b p [2], b p c -> b [h w] c", image, coords, values)
accum = einx.add_at("b [h w] c, b p [2], b p c", image, coords, values)   # implicit output
removed = einx.subtract_at("b [h w] c, b p [2], b p c", image, coords, values)
```

Duplicate-coordinate order and in-place mutation are backend-dependent: NumPy/Torch backends compile to in-place scatters (`np.put`, `np.add.at`, `torch.index_put_`) and return the same tensor object, TensorFlow uses functional scatter, and Array API has no update ops at all. Inspect with `graph=True` when those semantics matter.

### Arg operations

```python
idx2 = einx.argmax("a [b c] -> a [2]", x)
idx2 = einx.argmax("a [b c]", x)          # implicit output -> a [2]
idx1 = einx.argmax("a [b] -> a", x)       # 1-D shorthand, equivalent to "a [b] -> a [1]"
order = einx.argsort("a [b] -> a [b]", x)
```

`argmax`/`argmin` return coordinate vectors for the bracketed axes; `sort`/`argsort` operate on exactly one bracketed axis and return the same axis shape.

## Implicit outputs at a glance

| Operation family | Implicit output |
| --- | --- |
| Shape-preserving single-input ops (`softmax`, `log_softmax`, `flip`, `sort`, `argsort`, `roll`) | same as the input expression |
| Reductions | input expression with all brackets removed |
| Arg ops (`argmax`, `argmin`) | one bracketed expression replaced by `[n]` |
| Elementwise ops | the unique input expression containing all other inputs' axis names |
| `set_at`/`add_at`/`subtract_at` | the value tensor's input expression |

Implicit outputs are *not* available when the choice is ambiguous or non-covering (`einx.add("a, b", x, y)`, `einx.add("a b, b a", x, y)`), when an identity map adds or removes axes without a constraint (`einx.id("a -> a b", x)`), or when the bracket count does not match the elementary signature. Prefer explicit outputs in library code.

## Advanced shape constructs

### Axis constraints

Use axis constraints for newly created dimensions, ambiguous decompositions, or sanity checks.

```python
einx.id("a -> a b", x, b=42)
einx.id("a (b c) -> a b c", x, c=4)
einx.id("a b -> b a", x, a=10, b=20)      # allowed, just checked
einx.id("a b -> b a", x, a=10, b=21)      # raises: conflicting constraints
```

### Numerical axes

Numerical axes are fresh every occurrence:

```python
einx.id("a b -> a b 3", x)        # same as ... -> a b c with c=3
einx.id("a b -> a b 3 3", x)      # two distinct axes of length 3
einx.id("a b 3 -> b a 3", x)      # raises: the input '3' axis is not in the output
```

Do not use repeated numerical axes to mean "the same axis". Use a named axis with an explicit constraint instead.

### Squeezing

```python
x = np.random.randn(10, 1, 20)
einx.id("a 1 c -> a c", x)        # explicit unit axis
einx.id("a b c -> a c", x)        # b resolves to 1
einx.id("a b c -> a b", x, c=1)   # named axis squeezed via constraint
```

### Ellipses

```python
einx.mean("b [...] c -> b c", x)                 # any number of spatial axes
einx.mean("b (s [ds])... c -> b s... c", x, ds=2)
einx.id("b (s ds)... c -> b s... (ds... c)", x, ds=2)
einx.sum("s... [c] -> s...", x)                  # expands to zero or more 's' axes
einx.add("a..., b... -> a... b...", x, y)        # two independent ellipsis groups
einx.add("..., ... -> ...", x, y)                # anonymous ellipsis, one shared fresh name
einx.id("a -> a b...", x, b=(5, 6))              # per-repetition constraints
```

Use named ellipses when repeated dimensions must correspond across input and output. A named ellipsis must repeat the same number of times everywhere.

### Nested `,` and `->`

```python
einx.{...}("a [b -> c]", x)      # expands to "a [b] -> a [c]"
einx.{...}("b p [i,->]", x, y)   # expands to "b p [i], b p -> b p"
```

### Tensor factories

A tensor factory is a callable that takes a resolved `shape` tuple and returns a tensor. It is useful for initialization, random masks and deferred parameter creation.

```python
def ones(shape):
    return np.ones(shape)

y = einx.multiply("b t c, b t c -> b t c", x, ones)
```

Factories do not by themselves provide axis-size constraints. Pass explicit constraints for every axis they should expose:

```python
weight = lambda shape: np.random.normal(size=shape)
x = einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, weight, c_out=64)
```

## Expression solvers

Three functions evaluate an expression *without computing anything*: they only solve shapes and axis lengths. They take no `backend` argument, inspect tensors only through `.shape` (so any object with a shape works), and accept `None` in place of an unknown tensor — which makes them safe in validation code, configs and tests.

| Call | Returns | Use it for |
| --- | --- | --- |
| `einx.matches(description, *tensors, **parameters)` | `bool` | cheap shape assertions |
| `einx.solve_shapes(description, *tensors, **parameters)` | tuple of shapes, one per input | deriving or planning shapes |
| `einx.solve_axes(description, *tensors, **parameters)` | `{axis_name: length}` | inspecting the length of every axis |

`description` is a comma-separated list of **input** expressions — it must not contain `->` (that raises `SyntaxError`). Keyword constraints work exactly as in operations.

```python
import numpy as np
import einx

x = np.random.rand(3, 4)

einx.matches("a b", x)                              # True
einx.matches("a b c", x)                            # False (wrong rank)
einx.solve_shapes("a b, c b a", x, None, c=3)       # ((3, 4), (3, 4, 3)): infer the unknown tensor
einx.solve_axes("a b, c b a", x, None, c=3)         # {'a': 3, 'b': 4, 'c': 3}
einx.solve_axes("a..., c a...", x, None, c=3)       # {'a': array([3, 4]), 'c': 3}
einx.solve_shapes("a b, b c", None, None, a=3, b=4, c=5)   # ((3, 4), (4, 5)): no tensors needed
```

Rules and gotchas (verified on 0.4.3):

- `None` may be passed for any or all tensors, so solvers double as a shape calculator before tensors exist, e.g. to size a factory or an output buffer.
- Constraints are checked, not merely accepted: `einx.matches("a b", x, a=3)` is `True`, `a=4` is `False`, and `einx.solve_shapes` raises `AxisSizeError` on a conflict. Constraints must be integral — a float such as `a=3.0` (or `np.float64(3)`) does not match an axis of length `3`.
- Brackets are allowed but ignored when solving: `einx.solve_axes("a [b] c", np.zeros((3, 4, 5)))` → `{'a': 3, 'b': 4, 'c': 5}`.
- Axis compositions are solved as well, which makes the solvers usable to plan an unflatten: `einx.solve_axes("a (b c)", np.zeros((3, 8)), b=2)` → `{'a': 3, 'b': 2, 'c': 4}`.
- Ellipsis axes are returned as arrays with one entry per repetition and accept tuple constraints: `einx.solve_axes("a b...", np.zeros((2, 3, 4)), b=(3, 4))` → `{'a': 2, 'b': array([3, 4], dtype=int32)}`.
- **`einx.matches` returns `False` for every failure**, including malformed expressions (`"a (b"`), rank mismatches, and a stray `backend="numpy"` keyword, which it reads as an axis constraint named `backend`. Use `solve_shapes`/`solve_axes` when you need the real error (`backend=` there raises `ValueError: Values passed for axis names as constraints must have an integral type`).
- Numeric and `1` axes work with `matches`/`solve_shapes` (`einx.matches("a b 3", np.zeros((3, 4, 3)))` is `True`; a length mismatch gives `False` / `AxisSizeError`), but **`solve_axes` cannot report them**: its result is keyed by axis name, so any unnamed axis makes it raise `ValueError: Maximum allowed dimension exceeded`, even with all other constraints supplied. Name the axis if you need its length.
- Lists and tuples are not tensors here either (`einx.matches("a b", [[1, 2], [3, 4]])` is `False`); use `np.asarray` or anything exposing `.shape`.
- `einx.solve` is an undocumented alias of `einx.solve_axes`; `einx.check` is deprecated (emits `DeprecationWarning`) — use `einx.id` or `einx.matches`.

## Pattern library

### Neural networks

```python
# Fully-connected layer
x = einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, weight)
x = einx.add("... c_out, c_out -> ... c_out", x, bias)

# Grouped linear, different weights per group
x = einx.dot("... (h [c_in]), h [c_in] c_out -> ... (h c_out)", x, weight, h=heads)
x = einx.add("... (h c_out), h c_out -> ... (h c_out)", x, bias, h=heads)

# Grouped linear, shared weights
x = einx.dot("... (h [c_in]), [c_in] c_out -> ... (h c_out)", x, weight, h=heads)

# MLP-Mixer style dot along spatial axes (forward and backward)
x = einx.dot("b [s_in...] c, [s_in...] s_out -> b s_out c", x, weight)
x = einx.dot("b [s_out] c, [s_out] s_in... -> b s_in... c", x, weight)

# Multi-head attention
a = einx.dot("b q (h [c_in]), b k (h [c_in]) -> b q k h", q, k, h=8)
a = einx.softmax("b q [k] h", a)
x = einx.dot("b q [k] h, b [k] (h c_out) -> b q (h c_out)", a, v)
```

### Elementary operations + adapters

Write the operation for a single (non-vectorized) element and let `adapt_with_vmap` handle the rest:

```python
# requires jax (or torch / mlx)
def attention(q, k, v):
    a = einx.dot("[c], k [c] -> k", q, k)
    a = einx.softmax("[k]", a)
    return einx.dot("[k], [k] ->", a, v)

einattention = einx.jax.adapt_with_vmap(attention)
x = einattention("b q (h [c_in]), b [k] (h [c_in]), b [k] (h c_out) -> b q (h c_out)", q, k, v, h=heads)
```

Normalization variants differ only in which axes are bracketed (example requires JAX; `adapt_with_vmap` exists only for JAX, PyTorch and MLX):

```python
# requires jax
def normalize(x, epsilon=1e-5):
    mean = jnp.mean(x)
    var = jnp.var(x)
    return (x - mean) / jax.lax.rsqrt(var + epsilon)

einnormalize = einx.jax.adapt_with_vmap(normalize, signature="... -> ...")
x = einnormalize("... [c]", x)                 # LayerNorm
x = einnormalize("[...] c", x)                 # BatchNorm (no running stats)
x = einnormalize("b [s...] c", x)              # InstanceNorm
x = einnormalize("b [s...] (g [c])", x, g=8)   # GroupNorm
```

For frameworks without `vmap`, express normalization with the built-in reduction and elementwise ops instead.

### Dropout via tensor factory

```python
dropout_factor = lambda shape: (np.random.random(shape) < 0.9) / 0.9
x = einx.multiply("..., ...", x, dropout_factor)      # regular dropout
x = einx.multiply("b ... c, b c", x, dropout_factor)  # spatial dropout
x = einx.multiply("b ..., b", x, dropout_factor)      # drop-path / stochastic depth
```

### Pooling and reshape tricks

```python
y = einx.mean("b (s [ds])... c", x, ds=k)                      # mean pooling, k must divide evenly
y = einx.mean("b (h [dh]) (w [dw]) c -> b h w c", x, dh=k, dw=k)
y = einx.id("b (s ds)... c -> b s... (ds... c)", x, ds=k)      # space-to-depth
z = einx.id("b s... (ds... c) -> b (s ds)... c", y, ds=k)      # depth-to-space
```

### Concatenation, stacking, splitting, meshgrid, kron

```python
z = einx.id("a b1, a b2 -> a (b1 + b2)", x, y)       # np.concatenate on an existing axis
z = einx.id("..., ... -> (1 + 1) ...", x, y)         # np.stack on a new axis
x1, x2, x3 = einx.id("a (b1 + b2 + b3) -> a b1, a b2, a b3", x, b1=4, b2=5)   # split
xn, yn = einx.id("a, b -> a b, a b", x, y)           # np.meshgrid(indexing="ij")
xn, yn = einx.id("a, b -> b a, b a", x, y)           # np.meshgrid(indexing="xy")
z = einx.multiply("a..., b... -> (a b)...", x, y)    # np.kron
z = einx.multiply("a c, b c -> (a b) c", x, y)       # scipy.linalg.khatri_rao
img_new = einx.id("b c1 h w, c2 -> b (c1 + c2) h w", img, vec)   # broadcasted concatenation
img_new = einx.id("b h w c1, -> b h w (c1 + 1)", img, 42.0)      # append a constant channel
```

## Translation tables

### NumPy-like → einx (vectorized identity map)

| Framework call | einx |
| --- | --- |
| `np.reshape(x, (3, 20))` | `einx.id("a b c -> a (b c)", x)` |
| `np.reshape(x, (3, 4, 5))` | `einx.id("a (b c) -> a b c", x)` |
| `np.transpose(x, (0, 2, 1))` | `einx.id("a b c -> a c b", x)` |
| `np.squeeze(x, axis=1)` | `einx.id("a 1 c -> a c", x)` |
| `np.expand_dims(x, axis=1)` / `x[:, None, :]` | `einx.id("a c -> a 1 c", x)` |
| `np.broadcast_to(x, (3, 4, 5))` | `einx.id("c -> 3 4 c", x)` |
| `np.concatenate([x, y], axis=-1)` | `einx.id("a b1, a b2 -> a (b1 + b2)", x, y)` |
| `np.stack([x, y], axis=-1)` | `einx.id("a b, a b -> a b (1 + 1)", x, y)` |
| `np.split(x, [4, 9], axis=-1)` | `einx.id("a (b1 + b2 + b3) -> a b1, a b2, a b3", x, b1=4, b2=5)` |
| `torch.split(x, [4, 5, 6], dim=-1)` | same as above (PyTorch lists sizes, NumPy lists positions) |
| `np.meshgrid(x, y, indexing="ij")` | `einx.id("a, b -> a b, a b", x, y)` |
| `np.meshgrid(x, y, indexing="xy")` | `einx.id("a, b -> b a, b a", x, y)` |
| `np.zeros((3, 4, 5))` | `einx.id("-> a...", 0.0, a=(3, 4, 5))` |
| `np.ones((3, 4, 5))` | `einx.id("-> a...", 1.0, a=(3, 4, 5))` |
| `np.full((3, 4, 5), v)` | `einx.id("-> a...", v, a=(3, 4, 5))` |
| `np.diagonal(x, axis1=1, axis2=2)` | `einx.id("a b b -> a b", x)` |

### NumPy-like → einx (contractions and elementwise ops)

| Framework call | einx |
| --- | --- |
| `np.dot(x, y)` (last axis of `x`, 2nd-to-last of `y`) | `einx.dot("x [a], y [a] b -> x y b", x, y)` |
| `np.matmul(x, y)` (batched) | `einx.dot("x a [b], x [b] c -> x a c", x, y)` |
| `np.inner(x, y)` | `einx.dot("a [c], b [c] -> a b", x, y)` |
| `np.tensordot(x, y, axes=(0, 1))` | `einx.dot("[a] b, c [a] -> b c", x, y)` |
| `np.multiply(x, y[:, None])` | `einx.multiply("a b, a -> a b", x, y)` |
| `np.outer(x, y)` | `einx.multiply("a, b -> a b", x, y)` |
| `np.kron(x, y)` | `einx.multiply("a..., b... -> (a b)...", x, y)` |
| `scipy.linalg.khatri_rao(x, y)` | `einx.multiply("a c, b c -> (a b) c", x, y)` |
| `torch.take(x, y)` | `einx.get_at("[x], ... -> ...", x, y)` |
| `torch.gather(x, 0, y)` / `torch.take_along_dim(x, y, 0)` | `einx.get_at("[x] b c, i b c -> i b c", x, y)` |
| `torch.index_select(x, 1, y)` / `tf.gather(x, y, axis=1)` | `einx.get_at("a [x] c, i -> a i c", x, y)` |
| `tf.gather_nd(x, y)` | `einx.get_at("[...], b [i] -> b", x, y)` |
| `tf.gather_nd(x, y, batch_dims=1)` | `einx.get_at("a [...], a b [i] -> a b", x, y)` |
| `x[i, j]` (paired integer arrays) | `einx.get_at("[x y], a, a -> a", x, i, j)` |
| `x[coords[:, 0], coords[:, 1]]` | `einx.get_at("[x y], a [2] -> a", x, coords)` |

### einsum → einx

einsum has two modes: the rarely used Einstein mode (`"ij,jk"`, contracted iff an index appears twice) and the common non-Einstein mode (`"ij,jk->ik"`, contracted iff an index appears in the input but not the output). einx is not Einstein notation — it is loop notation for vectorization — but for the four operations einsum covers, the mapping is direct:

| einsum | einx |
| --- | --- |
| `einsum("ab,bc->ac", x, y)` | `einx.dot("a [b], [b] c -> a c", x, y)` |
| `einsum("ab->a", x)` | `einx.sum("a [b] -> a", x)` |
| `einsum("a,b->ab", x, y)` | `einx.multiply("a, b -> a b", x, y)` |
| `einsum("ab->ba", x)` | `einx.id("a b -> b a", x)` |

Derive the operation from the maths rather than wrapping the string: `einsum("beag,dcf->abcdegf")` is just `einx.multiply("b e a g, d c f -> a b c d e f")`, not a dot. einx also catches typos that einsum accepts silently, e.g. `einx.dot("i [j], [i] k -> i k", x, y)` raises because axis `i` appears both inside and outside brackets.

### einops → einx

| einops | einx |
| --- | --- |
| `rearrange(x, "a b c -> a (b c)")` | `einx.id("a b c -> a (b c)", x)` |
| `rearrange(x, "a (b c) -> a b c", b=3)` | `einx.id("a (b c) -> a b c", x, b=3)` |
| `repeat(x, "a b -> a b c", c=3)` | `einx.id("a b -> a b c", x, c=3)` |
| `reduce(x, "a b -> a", reduction="min")` | `einx.min("a [b] -> a", x)` |
| `einsum(x, y, "a b, b c -> a c")` | `einx.dot("a [b], [b] c -> a c", x, y)` |
| `pack([x, y], "a b *")` | `einx.id("a b c1, a b c2 -> a b (c1 + c2)", x, y)` |

einx ellipses repeat a whole sub-expression and compose with brackets and compositions, e.g. `einx.mean("(s [ds])...", x, ds=4)` works for any number of spatial axes, whereas einops has to spell each dimensionality out. `einops.pack` also requires pre-aligned shapes; `+` compositions do not.

### vmap and named tensors

- Stacked `vmap` applications (with `in_axes`/`out_axes`) collapse into a single einx expression. Only the non-vectorized axes are written inside `einx.{jax,torch,mlx}.adapt_with_vmap`-decorated functions; vectorized axes are handled by the adapter.
- einx axis names play the role of named-tensor labels, and einx can match named tensors by name. Equal names enforce equal sizes (`einx.add("tokens, token -> token", x, y)` raises), and explicit outputs pin the axis order that named tensors leave undefined.

## Error triage

| Error | Raised when |
| --- | --- |
| `einx.errors.SyntaxError` | invalid expression grammar: unclosed brackets/parentheses, bad arrows or ellipsis placement |
| `einx.errors.RankError` | the rank of an expression cannot be determined from tensor ranks and constraints |
| `einx.errors.AxisSizeError` | axis sizes cannot be determined or conflict (e.g. ambiguous flattening, mismatched tied axes) |
| `einx.errors.SemanticError` | operation-specific rules are violated, e.g. wrong bracket count or invalid contraction structure |
| `einx.errors.OperationNotSupportedError` | the selected backend does not implement the operation (e.g. `get_at` on `jax.einsum`) |
| `einx.errors.ImportBackendError` | a requested backend failed to import or initialise (missing framework, PyTorch < 2.2) |
| `einx.errors.BackendResolutionError` | no backend or several equally ranked backends match the argument types |
| `einx.errors.CallOperationError` | the compiled function failed at runtime, e.g. a custom adapter returned the wrong type |
| `RemovedOperationError` (internal, not exported through `einx`/`einx.errors`) | a pre-0.4 entry point was called (`einx.vmap`, `einx.reduce`, `einx.elementwise`, `einx.arange`, `einx.vmap_with_axis`); the message names the replacement |

v0.4 error messages reproduce the offending expression with a caret and list the argument shapes:

```
einx.errors.AxisSizeError: Failed to uniquely determine the size of the axes a, b. Please provide more constraints.
Expression: "(a b) c -> a b c"
              ^ ^       ^ ^
The operation was called with the following arguments:
  - Positional argument #1: Tensor with shape (10, 5)
```

Deprecation warnings to act on: `einx.rearrange` → `einx.id`, `einx.check` → `einx.id`, and `keepdims=True` → `"a ([b])"`. An unknown backend *name* (e.g. `"jax.einsum"` when JAX is not installed) raises a plain `ValueError` listing the registered backends, which is different from `OperationNotSupportedError`.

## Review checklist

For each einx expression in a patch:

1. Match each tensor shape to its input expression.
2. Identify the bracketed sub-tensors and state the elementary op signature.
3. Identify vectorized axes and the expected permutation/broadcasting.
4. Confirm the output expression shape, and prefer explicit outputs in library code.
5. Confirm constraints for new, unflattened, squeezed or elliptic axes.
6. Confirm that no deprecated or removed API is used (`rearrange`, `check`, `keepdims`, `vmap`, `reduce`, `elementwise`, `arange`, `cse=`, `op=`).
7. Add equivalence tests against the original framework operation.

## Source URLs

- https://einx.readthedocs.io/en/latest/ (index; documents einx 0.4.3)
- https://einx.readthedocs.io/en/latest/gettingstarted/installation.html
- https://einx.readthedocs.io/en/latest/gettingstarted/basics.html
- https://einx.readthedocs.io/en/latest/gettingstarted/advanced.html
- https://einx.readthedocs.io/en/latest/gettingstarted/backends.html
- https://einx.readthedocs.io/en/latest/more/whyeinx.html
- https://einx.readthedocs.io/en/latest/more/isthiseinsteinnotation.html
- https://einx.readthedocs.io/en/latest/more/operations.html
- https://einx.readthedocs.io/en/latest/more/compiledcode.html
- https://einx.readthedocs.io/en/latest/comparison/numpylike.html
- https://einx.readthedocs.io/en/latest/comparison/ein.html
- https://einx.readthedocs.io/en/latest/comparison/vmap.html
- https://einx.readthedocs.io/en/latest/comparison/namedtensor.html
- https://einx.readthedocs.io/en/latest/api/operations.html
- https://einx.readthedocs.io/en/latest/api/adapters.html
- https://einx.readthedocs.io/en/latest/api/others.html
- https://einx.readthedocs.io/en/latest/api/others/solvers.html
- https://einx.readthedocs.io/en/latest/api/others/solvers/einx.solve_shapes.html
- https://einx.readthedocs.io/en/latest/api/others/solvers/einx.solve_axes.html
- https://einx.readthedocs.io/en/latest/api/others/solvers/einx.matches.html
- https://github.com/fferflo/einx (source; release notes in `CHANGELOG.md`)

The pre-0.4 doc paths (`gettingstarted/tutorial.html`, `more/why.html`, `more/examples.html`, `more/compiled.html`, `other/numpylike.html`, `other/vmap.html`) no longer exist and return 404.
