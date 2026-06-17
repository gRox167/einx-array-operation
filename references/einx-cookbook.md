# einx cookbook reference

This reference is for Codex after the `einx` skill is selected. Keep `SKILL.md` as the primary behavioral instruction; use this file for examples and edge cases.

## Mental model

An einx operation has the form:

```python
outputs = einx.operation("input expressions -> output expressions", *inputs, **axis_constraints)
```

Read it in two passes:

1. Read the full input/output shapes.
2. Read bracketed subexpressions as the elementary operation signature; all other axes are vectorized.

Examples:

```python
# Sum over c, vectorized over a and b
einx.sum("a b [c] -> a b", x)

# Matrix multiply, vectorized over a and c
einx.dot("a [b], [b] c -> a c", x, y)

# Elementwise add, NumPy-style broadcasting by named axes
einx.add("a b, b -> a b", x, y)
```

## Operation catalog

### Shape-only identity: `einx.id`

Use `id` for shape transforms and identity-like composition:

```python
einx.id("a b c -> c a b", x)              # transpose/permute
einx.id("a b c -> a (b c)", x)            # flatten
einx.id("a (b c) -> a b c", x, c=4)       # unflatten
einx.id("a b -> a b 1", x)                # add unit axis
einx.id("a -> a b", x, b=10)              # broadcast new axis
xn, yn = einx.id("a, b -> a b, a b", x, y)  # meshgrid-like outer identity
einx.id("a b, a c -> a (b + c)", x, y)    # concatenate along named axis
```

Concatenated axes with `+` are an `id` feature. Avoid using `+` compositions in non-`id` operations unless current project tests prove support.

### Scalar elementwise operations

Built-ins include:

`add`, `subtract`, `multiply`, `true_divide`, `floor_divide`, `divide`, `logical_and`, `logical_or`, `where`, `less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `maximum`, `minimum`, `logaddexp`.

```python
einx.multiply("b h w c, c -> b h w c", x, gamma)
einx.where("b t, b t c, b t c -> b t c", mask, x, y)
einx.maximum("i, j -> i j", x, y)  # outer maximum
```

The implicit output for scalar ops is valid only when a unique input expression contains all named axes needed for broadcasting.

### Reductions

Built-ins include:

`sum`, `mean`, `var`, `std`, `prod`, `count_nonzero`, `any`, `all`, `max`, `min`, `logsumexp`.

```python
einx.mean("b [h w] c", x)                 # implicit -> b c
einx.sum("[a] b -> a b", x)               # reduce then broadcast back
einx.var("[...] c", x)                    # all axes except channel
einx.logsumexp("b q [k] h -> b q h", x)
```

### Dot products

`einx.dot` covers matrix multiply, vector dot, inner, tensordot-like contractions, grouped linear layers, and attention contractions.

```python
einx.dot("a [b], [b] c -> a c", x, y)
einx.dot("... [c_in], [c_in] c_out -> ... c_out", x, w)
einx.dot("b q [k] h, b [k] h c -> b q h c", attn, v)
```

No-bracket shorthand may be used for standard contractions:

```python
einx.dot("a b, b c -> a c", x, y)
```

Prefer explicit brackets in generated code because the contracted axes are then visually audited.

### Miscellaneous axis-local ops

```python
einx.flip("b [t] c", x)
einx.roll("b [t] c", x, shift=1)
einx.sort("b [t] c", x)
einx.softmax("b q [k] h", logits)
einx.log_softmax("b q [k] h", logits)
```

Use brackets to mark the axis or sub-tensor over which the elementary op is applied.

### Indexing and updates

`get_at` elementary signature: `[...] , [n] -> []`.

```python
# 2-D image coordinates
pixels = einx.get_at("b [h w] c, b p [2] -> b p c", image, coords)

# 1-D embedding lookup; scalar indices accepted for one bracketed value axis
emb = einx.get_at("[v] c, b t -> b t c", table, ids)

# Multiple coordinate tensors may be passed instead of one coordinate vector
values = einx.get_at("[a b c], p, p, p -> p", volume, ia, ib, ic)
```

`set_at`, `add_at`, and `subtract_at` elementary update signature: `[...] , [n], [] -> [...]`; the update tensor is last.

```python
updated = einx.set_at("b [h w] c, b p [2], b p c -> b [h w] c", image, coords, values)
accum = einx.add_at("b [h w] c, b p [2], b p c -> b [h w] c", image, coords, values)
```

Duplicate coordinate behavior and in-place mutation are backend-dependent; inspect with `graph=True` when those semantics matter.

### Arg operations

```python
idx2 = einx.argmax("a [b c] -> a [2]", x)
idx1 = einx.argmax("a [b] -> a", x)       # 1-D accepted shorthand
order = einx.argsort("a [b] -> a [b]", x)
```

`argmax`/`argmin` return coordinate vectors for bracketed axes. `argsort` sorts along a single bracketed axis and returns indices with the same axis shape.

## Advanced shape constructs

### Axis constraints

Use axis constraints for newly created dimensions, ambiguous factorizations, or sanity checks.

```python
einx.id("a -> a b", x, b=42)
einx.id("a (b c) -> a b c", x, c=4)
einx.id("a b -> b a", x, a=10, b=20)
```

### Numerical axes

Numerical axes are fresh every occurrence:

```python
# These two '3' axes are distinct logical axes.
einx.id("a b -> a b 3 3", x)
```

Do not use repeated numerical axes to mean "same axis". Use a named axis with a constraint:

```python
einx.id("a b c -> b a c", x, c=3)
```

### Ellipses

```python
einx.mean("b [...] c -> b c", x)
einx.mean("b (s [ds])... c -> b s... c", x, ds=2)
einx.id("b (s ds)... c -> b s... (ds... c)", x, ds=2)
```

Use named ellipses such as `s...` when repeated dimensions must correspond across input and output.

### Tensor factories

A tensor factory is a callable that takes a resolved `shape` tuple and returns a tensor. It is useful for initialization or random masks after shape inference.

```python
def ones(shape):
    return np.ones(shape)

y = einx.multiply("b t c, b t c -> b t c", x, ones)
```

Factories do not by themselves provide axis-size constraints. Pass explicit constraints when required.

## Backend notes

- Supported framework families: NumPy, PyTorch, JAX, TensorFlow, MLX, Tinygrad, and Python Array API compatible arrays.
- Default backend selection is usually correct and inferred from tensor types.
- Specialized backends are named like `{framework}.numpylike`, `{framework}.einsum`, and `{framework}.vmap`.
- Not every operation is supported by every specialized backend. Prefer default backend behavior unless the project has a measured reason to choose one.
- Use `graph=True` to print generated backend code:

```python
print(einx.mean("b [t] c -> b c", x, graph=True))
```

## Error triage

- `SyntaxError`: invalid expression grammar. Check brackets, parentheses, commas, arrows, and ellipsis placement.
- `RankError`: expression rank does not match tensor rank after resolving ellipses/compositions.
- `AxisSizeError`: tied axis names or constraints produce incompatible sizes.
- `SemanticError`: operation-specific rules are violated, such as invalid bracket placement or contraction structure.
- `OperationNotSupportedError`: selected backend cannot implement the operation.
- `BackendResolutionError`: backend cannot be inferred, often because incompatible framework tensors were mixed.
- `CallOperationError`: adapted/custom elementary op failed; inspect the bracketed tensor shapes passed to it.

## Review checklist

For each einx expression in a patch:

1. Match each tensor shape to its input expression.
2. Identify bracketed sub-tensors and state the elementary op signature.
3. Identify vectorized axes and expected broadcasting.
4. Confirm output expression shape.
5. Confirm constraints for new/unflattened/elliptic axes.
6. Prefer explicit outputs in library code.
7. Add equivalence tests for rewritten operations.

## Source URLs

- https://einx.readthedocs.io/en/latest/
- https://einx.readthedocs.io/en/latest/gettingstarted/tutorial.html
- https://einx.readthedocs.io/en/latest/gettingstarted/advanced.html
- https://einx.readthedocs.io/en/latest/gettingstarted/backends.html
- https://einx.readthedocs.io/en/latest/more/why.html
- https://einx.readthedocs.io/en/latest/more/examples.html
- https://einx.readthedocs.io/en/latest/more/compiled.html
- https://einx.readthedocs.io/en/latest/other/numpylike.html
- https://einx.readthedocs.io/en/latest/other/vmap.html
- https://einx.readthedocs.io/en/latest/api/operations.html
