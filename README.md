# einx-array-operation

An [agent skill](https://agentskills.io) that guides coding agents in using [einx](https://einx.readthedocs.io/en/latest/) notation for tensor operations across NumPy, PyTorch, JAX, TensorFlow, MLX, Tinygrad, and the Python Array API.

The skill helps agents author, translate, optimize, and debug tensor code with `einx`: it turns `reshape` / `permute` / `einsum` / `einops` / `vmap` / `gather` / `scatter` / reduction / sort calls into idiomatic einx expressions and fixes shape, bracket, backend, adapter, and axis-constraint errors.

Written against **einx 0.4.x** (0.4.3 current), including the 0.4.0 breaking changes.

## Install

Install the skill with the [skills CLI](https://github.com/vercel-labs/skills):

```bash
npx skills add gRox167/einx-array-operation
```

Install to a specific agent (e.g. OpenCode):

```bash
npx skills add gRox167/einx-array-operation -a opencode -y
```

Install all skills to all agents non-interactively:

```bash
npx skills add gRox167/einx-array-operation --all -y
```

## Use without installing

Generate the skill prompt and pipe it into a supported agent, or start the agent interactively:

```bash
npx skills use gRox167/einx-array-operation --skill einx | opencode
npx skills use gRox167/einx-array-operation --skill einx --agent claude-code
```

## What the skill does

- Teaches the 0.4 core model: brackets mark the elementary operation's signature, unbracketed axes are loop-notation vectorization, and vectorized axis order is a permutation.
- Picks the right elementary op (`einx.id`, `dot`, reductions, `get_at`, `set_at`/`add_at`/`subtract_at`, `softmax`/`sort`/`flip`/`roll`, `argmax`/`argmin`/`argsort`, ...) for the task.
- Writes vectorization expressions with correct bracket placement and axis tying, including squeezing with `1`, diagonal extraction from repeated axis names, and implicit outputs.
- Translates framework calls (`reshape`, `transpose`, `einsum`, `matmul`, `torch.gather`, `scatter`, stacked `vmap`, `einops.rearrange`/`reduce`/`pack`, ...) into einx.
- Handles axis constraints, flattened `(a b)` and concatenated `(a + b)` compositions, composable ellipses (`s...`), numeric axes, nested `,`/`->`, and tensor factories.
- Covers einx 0.4 adapters (`adapt_with_vmap`, `adapt_numpylike_reduce`, `adapt_numpylike_elementwise`), the backend families (`{framework}`, `.numpylike`, `.einsum`, `.vmap`, `arrayapi`), and the expression solvers (`matches`, `solve_shapes`, `solve_axes`, including shape planning with `None` placeholders).
- Migrates pre-0.4 code (`rearrange`, `keepdims`, `vmap`/`reduce`/`elementwise`, `arange`, `check`, implicit second inputs, `cse=`, `|`) to the 0.4 API.
- Triages backend and shape errors, including the `einx.errors` class hierarchy, and validates rewrites with numerical-equivalence tests.

See [`SKILL.md`](SKILL.md) for the full instruction set, [`references/einx-cookbook.md`](references/einx-cookbook.md) for patterns, translation tables, and error triage, and [`references/einx-0.4-api.md`](references/einx-0.4-api.md) for the operation, adapter, backend, and error reference.

## Supported agents

The skill follows the shared [Agent Skills specification](https://agentskills.io) and works with OpenCode, Claude Code, Codex, Cursor, Cline, Gemini CLI, GitHub Copilot, Roo Code, Amp, Goose, and [many more](https://github.com/vercel-labs/skills#supported-agents).

## Repository layout

```
einx-array-operation/
  SKILL.md                     # skill definition (YAML frontmatter + instructions)
  references/
    einx-cookbook.md           # extended examples, translation tables, error triage
    einx-0.4-api.md            # operation/adapter/backend/error reference for einx 0.4.x
  README.md
  LICENSE
```

The repo is a single-skill repo using the root-level `SKILL.md` layout that the skills CLI discovers automatically.

## References

- einx documentation: https://einx.readthedocs.io/en/latest/
- einx source and changelog: https://github.com/fferflo/einx
- Agent Skills spec: https://agentskills.io
- skills CLI: https://github.com/vercel-labs/skills

## License

MIT © gRox167
