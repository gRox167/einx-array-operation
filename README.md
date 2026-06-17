# einx-array-operation

An [agent skill](https://agentskills.io) that guides coding agents in using [einx](https://einx.readthedocs.io/en/latest/) notation for tensor operations across NumPy, PyTorch, JAX, TensorFlow, MLX, Tinygrad, and the Python Array API.

The skill helps agents author, translate, optimize, and debug tensor code with `einx`: it turns `reshape` / `permute` / `einsum` / `einops` / `vmap` / `gather` / `scatter` / reduction calls into idiomatic einx expressions and fixes shape, bracket, backend, and axis-constraint errors.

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

- Picks the right elementary op (`einx.id`, `dot`, `sum`/`mean`/..., `get_at`, `set_at`, `softmax`, `argmax`, ...) for the task.
- Writes vectorization expressions with correct bracket placement and axis tying.
- Translates framework calls (`reshape`, `einsum`, `matmul`, `torch.gather`, `scatter`, stacked `vmap`, ...) into einx.
- Handles axis constraints, compositions `(a b)`, `(a + b)`, ellipses (`...`, named `s...`), numerical axes, and tensor factories.
- Triage backend errors and select backends (`numpy.numpylike`, `torch.vmap`, `jax.einsum`, ...) only when needed; uses `graph=True` to inspect generated code.
- Validates rewrites with small numerical-equivalence tests against the original framework op.

See [`SKILL.md`](SKILL.md) for the full instruction set and [`references/einx-cookbook.md`](references/einx-cookbook.md) for the operation catalog, advanced constructs, error triage, and source URLs.

## Supported agents

The skill follows the shared [Agent Skills specification](https://agentskills.io) and works with OpenCode, Claude Code, Codex, Cursor, Cline, Gemini CLI, GitHub Copilot, Roo Code, Amp, Goose, and [many more](https://github.com/vercel-labs/skills#supported-agents).

## Repository layout

```
einx-array-operation/
  SKILL.md                  # skill definition (YAML frontmatter + instructions)
  references/
    einx-cookbook.md        # extended examples and operation reference
  README.md
  LICENSE
```

The repo is a single-skill repo using the root-level `SKILL.md` layout that the skills CLI discovers automatically.

## References

- einx documentation: https://einx.readthedocs.io/en/latest/
- einx source: https://github.com/fferflo/einx
- Agent Skills spec: https://agentskills.io
- skills CLI: https://github.com/vercel-labs/skills

## License

MIT © gRox167
