# Project instructions

Be concise and practical. Use plain, specific language and follow existing project conventions.

## Parity with @polyvise/core

`src/polyvise_api/core` is a port of `polyvise/polyvise-core` (currently v0.4.2-preview.4). Keep it behaviour-compatible:

- Wire JSON stays camelCase and field-for-field identical to the TS types, so stored runs and checkpoints move freely between implementations.
- Prompts, retry budgets, fallbacks, placeholder reporting and checkpoint keys must match the TS engine. When core changes, port the change and its tests together and note the core version here.
- `core` never imports from `api`. HTTP, auth, jobs and provider composition live in `src/polyvise_api/api`.
- Product presentation (Debatefrog's reading levels, Polyvise copy) stays in the apps; expose seams (`routing`, `promptPolicy`, `callback`) instead of adding product logic here.

## Verify

```bash
uv run ruff check src tests && uv run ruff format --check src tests && uv run pytest
```
