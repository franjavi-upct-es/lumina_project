// frontend/src/types/backtest.types.ts
//
// Backtest wire types aliased from the backend-generated OpenAPI schemas
// (./api.generated.ts). Regenerate with `make openapi`.

import type { components } from "./api.generated";

export type BacktestRequest = components["schemas"]["BacktestRequest"];
// `equity_curve` is an additive optional field on BacktestResultResponse (see
// backend/api/schemas.py) so the Backtest page can render a real chart instead
// of a placeholder. It is part of the generated schema.
export type BacktestResult = components["schemas"]["BacktestResultResponse"];
