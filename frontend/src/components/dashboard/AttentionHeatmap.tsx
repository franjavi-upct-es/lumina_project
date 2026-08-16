// frontend/src/components/dashboard/AttentionHeatmap.tsx
//
// Cross-Modal Attention — dark-theme variant.
//
// Two render modes, both fed by REAL data (no fabricated cells/labels):
//   * `matrix`  — a genuine 3×3 row-stochastic cross-modal attention matrix
//                 (Price/News/Graph), rendered as a heatmap.
//   * `weights` — the per-modality importance 3-vector exposed by the agent
//                 status endpoint, rendered as a labelled bar set when no full
//                 matrix is available.
// The subtitle and footer are derived from the data (dominant modality,
// attention entropy), not hardcoded.

import { useMemo, useState } from "react";

const MODALITIES = [
  { name: "Price", dim: 128, color: "#5ba6f5" },
  { name: "News", dim: 64, color: "#a475f9" },
  { name: "Graph", dim: 32, color: "#22c55e" },
] as const;

const CELL_PX = 96;
const LABEL_PX = 80;

function isSquareMatrix(arr: unknown): arr is number[][] {
  if (!Array.isArray(arr) || arr.length === 0) return false;
  const n = arr.length;
  return arr.every((row) => Array.isArray(row) && row.length === n);
}

// Shannon entropy of a (non-negative) weight vector, normalized to [0,1] over
// the number of modalities — a real "how spread out is attention" readout.
function normalizedEntropy(weights: number[]): number {
  const sum = weights.reduce((a, b) => a + Math.max(0, b), 0);
  if (sum <= 0) return 0;
  const p = weights.map((w) => Math.max(0, w) / sum);
  const h = -p.reduce((acc, x) => acc + (x > 0 ? x * Math.log(x) : 0), 0);
  return h / Math.log(weights.length);
}

function dominantModality(weights: number[]): string {
  let best = 0;
  for (let i = 1; i < weights.length; i += 1) if (weights[i] > weights[best]) best = i;
  return MODALITIES[best]?.name ?? "—";
}

function cellColor(weight: number, i: number, j: number): string {
  const w = Math.max(0, Math.min(1, weight));
  if (i === j) {
    const hueByMod = [212, 268, 142];
    const h = hueByMod[i];
    return `hsl(${h}, 65%, ${18 + w * 28}%)`;
  }
  return `hsl(212, ${30 + w * 30}%, ${12 + w * 18}%)`;
}

interface AttentionHeatmapProps {
  /** Genuine 3×3 row-stochastic cross-modal matrix, when available. */
  matrix?: number[][];
  /** Per-modality importance 3-vector (Price/News/Graph) fallback. */
  weights?: number[];
  title?: string;
}

export function AttentionHeatmap({ matrix, weights, title = "Cross-Modal Attention" }: AttentionHeatmapProps) {
  const [hovered, setHovered] = useState<{ i: number; j: number; v: number } | null>(null);

  const validMatrix = useMemo(
    () => (isSquareMatrix(matrix) && matrix!.length === MODALITIES.length ? matrix! : null),
    [matrix],
  );
  const validWeights = useMemo(
    () => (Array.isArray(weights) && weights.length === MODALITIES.length ? weights! : null),
    [weights],
  );

  // Column means give the marginal per-modality importance from a matrix.
  const marginal = useMemo<number[] | null>(() => {
    if (validMatrix) {
      return [0, 1, 2].map((j) => (validMatrix[0][j] + validMatrix[1][j] + validMatrix[2][j]) / 3);
    }
    return validWeights;
  }, [validMatrix, validWeights]);

  const subtitle = marginal
    ? `${dominantModality(marginal)}-led · entropy ${normalizedEntropy(marginal).toFixed(2)}`
    : "awaiting fusion output";

  return (
    <section className="lx-panel" style={{ height: "100%" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 14 }}>
        <div>
          <div className="lx-label">Cross-Modal</div>
          <h2 style={{ margin: "2px 0 0 0", fontSize: 14, fontWeight: 600 }}>{title}</h2>
        </div>
        <small className="lx-dim lx-mono" style={{ fontSize: 11 }}>{subtitle}</small>
      </header>

      {validMatrix ? (
        <MatrixView matrix={validMatrix} hovered={hovered} setHovered={setHovered} />
      ) : validWeights ? (
        <WeightsView weights={validWeights} />
      ) : (
        <div className="lx-dim" style={{ padding: 12, textAlign: "center", fontSize: 12 }}>
          Waiting for attention weights from the fusion service…
        </div>
      )}
    </section>
  );
}

function MatrixView({
  matrix,
  hovered,
  setHovered,
}: {
  matrix: number[][];
  hovered: { i: number; j: number; v: number } | null;
  setHovered: (h: { i: number; j: number; v: number } | null) => void;
}) {
  return (
    <>
      <div style={{ display: "flex", justifyContent: "center" }}>
        <div>
          <div style={{ display: "flex" }}>
            <div style={{ width: LABEL_PX }} />
            {MODALITIES.map((m) => (
              <div
                key={m.name}
                style={{
                  width: CELL_PX,
                  textAlign: "center",
                  fontSize: 10,
                  fontWeight: 600,
                  letterSpacing: "0.12em",
                  color: m.color,
                  padding: "4px 0",
                  textTransform: "uppercase",
                }}
              >
                {m.name}
                <div className="lx-dim" style={{ fontSize: 9, fontWeight: 400, letterSpacing: 0 }}>{m.dim}-d</div>
              </div>
            ))}
          </div>

          {matrix.map((row, i) => (
            <div key={i} style={{ display: "flex" }}>
              <div
                style={{
                  width: LABEL_PX,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "flex-end",
                  paddingRight: 10,
                  fontSize: 10,
                  fontWeight: 600,
                  letterSpacing: "0.12em",
                  textTransform: "uppercase",
                  color: MODALITIES[i].color,
                }}
              >
                {MODALITIES[i].name}
              </div>
              {row.map((v, j) => {
                const isHover = hovered?.i === i && hovered?.j === j;
                return (
                  <div
                    key={j}
                    onMouseEnter={() => setHovered({ i, j, v })}
                    onMouseLeave={() => setHovered(null)}
                    style={{
                      width: CELL_PX,
                      height: CELL_PX,
                      background: cellColor(v, i, j),
                      margin: 2,
                      border: isHover ? "1px solid var(--accent-bright)" : "1px solid rgba(255,255,255,0.04)",
                      borderRadius: 6,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontSize: 18,
                      fontWeight: 500,
                      fontFamily: "var(--font-mono)",
                      color: v > 0.4 ? "#fff" : "rgba(226,232,240,0.85)",
                      transition: "background 200ms ease-out",
                      cursor: "default",
                    }}
                  >
                    {v.toFixed(2)}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      <hr className="lx-divider" />
      <div className="lx-dim" style={{ display: "flex", justifyContent: "space-between", fontSize: 10 }}>
        <span>Rows: query modality · Cols: key modality</span>
        <span className="lx-mono">softmax · rows sum to 1</span>
      </div>
    </>
  );
}

function WeightsView({ weights }: { weights: number[] }) {
  const max = Math.max(...weights, 1e-6);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14, padding: "8px 4px" }}>
      <div className="lx-dim" style={{ fontSize: 11 }}>
        Per-modality attention weight (no full 3×3 matrix exposed by the backend yet):
      </div>
      {MODALITIES.map((m, i) => (
        <div key={m.name} style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span
            style={{
              width: 64,
              fontSize: 10,
              fontWeight: 600,
              letterSpacing: "0.12em",
              textTransform: "uppercase",
              color: m.color,
            }}
          >
            {m.name}
          </span>
          <div style={{ flex: 1, height: 14, background: "rgba(148,163,184,0.10)", borderRadius: 4, overflow: "hidden" }}>
            <div
              style={{
                width: `${Math.max(2, (weights[i] / max) * 100)}%`,
                height: "100%",
                background: m.color,
                transition: "width 250ms ease-out",
              }}
            />
          </div>
          <span className="lx-mono" style={{ width: 48, textAlign: "right", fontSize: 12 }}>
            {weights[i].toFixed(3)}
          </span>
        </div>
      ))}
    </div>
  );
}
