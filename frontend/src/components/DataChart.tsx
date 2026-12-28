// Simple SVG bar chart for DB results (spec §13): first text column is
// the label, first numeric column the value. Renders nothing when the
// result has no label+number shape.
import type { DataRow } from '../lib/api'

export default function DataChart({ rows }: { rows: DataRow[] }) {
  if (!rows || rows.length < 2 || rows.length > 30) return null
  const columns = Object.keys(rows[0])
  const labelCol = columns.find((c) => typeof rows[0][c] === 'string')
  const valueCol = columns.find(
    (c) => c !== labelCol && rows.every((r) => typeof r[c] === 'number'),
  )
  if (!labelCol || !valueCol) return null
  const values = rows.map((r) => Number(r[valueCol]))
  const max = Math.max(...values, 1)
  const width = 560
  const barH = 22
  const height = rows.length * (barH + 6) + 10
  return (
    <figure className="data-chart" aria-label={`Bar chart of ${valueCol} by ${labelCol}`}>
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img">
        {rows.map((r, i) => {
          const v = Number(r[valueCol])
          const w = Math.max(2, (v / max) * 300)
          const y = 5 + i * (barH + 6)
          return (
            <g key={i}>
              <text x="0" y={y + 15} fontSize="12" fill="currentColor">
                {String(r[labelCol]).slice(0, 24)}
              </text>
              <rect x="170" y={y} width={w} height={barH} rx="3" fill="#2563eb" />
              <text x={175 + w} y={y + 15} fontSize="12" fill="currentColor">
                {v}
              </text>
            </g>
          )
        })}
      </svg>
      <figcaption className="muted small">
        {valueCol} by {labelCol}
      </figcaption>
    </figure>
  )
}
