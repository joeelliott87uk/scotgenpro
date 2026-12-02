
import React from 'react';
import type { TrainingMetric } from './api';

export default function LossChart({
  metrics,
}: {
  metrics: TrainingMetric[];
}) {
  const points = metrics.filter(
    (metric) =>
      Number.isFinite(metric.flow_loss) &&
      Number.isFinite(metric.step)
  );

  if (!points.length) {
    return (
      <div className="chart-placeholder">
        <div className="empty-state">
          <div className="empty-symbol">◇</div>
          <strong>No training measurements</strong>
          <p>
            Real loss measurements will appear during training.
          </p>
        </div>
      </div>
    );
  }

  const width = 800;
  const height = 300;
  const padding = 48;

  const minStep = Math.min(...points.map((p) => p.step));
  const maxStep = Math.max(...points.map((p) => p.step));

  const validation = points.filter(
    (p) => typeof p.val_loss === 'number' &&
      Number.isFinite(p.val_loss)
  );

  const losses = [
    ...points.map((p) => p.flow_loss),
    ...validation.map((p) => p.val_loss as number),
  ];

  const minLoss = Math.min(...losses);
  const maxLoss = Math.max(...losses);

  const range = Math.max(maxLoss - minLoss, 0.0001);

  const lower = Math.max(0, minLoss - range * 0.1);
  const upper = maxLoss + range * 0.1;

  const x = (step: number) =>
    padding +
    ((step - minStep) / Math.max(maxStep - minStep, 1)) *
      (width - padding * 2);

  const y = (loss: number) =>
    height -
    padding -
    ((loss - lower) / Math.max(upper - lower, 0.0001)) *
      (height - padding * 2);

  const flowLine = points
    .map((p) => `${x(p.step)},${y(p.flow_loss)}`)
    .join(' ');

  const validationLine = validation
    .map((p) => `${x(p.step)},${y(p.val_loss as number)}`)
    .join(' ');

  const ticks = Array.from(
    { length: 5 },
    (_, index) => lower + ((upper - lower) * index) / 4
  );

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', display: 'block' }}
        role="img"
        aria-label="Training and validation loss over optimiser steps"
      >
        {ticks.map((tick, index) => (
          <g key={index}>
            <line
              x1={padding}
              x2={width - padding}
              y1={y(tick)}
              y2={y(tick)}
              stroke="#303641"
              strokeDasharray="4 5"
            />

            <text
              x={padding - 9}
              y={y(tick) + 4}
              textAnchor="end"
              fill="#939cad"
              fontSize="11"
            >
              {tick.toFixed(4)}
            </text>
          </g>
        ))}

        <polyline
          points={flowLine}
          fill="none"
          stroke="#82aaff"
          strokeWidth="2"
          strokeLinejoin="round"
        />

        <polyline
          points={validationLine}
          fill="none"
          stroke="#63c49b"
          strokeWidth="2"
          strokeLinejoin="round"
        />

        {points.length === 1 && (
          <circle
            cx={x(points[0].step)}
            cy={y(points[0].flow_loss)}
            r="4"
            fill="#82aaff"
          />
        )}

        {validation.map((p, index) => (
          <circle
            key={index}
            cx={x(p.step)}
            cy={y(p.val_loss as number)}
            r="3"
            fill="#63c49b"
          />
        ))}

        <text
          x={padding}
          y={height - 15}
          fill="#939cad"
          fontSize="12"
        >
          Step {minStep.toLocaleString()}
        </text>

        <text
          x={width - padding}
          y={height - 15}
          textAnchor="end"
          fill="#939cad"
          fontSize="12"
        >
          Step {maxStep.toLocaleString()}
        </text>
      </svg>

      <div className="chart-legend">
        <span style={{ color: '#82aaff' }}>
          ● Flow loss
        </span>

        <span style={{ color: '#63c49b' }}>
          ● Validation loss
        </span>
      </div>
    </div>
  );
}
