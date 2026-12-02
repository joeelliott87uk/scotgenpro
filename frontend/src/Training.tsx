
import React, { useEffect, useState } from 'react';

import {
  getModels,
  getDatasets,
  getTrainingStatus,
  getTrainingMetrics,
  getTrainingLogs,
  getTrainingRuns,
  startTraining,
  stopTraining,
  resumeTraining,
  type ModelConfig,
  type Dataset,
  type TrainingConfig,
  type TrainingStatus,
  type TrainingMetric,
  type TrainingRun,
} from './api';

import LossChart from './LossChart';

export default function Training() {
  const [config, setConfig] = useState<TrainingConfig>({
    model: 'scotgen_l',
    device: 'cuda',
    dataset: '',
    steps: 10000,
    learningRate: 0.0001,
    accumulation: 4,
    precision: 'bf16',
    optimizer: 'gpu',
  });

  const [models, setModels] = useState<ModelConfig[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [metrics, setMetrics] = useState<TrainingMetric[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [error, setError] = useState('');
  const [connectionError, setConnectionError] = useState('');
  const [busy, setBusy] = useState(false);

  const running =
    status?.status === 'running' ||
    status?.status === 'stopping';

  const enabled = status?.execution_enabled === true;

  async function refresh() {
    try {
      const [
        nextStatus,
        nextMetrics,
        nextLogs,
        nextRuns,
      ] = await Promise.all([
        getTrainingStatus(),
        getTrainingMetrics(),
        getTrainingLogs(),
        getTrainingRuns(),
      ]);

      setStatus(nextStatus);
      setMetrics(nextMetrics);
      setLogs(nextLogs);
      setRuns(nextRuns);
      setConnectionError('');
    } catch {
      setConnectionError('Training service unavailable.');
      setStatus(null);
    }
  }

  useEffect(() => {
    getModels().then(setModels).catch(() => setModels([]));

    getDatasets()
      .then(setDatasets)
      .catch(() => setDatasets([]));

    refresh();

    const interval = setInterval(refresh, 3000);

    return () => clearInterval(interval);
  }, []);

  function update<K extends keyof TrainingConfig>(
    key: K,
    value: TrainingConfig[K]
  ) {
    setConfig((previous) => ({
      ...previous,
      [key]: value,
    }));
  }

  async function perform(action: () => Promise<unknown>) {
    setBusy(true);
    setError('');

    try {
      await action();
      await refresh();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Request failed.'
      );
    } finally {
      setBusy(false);
    }
  }

  function exportConfig() {
    const blob = new Blob(
      [JSON.stringify(config, null, 2)],
      { type: 'application/json' }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');

    link.href = url;
    link.download = 'scotgen-training-config.json';
    link.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <>
      <div className="page-heading">
        <h1>Training</h1>
        <p>
          Configure, execute and monitor ScotGen training sessions.
        </p>
      </div>

      {!enabled && (
        <div className="notice">
          <strong>Training execution disabled</strong>
          <p>
            This host is configured for research and inspection.
            Enable execution on your dedicated training machine.
          </p>
        </div>
      )}

      {connectionError && (
        <div className="error-panel">{connectionError}</div>
      )}

      {error && (
        <div className="error-panel">{error}</div>
      )}

      <div className="training-grid">
        <section className="panel">
          <h2>Training configuration</h2>

          <fieldset disabled={running || busy}>
            <div className="form-grid">
              <label>
                Model configuration
                <select
                  value={config.model}
                  onChange={(e) => update('model', e.target.value)}
                >
                  {models.map((model) => (
                    <option key={model.id} value={model.id}>
                      {model.name}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                Training device
                <select
                  value={config.device}
                  onChange={(e) => {
                    const device = e.target.value;

                    setConfig((previous) => ({
                      ...previous,
                      device,
                      precision:
                        device === 'cpu' ? 'fp32' : previous.precision,
                      optimizer:
                        device === 'cpu' ? 'cpu' : previous.optimizer,
                    }));
                  }}
                >
                  <option value="cuda">CUDA GPU</option>
                  <option value="cpu">CPU</option>
                </select>
              </label>

              <label className="full-width">
                Prepared dataset
                <select
                  value={
                    datasets.some((d) => d.path === config.dataset)
                      ? config.dataset
                      : ''
                  }
                  onChange={(e) => update('dataset', e.target.value)}
                >
                  <option value="">Select prepared dataset</option>

                  {datasets
                    .filter((dataset) => dataset.manifest_present)
                    .map((dataset) => (
                      <option key={dataset.path} value={dataset.path}>
                        {dataset.name}
                      </option>
                    ))}
                </select>
              </label>

              <label className="full-width">
                Dataset path
                <input
                  value={config.dataset}
                  placeholder="Directory containing manifest.json"
                  onChange={(e) => update('dataset', e.target.value)}
                />
              </label>

              <label>
                Optimiser steps
                <input
                  type="number"
                  min="1"
                  value={config.steps}
                  onChange={(e) =>
                    update('steps', Number(e.target.value))
                  }
                />
              </label>

              <label>
                Learning rate
                <input
                  type="number"
                  min="0.000001"
                  max="0.01"
                  step="0.000001"
                  value={config.learningRate}
                  onChange={(e) =>
                    update('learningRate', Number(e.target.value))
                  }
                />
              </label>

              <label>
                Gradient accumulation
                <input
                  type="number"
                  min="1"
                  max="256"
                  value={config.accumulation}
                  onChange={(e) =>
                    update('accumulation', Number(e.target.value))
                  }
                />
              </label>

              <label>
                Precision
                <select
                  value={config.precision}
                  disabled={config.device === 'cpu'}
                  onChange={(e) =>
                    update('precision', e.target.value)
                  }
                >
                  <option value="bf16">BF16</option>
                  <option value="fp32">FP32</option>
                </select>
              </label>

              <label>
                Optimiser placement
                <select
                  value={config.optimizer}
                  disabled={config.device === 'cpu'}
                  onChange={(e) =>
                    update('optimizer', e.target.value)
                  }
                >
                  <option value="gpu">GPU AdamW</option>
                  <option value="cpu">CPU-offloaded AdamW</option>
                </select>
              </label>
            </div>
          </fieldset>

          <div className="actions">
            <button
              className="primary"
              disabled={
                !enabled ||
                running ||
                busy ||
                !config.dataset.trim() ||
                config.steps < 1 ||
                !models.some((m) => m.id === config.model)
              }
              onClick={() =>
                perform(() => startTraining(config))
              }
            >
              Start training
            </button>

            <button
              className="danger"
              disabled={
                status?.status !== 'running' || busy
              }
              onClick={() => {
                if (
                  window.confirm(
                    'Stop training? Progress since the latest checkpoint may be lost.'
                  )
                ) {
                  perform(stopTraining);
                }
              }}
            >
              Stop training
            </button>

            <button
              className="secondary"
              onClick={exportConfig}
            >
              Export configuration
            </button>
          </div>
        </section>

        <section className="panel">
          <h2>Training session</h2>

          <div className="detail-row">
            <span>Status</span>
            <span className="tag">
              {status?.status ?? 'Unavailable'}
            </span>
          </div>

          <div className="detail-row">
            <span>Run ID</span>
            <strong>{status?.run_id ?? '—'}</strong>
          </div>

          <div className="detail-row">
            <span>Current step</span>
            <strong>
              {status?.step?.toLocaleString() ?? '—'}
            </strong>
          </div>

          <div className="detail-row">
            <span>Flow loss</span>
            <strong>
              {status?.loss?.toFixed(4) ?? '—'}
            </strong>
          </div>

          <div className="detail-row">
            <span>Validation loss</span>
            <strong>
              {status?.validation_loss?.toFixed(4) ?? '—'}
            </strong>
          </div>

          <div className="detail-row">
            <span>Step duration</span>
            <strong>
              {status?.step_duration != null
                ? `${status.step_duration.toFixed(2)}s`
                : '—'}
            </strong>
          </div>

          <div className="detail-row">
            <span>Latest checkpoint</span>
            <strong>{status?.checkpoint ?? '—'}</strong>
          </div>

          <div className="detail-row">
            <span>Training controller</span>
            <strong className={
              status?.controller_connected ? 'good' : 'warning'
            }>
              {status?.controller_connected
                ? 'Connected'
                : 'Unavailable'}
            </strong>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-heading">
          <h2>Training performance</h2>
          <span className="tag">
            {metrics.length.toLocaleString()} measurements
          </span>
        </div>

        <LossChart metrics={metrics} />
      </section>

      <section className="panel">
        <div className="panel-heading">
          <h2>Training console</h2>
          <span className="tag">
            {running ? 'Live' : 'Idle'}
          </span>
        </div>

        <pre className="console live-console">
          {logs.length
            ? logs.join('\n')
            : '[SYSTEM] No active training output.'}
        </pre>
      </section>

      <section className="panel">
        <h2>Training history</h2>

        {runs.length === 0 ? (
          <div className="empty-state">
            <div className="empty-symbol">◇</div>
            <strong>No previous training sessions</strong>
            <p>
              Saved runs and recoverable checkpoints will appear here.
            </p>
          </div>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Run ID</th>
                  <th>Model</th>
                  <th>Session steps</th>
                  <th>Checkpoint</th>
                  <th>Action</th>
                </tr>
              </thead>

              <tbody>
                {runs.map((run) => (
                  <tr key={run.id}>
                    <td>{run.id}</td>
                    <td>{run.model}</td>
                    <td>{run.steps.toLocaleString()}</td>
                    <td>
                      <span className={
                        run.checkpoint_available
                          ? 'good'
                          : 'muted'
                      }>
                        {run.checkpoint_available
                          ? 'Available'
                          : 'None'}
                      </span>
                    </td>

                    <td>
                      <button
                        className="secondary"
                        disabled={
                          !enabled ||
                          running ||
                          busy ||
                          !run.checkpoint_available
                        }
                        onClick={() =>
                          perform(() => resumeTraining(run.id))
                        }
                      >
                        Resume
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
