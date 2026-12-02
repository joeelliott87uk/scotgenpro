
import React, { useEffect, useState } from 'react';

interface Checkpoint {
  id: string;
  name: string;
  size_gb: number;
}

interface InferenceStatus {
  execution_enabled: boolean;
  busy: boolean;
  engine: string;
  text_encoder: string;
  decoder: string;
}

interface Generation {
  url: string;
  prompt: string;
  seed: number;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  checkpoint: string;
  duration: number;
}

export default function Inference() {
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [status, setStatus] = useState<InferenceStatus | null>(null);

  const [config, setConfig] = useState({
    checkpoint: '',
    prompt: '',
    width: 1024,
    height: 1024,
    steps: 30,
    guidance: 4,
    seed: 42,
  });

  const [result, setResult] = useState<Generation | null>(null);
  const [history, setHistory] = useState<Generation[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function refresh() {
    try {
      const [checkpointResponse, statusResponse] =
        await Promise.all([
          fetch('/api/inference/checkpoints'),
          fetch('/api/inference/status'),
        ]);

      if (!checkpointResponse.ok || !statusResponse.ok) {
        throw new Error('Inference service unavailable.');
      }

      const available: Checkpoint[] =
        await checkpointResponse.json();

      setCheckpoints(available);
      setStatus(await statusResponse.json());

      setConfig((previous) => ({
        ...previous,
        checkpoint: available.some(
          (item) => item.id === previous.checkpoint
        )
          ? previous.checkpoint
          : available[0]?.id || '',
      }));

      setError('');
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to load inference service.'
      );
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  function update<K extends keyof typeof config>(
    key: K,
    value: (typeof config)[K]
  ) {
    setConfig((previous) => ({
      ...previous,
      [key]: value,
    }));
  }

  async function generate() {
    setBusy(true);
    setError('');

    const started = performance.now();
    const settings = { ...config };

    try {
      const response = await fetch(
        '/api/inference/generate',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(settings),
        }
      );

      if (!response.ok) {
        const body = await response.json().catch(() => null);

        throw new Error(
          typeof body?.detail === 'string'
            ? body.detail
            : 'Generation failed.'
        );
      }

      const blob = await response.blob();

      const generated: Generation = {
        ...settings,
        url: URL.createObjectURL(blob),
        duration: (performance.now() - started) / 1000,
      };

      setResult(generated);
      setHistory((previous) => [
        generated,
        ...previous,
      ]);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Generation failed.'
      );
    } finally {
      setBusy(false);
    }
  }

  async function saveToDiary() {
    if (!result) return;

    try {
      const blob = await fetch(result.url).then(
        (response) => response.blob()
      );

      const params = new URLSearchParams({
        name: `scotgen-seed-${result.seed}.jpg`,
        model: 'ScotGen',
        step: '0',
        prompt: result.prompt,
      });

      const response = await fetch(
        `/api/diary?${params}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'image/jpeg',
          },
          body: blob,
        }
      );

      if (!response.ok) {
        throw new Error('Unable to save image.');
      }

      window.alert('Image saved to training diary.');
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to save image.'
      );
    }
  }

  function download() {
    if (!result) return;

    const link = document.createElement('a');

    link.href = result.url;
    link.download = `scotgen-${result.seed}.jpg`;
    link.click();
  }

  return (
    <>
      <div className="page-heading">
        <h1>Inference</h1>
        <p>
          Generate images from trained checkpoints and
          evaluate model behaviour.
        </p>
      </div>

      {status && !status.execution_enabled && (
        <div className="notice">
          <strong>Inference execution disabled</strong>
          <p>
            Connect a configured CUDA host with trained
            weights to generate images.
          </p>
        </div>
      )}

      {error && (
        <div className="error-panel">{error}</div>
      )}

      <div className="inference-grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>Generation settings</h2>

            <button
              className="secondary"
              disabled={busy}
              onClick={refresh}
            >
              Refresh
            </button>
          </div>

          <fieldset disabled={busy}>
            <div className="form-grid">
              <label className="full-width">
                Model checkpoint

                <select
                  value={config.checkpoint}
                  onChange={(e) =>
                    update('checkpoint', e.target.value)
                  }
                >
                  <option value="">
                    Select checkpoint
                  </option>

                  {checkpoints.map((checkpoint) => (
                    <option
                      key={checkpoint.id}
                      value={checkpoint.id}
                    >
                      {checkpoint.id} ({checkpoint.size_gb} GB)
                    </option>
                  ))}
                </select>
              </label>

              <label className="full-width">
                Prompt

                <textarea
                  rows={6}
                  value={config.prompt}
                  placeholder="Describe the image to generate..."
                  onChange={(e) =>
                    update('prompt', e.target.value)
                  }
                />
              </label>

              <label>
                Width

                <select
                  value={config.width}
                  onChange={(e) =>
                    update('width', Number(e.target.value))
                  }
                >
                  {[256, 512, 768, 1024, 1536, 2048].map(
                    (size) => (
                      <option key={size} value={size}>
                        {size}px
                      </option>
                    )
                  )}
                </select>
              </label>

              <label>
                Height

                <select
                  value={config.height}
                  onChange={(e) =>
                    update('height', Number(e.target.value))
                  }
                >
                  {[256, 512, 768, 1024, 1536, 2048].map(
                    (size) => (
                      <option key={size} value={size}>
                        {size}px
                      </option>
                    )
                  )}
                </select>
              </label>

              <label>
                Sampling steps

                <input
                  type="number"
                  min="1"
                  max="100"
                  value={config.steps}
                  onChange={(e) =>
                    update('steps', Number(e.target.value))
                  }
                />
              </label>

              <label>
                Guidance scale

                <input
                  type="number"
                  min="1"
                  max="20"
                  step="0.5"
                  value={config.guidance}
                  onChange={(e) =>
                    update('guidance', Number(e.target.value))
                  }
                />
              </label>

              <label className="full-width">
                Seed

                <input
                  type="number"
                  min="0"
                  max="4294967295"
                  value={config.seed}
                  onChange={(e) =>
                    update('seed', Number(e.target.value))
                  }
                />
              </label>
            </div>
          </fieldset>

          <div className="actions">
            <button
              className="primary"
              disabled={
                busy ||
                !status?.execution_enabled ||
                !config.checkpoint ||
                !config.prompt.trim()
              }
              onClick={generate}
            >
              {busy ? 'Generating...' : 'Generate image'}
            </button>

            <button
              className="secondary"
              disabled={busy}
              onClick={() =>
                update(
                  'seed',
                  Math.floor(Math.random() * 4294967296)
                )
              }
            >
              Random seed
            </button>
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <h2>Generated output</h2>

            <span className="tag">
              {busy ? 'Generating' : result ? 'Complete' : 'Ready'}
            </span>
          </div>

          <div className="inference-preview">
            {busy ? (
              <div className="empty-state">
                <div className="inference-spinner" />
                <strong>Generating image</strong>
                <p>
                  Encoding prompt, sampling latents
                  and decoding pixels.
                </p>
              </div>
            ) : result ? (
              <img src={result.url} alt={result.prompt} />
            ) : (
              <div className="empty-state">
                <div className="empty-symbol">◇</div>
                <strong>No generated output</strong>
                <p>
                  Select a trained checkpoint and enter
                  a generation prompt.
                </p>
              </div>
            )}
          </div>

          {result && (
            <>
              <div className="detail-row">
                <span>Generation time</span>
                <strong>{result.duration.toFixed(2)}s</strong>
              </div>

              <div className="detail-row">
                <span>Seed</span>
                <strong>{result.seed}</strong>
              </div>

              <div className="detail-row">
                <span>Resolution</span>
                <strong>
                  {result.width} × {result.height}
                </strong>
              </div>

              <div className="actions">
                <button
                  className="primary"
                  onClick={download}
                >
                  Download image
                </button>

                <button
                  className="secondary"
                  onClick={saveToDiary}
                >
                  Save to diary
                </button>
              </div>
            </>
          )}
        </section>
      </div>

      <section className="panel">
        <h2>Inference pipeline</h2>

        <div className="pipeline">
          {[
            'Text prompt',
            'Qwen encoder',
            'Seeded noise',
            'ScotGen transformer',
            'Rectified-flow sampling',
            'KVAE decoder',
            'Output image',
          ].map((stage, index) => (
            <React.Fragment key={stage}>
              {index > 0 && (
                <span className="pipeline-arrow">→</span>
              )}

              <div className="pipeline-stage">
                {stage}
              </div>
            </React.Fragment>
          ))}
        </div>
      </section>

      <section className="panel">
        <h2>Generation history</h2>

        {!history.length ? (
          <div className="empty-state">
            <strong>No generations in this session</strong>
            <p>
              Compare prompts, seeds and sampling
              configurations here.
            </p>
          </div>
        ) : (
          <div className="sample-grid">
            {history.map((image, index) => (
              <article
                className="sample-card"
                key={index}
                onClick={() => setResult(image)}
                style={{ cursor: 'pointer' }}
              >
                <img
                  src={image.url}
                  alt={image.prompt}
                />

                <div>
                  <strong>Seed {image.seed}</strong>

                  <small>
                    {image.steps} steps · CFG {image.guidance}
                  </small>

                  <p>{image.prompt}</p>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </>
  );
}
