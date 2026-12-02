
import React, { useEffect, useState } from 'react';

interface Sample {
  id: string;
  name: string;
  model: string;
  step: number;
  prompt: string;
  width: number;
  height: number;
  created: string;
  url: string;
}

async function request<T>(
  path: string,
  options?: RequestInit
): Promise<T> {
  const response = await fetch(`/api/diary${path}`, options);

  if (!response.ok) {
    const error = await response.json().catch(() => null);

    throw new Error(
      error?.detail || `Request failed: ${response.status}`
    );
  }

  return response.json();
}

export default function Diary() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [model, setModel] = useState('ScotGen-L');
  const [step, setStep] = useState(0);
  const [prompt, setPrompt] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [filter, setFilter] = useState('all');
  const [sort, setSort] = useState('newest');
  const [selected, setSelected] = useState<Sample | null>(null);
  const [progress, setProgress] = useState('');

  async function refresh() {
    try {
      setSamples(await request<Sample[]>(''));
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Unable to load samples.'
      );
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  async function upload() {
    setBusy(true);
    setError('');

    const failed: File[] = [];

    for (let index = 0; index < files.length; index++) {
      const file = files[index];

      setProgress(`Uploading ${index + 1} of ${files.length}`);

      const params = new URLSearchParams({
        name: file.name,
        model,
        step: String(step),
        prompt,
      });

      try {
        await request<Sample>(`?${params}`, {
          method: 'POST',
          headers: {
            'Content-Type': file.type || 'application/octet-stream',
          },
          body: file,
        });
      } catch (err) {
        failed.push(file);

        setError(
          err instanceof Error ? err.message : 'Upload failed.'
        );
      }
    }

    setFiles(failed);
    setProgress('');
    setBusy(false);

    await refresh();
  }

  async function remove(sample: Sample) {
    if (!window.confirm(`Delete ${sample.name}?`)) return;

    try {
      await request(`/${sample.id}`, {
        method: 'DELETE',
      });

      setSelected(null);
      await refresh();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Deletion failed.'
      );
    }
  }

  const models = Array.from(
    new Set(samples.map((sample) => sample.model))
  );

  const checkpoints = new Set(
    samples.map((sample) => `${sample.model}:${sample.step}`)
  );

  const visible = samples
    .filter((sample) =>
      filter === 'all' || sample.model === filter
    )
    .sort((a, b) => {
      if (sort === 'step-asc') return a.step - b.step;
      if (sort === 'step-desc') return b.step - a.step;

      return b.created.localeCompare(a.created);
    });

  return (
    <>
      <div className="page-heading">
        <h1>Training diary</h1>
        <p>
          Document and compare ScotGen's visual development
          across training checkpoints.
        </p>
      </div>

      {error && <div className="error-panel">{error}</div>}

      <div className="metrics-grid">
        <div className="metric panel">
          <span className="muted">Research samples</span>
          <strong>{samples.length}</strong>
          <small>Persistently stored images</small>
        </div>

        <div className="metric panel">
          <span className="muted">Checkpoints</span>
          <strong>{checkpoints.size}</strong>
          <small>Documented model stages</small>
        </div>

        <div className="metric panel">
          <span className="muted">Models</span>
          <strong>{models.length}</strong>
          <small>Represented configurations</small>
        </div>

        <div className="metric panel">
          <span className="muted">Latest recorded step</span>
          <strong>
            {samples.length
              ? Math.max(...samples.map((s) => s.step)).toLocaleString()
              : '—'}
          </strong>
          <small>Across imported samples</small>
        </div>
      </div>

      <section className="panel">
        <h2>Record training samples</h2>

        <fieldset disabled={busy}>
          <div className="form-grid">
            <label>
              Model
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
              />
            </label>

            <label>
              Training checkpoint step
              <input
                type="number"
                min="0"
                value={step}
                onChange={(e) =>
                  setStep(Math.max(0, Number(e.target.value)))
                }
              />
            </label>

            <label className="full-width">
              Generation prompt
              <textarea
                rows={3}
                value={prompt}
                placeholder="Prompt used to generate these samples"
                onChange={(e) => setPrompt(e.target.value)}
              />
            </label>
          </div>

          <label
            className="upload-area"
            style={{ marginTop: 20 }}
          >
            <span className="empty-symbol">＋</span>

            <strong>
              {files.length
                ? `${files.length} images selected`
                : 'Select ScotGen research samples'}
            </strong>

            <p>PNG, JPEG or WebP · Maximum 25 MB per image</p>

            <input
              type="file"
              multiple
              accept=".png,.jpg,.jpeg,.webp"
              onChange={(e) =>
                setFiles(Array.from(e.target.files || []))
              }
            />
          </label>
        </fieldset>

        <div className="actions">
          <button
            className="primary"
            disabled={busy || !files.length || !model.trim()}
            onClick={upload}
          >
            {busy ? progress : 'Save to training diary'}
          </button>

          <button
            className="secondary"
            disabled={busy}
            onClick={() => setFiles([])}
          >
            Clear selection
          </button>
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <h2>Visual research archive</h2>

          <button className="secondary" onClick={refresh}>
            Refresh
          </button>
        </div>

        <div className="form-grid" style={{ marginBottom: 24 }}>
          <label>
            Filter model
            <select
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              <option value="all">All models</option>

              {models.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>

          <label>
            Sort samples
            <select
              value={sort}
              onChange={(e) => setSort(e.target.value)}
            >
              <option value="newest">Recently imported</option>
              <option value="step-asc">Earliest checkpoint</option>
              <option value="step-desc">Latest checkpoint</option>
            </select>
          </label>
        </div>

        {!visible.length ? (
          <div className="empty-state">
            <div className="empty-symbol">◇</div>
            <strong>No research samples</strong>
            <p>
              Import generated ScotGen images to document
              the model's visual progress.
            </p>
          </div>
        ) : (
          <div className="sample-grid">
            {visible.map((sample) => (
              <article className="sample-card" key={sample.id}>
                <img
                  src={sample.url}
                  alt={sample.name}
                  loading="lazy"
                  style={{ cursor: 'zoom-in' }}
                  onClick={() => setSelected(sample)}
                />

                <div>
                  <strong>{sample.model}</strong>

                  <span className="muted">
                    Step {sample.step.toLocaleString()}
                  </span>

                  <small>
                    {sample.width} × {sample.height}
                  </small>

                  <p>{sample.prompt || sample.name}</p>

                  <button
                    className="secondary"
                    onClick={() => setSelected(sample)}
                  >
                    Inspect sample
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      {selected && (
        <div
          className="sample-modal"
          onClick={() => setSelected(null)}
        >
          <section
            className="sample-modal-content panel"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="panel-heading">
              <h2>
                {selected.model} · Step{' '}
                {selected.step.toLocaleString()}
              </h2>

              <button
                className="secondary"
                onClick={() => setSelected(null)}
              >
                Close
              </button>
            </div>

            <img
              className="sample-full"
              src={selected.url}
              alt={selected.name}
            />

            <div className="detail-row">
              <span>Resolution</span>
              <strong>
                {selected.width} × {selected.height}
              </strong>
            </div>

            <div className="detail-row">
              <span>Source filename</span>
              <strong>{selected.name}</strong>
            </div>

            <div style={{ marginTop: 20 }}>
              <h2>Generation prompt</h2>
              <p>{selected.prompt || 'Not recorded'}</p>
            </div>

            <div className="actions">
              <button
                className="danger"
                onClick={() => remove(selected)}
              >
                Delete sample
              </button>
            </div>
          </section>
        </div>
      )}
    </>
  );
}
