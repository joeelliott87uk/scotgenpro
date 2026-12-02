
import React, { useEffect, useState } from 'react';

import {
  getHealth,
  getModels,
  getDatasets,
  getTrainingStatus,
  getTrainingMetrics,
  type ModelConfig,
  type Dataset as DatasetRecord,
  type TrainingStatus,
  type TrainingMetric,
} from './api';

import Training from './Training';
import LossChart from './LossChart';
import Diary from './Diary';
import Inference from './Inference';

type Page = 'Overview' | 'Dataset' | 'Training' | 'Training diary' | 'Inference';

const pages: Page[] = [
  'Overview',
  'Dataset',
  'Training',
  'Training diary',
  'Inference',
];

function App() {
  const [page, setPage] = useState<Page>('Overview');
  const [online, setOnline] = useState(false);

  useEffect(() => {
    const check = () => {
      getHealth()
        .then(() => setOnline(true))
        .catch(() => setOnline(false));
    };

    check();

    const interval = setInterval(check, 10000);

    return () => clearInterval(interval);
  }, []);

  return (
    <div className="application">
      <header className="topbar">
        <div className="brand">
          ScotGen<span> Pro</span>
        </div>

        <div className="header-right">
          <span className="edition">Research workspace</span>

          <span className="connection">
            <span className={`status-dot ${online ? 'online' : ''}`} />
            {online ? 'Backend connected' : 'Backend offline'}
          </span>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-label">WORKSPACE</div>

          <nav>
            {pages.map((item) => (
              <button
                key={item}
                className={`nav-item ${page === item ? 'active' : ''}`}
                onClick={() => setPage(item)}
              >
                {item}
              </button>
            ))}
          </nav>

          <div className="sidebar-footer">
            <strong>ScotGen Pro</strong>
            <span>Experimental image model</span>
            <span>Research edition Â· v0.1</span>
          </div>
        </aside>

        <main className="content">
          <div hidden={page !== 'Overview'}>
            <Overview />
          </div>

          <div hidden={page !== 'Dataset'}>
            <Dataset />
          </div>

          <div hidden={page !== 'Training'}>
            <Training />
          </div>

          <div hidden={page !== 'Training diary'}>
            <Diary />
          </div>
          <div hidden={page !== 'Inference'}>
            <Inference />
          </div>
        </main>
      </div>
    </div>
  );
}

function PageHeading({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="page-heading">
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  );
}

function Metric({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <div className="metric panel">
      <span className="muted">{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}

function EmptyState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="empty-state">
      <div className="empty-symbol">â—‡</div>
      <strong>{title}</strong>
      <p>{description}</p>
    </div>
  );
}

function formatParameters(value: number) {
  return value >= 1_000_000_000
    ? `${(value / 1_000_000_000).toFixed(1)}B`
    : `${Math.round(value / 1_000_000)}M`;
}

function Overview() {
  const [models, setModels] = useState<ModelConfig[]>([]);
  const [selectedModel, setSelectedModel] = useState('scotgen_l');
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [metrics, setMetrics] = useState<TrainingMetric[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    getModels()
      .then((result) => {
        setModels(result);

        if (
          result.length &&
          !result.some((m) => m.id === 'scotgen_l')
        ) {
          setSelectedModel(result[0].id);
        }
      })
      .catch(() =>
        setError('Unable to load model configurations.')
      );

    async function refresh() {
      try {
        const [nextStatus, nextMetrics] = await Promise.all([
          getTrainingStatus(),
          getTrainingMetrics(),
        ]);

        setStatus(nextStatus);
        setMetrics(nextMetrics);
      } catch {
        setStatus(null);
      }
    }

    refresh();

    const interval = setInterval(refresh, 5000);

    return () => clearInterval(interval);
  }, []);

  const model = models.find(
    (m) => m.id === selectedModel
  );

  const config = model?.config;

  return (
    <>
      <PageHeading
        title="Model overview"
        description="Architecture, training performance and research progress."
      />

      {error && <p className="warning">{error}</p>}

      <section className="panel">
        <div className="panel-heading">
          <h2>Model configuration</h2>

          <select
            style={{ maxWidth: 220 }}
            value={selectedModel}
            onChange={(e) =>
              setSelectedModel(e.target.value)
            }
          >
            {models.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
        </div>

        <div className="metrics-grid">
          <Metric
            label="Architecture"
            value={model?.architecture ?? 'â€”'}
            detail="Hybrid transformer"
          />

          <Metric
            label="Parameters"
            value={
              model
                ? formatParameters(model.estimated_parameters)
                : 'â€”'
            }
            detail="Estimated model capacity"
          />

          <Metric
            label="Hidden size"
            value={
              config?.hidden_size?.toLocaleString() ?? 'â€”'
            }
            detail="Transformer dimension"
          />

          <Metric
            label="Attention heads"
            value={`${config?.num_heads ?? 'â€”'}`}
            detail="Multi-head attention"
          />
        </div>
      </section>

      <div className="overview-grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>Training performance</h2>

            <span className="tag">
              {status?.status ?? 'Unavailable'}
            </span>
          </div>

          <div
            className="metrics-grid"
            style={{
              gridTemplateColumns:
                'repeat(2, minmax(0, 1fr))',
            }}
          >
            <Metric
              label="Current step"
              value={status?.step?.toLocaleString() ?? 'â€”'}
              detail="Latest training session"
            />

            <Metric
              label="Flow loss"
              value={status?.loss?.toFixed(4) ?? 'â€”'}
              detail="Latest training session"
            />
          </div>

          <LossChart metrics={metrics} />
        </section>

        <section className="panel">
          <h2>Model architecture</h2>

          <div className="architecture">
            <div className="architecture-inputs">
              <div>Image latents</div>
              <div>Text conditioning</div>
            </div>

            <div className="arrow">â†“</div>

            <div className="architecture-block">
              {config?.depth_dual ?? 'â€”'} dual-stream blocks
            </div>

            <div className="arrow">â†“</div>

            <div className="architecture-block">
              {config?.depth_single ?? 'â€”'} single-stream blocks
            </div>

            <div className="arrow">â†“</div>

            <div className="architecture-block">
              Latent prediction
            </div>
          </div>

          <div className="detail-row">
            <span>Total transformer blocks</span>

            <strong>
              {config
                ? config.depth_dual + config.depth_single
                : 'â€”'}
            </strong>
          </div>

          <div className="detail-row">
            <span>RoPE dimensions</span>

            <strong>
              {config?.rope_axes?.join(' / ') ??
                'Model defaults'}
            </strong>
          </div>

          <div className="detail-row">
            <span>Time axis</span>

            <strong>
              {config?.time_axis === undefined
                ? 'Model defaults'
                : config.time_axis
                  ? 'Enabled'
                  : 'Disabled'}
            </strong>
          </div>
        </section>
      </div>

      <section className="panel">
        <h2>Model capabilities</h2>

        <div className="capabilities">
          {[
            'Flow matching',
            'Rotary positional embeddings',
            'Adaptive layer normalisation',
            'Multi-resolution training',
            'REPA feature alignment',
            'Progressive model expansion',
            'EMA weights',
            'Checkpoint recovery',
          ].map((feature) => (
            <span className="feature" key={feature}>
              {feature}
            </span>
          ))}
        </div>
      </section>

      <RecentSamples />
    </>
  );
}

interface ResearchSample {
  id: string;
  name: string;
  model: string;
  step: number;
  url: string;
}

function RecentSamples() {
  const [samples, setSamples] = useState<ResearchSample[]>([]);
  const [error, setError] = useState(false);

  useEffect(() => {
    async function refresh() {
      try {
        const response = await fetch('/api/diary');

        if (!response.ok) {
          throw new Error('Unable to load samples');
        }

        const result: ResearchSample[] = await response.json();

        setSamples(result.slice(0, 6));
        setError(false);
      } catch {
        setError(true);
      }
    }

    refresh();

    const interval = setInterval(refresh, 10000);

    return () => clearInterval(interval);
  }, []);

  return (
    <section className="panel">
      <h2>Recent research samples</h2>

      {error ? (
        <p className="warning">
          Unable to load the training diary.
        </p>
      ) : samples.length === 0 ? (
        <EmptyState
          title="No research samples"
          description="Import generated images into the training diary to display them here."
        />
      ) : (
        <div className="sample-grid">
          {samples.map((sample) => (
            <article
              className="sample-card"
              key={sample.id}
            >
              <img
                src={sample.url}
                alt={sample.name}
                loading="lazy"
              />

              <div>
                <strong>{sample.model}</strong>

                <small>
                  Step {sample.step.toLocaleString()}
                </small>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

function Dataset() {
  const [files, setFiles] = useState<File[]>([]);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [error, setError] = useState('');

  function refresh() {
    getDatasets()
      .then((result) => {
        setDatasets(result);
        setError('');
      })
      .catch(() =>
        setError('Unable to load prepared datasets.')
      );
  }

  useEffect(() => {
    refresh();
  }, []);

  const images = files.filter((file) =>
    /\.(png|jpe?g|webp)$/i.test(file.name)
  );

  const captions = files.filter((file) =>
    /\.txt$/i.test(file.name)
  );

  const captionMap = new Map(
    captions.map((file) => [
      file.name.replace(/\.txt$/i, ''),
      file,
    ])
  );

  const paired = images.filter((file) =>
    captionMap.has(file.name.replace(/\.[^.]+$/, ''))
  );

  return (
    <>
      <PageHeading
        title="Dataset"
        description="Inspect source images and manage prepared training datasets."
      />

      <div className="metrics-grid">
        <Metric
          label="Images"
          value={`${images.length}`}
          detail="Selected images"
        />

        <Metric
          label="Captions"
          value={`${captions.length}`}
          detail="Selected text files"
        />

        <Metric
          label="Matched pairs"
          value={`${paired.length}`}
          detail="Matching filenames"
        />

        <Metric
          label="Missing captions"
          value={`${images.length - paired.length}`}
          detail="Requires attention"
        />
      </div>

      <section className="panel">
        <div className="panel-heading">
          <h2>Prepared datasets</h2>

          <button
            className="secondary"
            onClick={refresh}
          >
            Refresh
          </button>
        </div>

        {error && <p className="warning">{error}</p>}

        {datasets.length === 0 ? (
          <EmptyState
            title="No prepared datasets"
            description="Place a prepared dataset directory inside storage/datasets."
          />
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Manifest</th>
                  <th>Location</th>
                </tr>
              </thead>

              <tbody>
                {datasets.map((dataset) => (
                  <tr key={dataset.path}>
                    <td>{dataset.name}</td>

                    <td>
                      <span
                        className={
                          dataset.manifest_present
                            ? 'good'
                            : 'warning'
                        }
                      >
                        {dataset.manifest_present
                          ? 'Present'
                          : 'Missing'}
                      </span>
                    </td>

                    <td>{dataset.path}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel">
        <h2>Inspect source files</h2>

        <label className="upload-area">
          <span className="empty-symbol">ï¼‹</span>

          <strong>Select image and caption files</strong>

          <p>JPEG, PNG, WebP and TXT</p>

          <input
            type="file"
            multiple
            accept=".jpg,.jpeg,.png,.webp,.txt"
            onChange={(e) =>
              setFiles(Array.from(e.target.files || []))
            }
          />
        </label>

        <p className="helper">
          This inspection runs locally in your browser.
          Selected files are not uploaded or encoded.
        </p>
      </section>

      <section className="panel">
        <h2>Dataset inspection</h2>

        {images.length === 0 ? (
          <EmptyState
            title="No images selected"
            description="Select your source files to inspect caption pairing."
          />
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Image</th>
                  <th>Size</th>
                  <th>Caption</th>
                </tr>
              </thead>

              <tbody>
                {images.map((file, index) => {
                  const matched = captionMap.has(
                    file.name.replace(/\.[^.]+$/, '')
                  );

                  return (
                    <tr key={`${file.name}-${index}`}>
                      <td>{file.name}</td>

                      <td>
                        {(file.size / 1024).toFixed(1)} KB
                      </td>

                      <td>
                        <span
                          className={
                            matched ? 'good' : 'warning'
                          }
                        >
                          {matched ? 'Matched' : 'Missing'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

export default App;

