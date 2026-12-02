
async function request<T>(
  path: string,
  options?: RequestInit
): Promise<T> {
  const response = await fetch(`/api${path}`, options);

  if (!response.ok) {
    const error = await response.json().catch(() => null);

    throw new Error(
      typeof error?.detail === 'string'
        ? error.detail
        : `API request failed: ${response.status}`
    );
  }

  return response.json();
}

export interface ModelConfig {
  id: string;
  name: string;
  architecture: string;
  estimated_parameters: number;
  config: {
    hidden_size: number;
    num_heads: number;
    depth_dual: number;
    depth_single: number;
    rope_axes?: number[];
    time_axis?: boolean;
  };
}

export interface HardwareProfile {
  id: string;
  config: Record<string, unknown>;
}

export interface Dataset {
  name: string;
  path: string;
  manifest_present: boolean;
}

export interface TrainingConfig {
  model: string;
  device: string;
  dataset: string;
  steps: number;
  learningRate: number;
  accumulation: number;
  precision: string;
  optimizer: string;
}

export interface TrainingStatus {
  status: string;
  controller_connected: boolean;
  execution_enabled: boolean;
  run_id: string | null;
  step: number | null;
  loss: number | null;
  validation_loss: number | null;
  step_duration: number | null;
  checkpoint: string | null;
}

export interface TrainingMetric {
  step: number;
  flow_loss: number;
  val_loss?: number;
  step_s?: number;
}

export interface TrainingRun {
  id: string;
  model: string;
  steps: number;
  dataset: string;
  checkpoint_available: boolean;
  created: number;
}

export function getHealth() {
  return request<{ status: string }>('/health');
}

export function getModels() {
  return request<ModelConfig[]>('/models');
}

export function getModel(id: string) {
  return request<ModelConfig>(`/models/${id}`);
}

export function getHardwareProfiles() {
  return request<HardwareProfile[]>('/hardware/profiles');
}

export function getDatasets() {
  return request<Dataset[]>('/datasets');
}

export function getTrainingStatus() {
  return request<TrainingStatus>('/training/status');
}

export function getTrainingMetrics() {
  return request<TrainingMetric[]>('/training/metrics');
}

export function getTrainingLogs() {
  return request<string[]>('/training/logs');
}

export function getTrainingRuns() {
  return request<TrainingRun[]>('/training/runs');
}

export function startTraining(config: TrainingConfig) {
  return request<TrainingStatus>('/training/start', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(config),
  });
}

export function stopTraining() {
  return request<{ status: string; run_id: string }>(
    '/training/stop',
    { method: 'POST' }
  );
}

export function resumeTraining(runId: string) {
  return request<TrainingStatus>(
    `/training/resume/${encodeURIComponent(runId)}`,
    { method: 'POST' }
  );
}
