"""
Cloudflare R2 storage for checkpoints (S3-compatible, through boto3).

Set these on the training machine (the dashboard does it for machines it starts):
    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY
    R2_BUCKET_DATA     bucket for checkpoints and other large files
    R2_PREFIX          folder inside the bucket (default: scotgen)

Without them nothing is uploaded and training behaves exactly as before.
Layout in the bucket:  <prefix>/runs/<run name>/checkpoints/step_0000025.pt
"""

import os
import queue
import threading
import time
from pathlib import Path


def r2_client():
    """A boto3 S3 client for R2, or None if R2 is not configured."""
    account = os.environ.get("R2_ACCOUNT_ID")
    key = os.environ.get("R2_ACCESS_KEY_ID")
    secret = os.environ.get("R2_SECRET_ACCESS_KEY")
    endpoint = os.environ.get("R2_ENDPOINT") or (
        f"https://{account}.r2.cloudflarestorage.com" if account else None
    )
    if not (endpoint and key and secret):
        return None
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=key,
                        aws_secret_access_key=secret, region_name="auto",
                        config=Config(max_pool_connections=128))       # room for many files, and many parts, at once


def transfer_config():
    """Big files in 64 MB parts, sixteen at a time: a checkpoint is several gigabytes."""
    from boto3.s3.transfer import TransferConfig
    return TransferConfig(multipart_threshold=64 * 1024 ** 2, multipart_chunksize=64 * 1024 ** 2,
                          max_concurrency=16, use_threads=True)


class CheckpointSync:
    """
    Copies checkpoints to R2 on a background thread, keeps the newest few
    there, and can fetch the latest one back onto a fresh machine.
    """

    def __init__(self, client, bucket, run_name, keep=3, prefix="scotgen", on_saved=None):
        self.client, self.bucket, self.keep = client, bucket, keep
        self.on_saved = on_saved                    # called with the step of each checkpoint safely stored
        self.on_progress = None                     # called with the bytes sent so far, as an upload moves
        self.sent = 0
        self.stored = set()                         # names of files storage has confirmed it holds
        self.problems = {}                          # name -> why its upload failed
        self.folder = f"{prefix.strip('/')}/runs/{run_name}/checkpoints/"
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @classmethod
    def from_env(cls, run_name, keep=3):
        client = r2_client()
        bucket = os.environ.get("R2_BUCKET_DATA")
        if client is None or not bucket:
            return None
        return cls(client, bucket, run_name, keep, os.environ.get("R2_PREFIX", "scotgen"))

    # ---- remote listing ----
    def _steps(self):
        """Rolling checkpoints in the bucket, oldest first."""
        keys = []
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.folder + "step_")
        for page in pages:
            keys += [item["Key"] for item in page.get("Contents", [])]
        return sorted(keys)

    # ---- upload ----
    def push(self, path, rolling=True):
        """Queue a file for upload. Rolling checkpoints are pruned to the newest `keep`."""
        self._queue.put((Path(path), rolling))

    def _loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, rolling = item
            # If saving has fallen behind, the newest checkpoint is the one worth sending.
            if rolling and any(later is not None and later[1] for later in list(self._queue.queue)):
                print(f"Skipped {path.name}: a newer checkpoint is already waiting", flush=True)
                continue
            try:
                started = time.time()
                def moved(count):                   # an upload that is moving says so; one that has hung says nothing
                    self.sent += count
                    if self.on_progress is not None:
                        try:
                            self.on_progress(self.sent)
                        except Exception:
                            pass
                try:
                    self.client.upload_file(str(path), self.bucket, self.folder + path.name,
                                            Config=transfer_config(), Callback=moved)
                except TypeError:                   # a stand-in client without transfer settings
                    self.client.upload_file(str(path), self.bucket, self.folder + path.name)
                if rolling:
                    for old in self._steps()[:-self.keep]:
                        self.client.delete_object(Bucket=self.bucket, Key=old)
                self.stored.add(path.name)
                self.problems.pop(path.name, None)
                print(f"Saved {path.name} to R2 ({time.time() - started:.0f}s)", flush=True)
                if rolling and self.on_saved is not None:
                    try:
                        self.on_saved(int(path.stem.split("_")[-1]))
                    except Exception:
                        pass                        # telling the lab is a courtesy
            except FileNotFoundError:
                pass            # a newer checkpoint replaced it before the upload started
            except Exception as error:      # storage problems must never stop training
                self.problems[path.name] = str(error)[:300]
                print(f"Could not save {path.name} to R2: {error}", flush=True)

    def close(self):
        """Wait for queued uploads to finish."""
        self._queue.put(None)
        self._thread.join()

    def ensure(self, path, tries=8, wait=time.sleep):
        """
        The LAST checkpoint must be in storage before the card is let go: once it is, the file on its disk is gone
        for good. Call after close(). If storage does not hold it, it is sent again, here and now, up to `tries`
        times with a wait between. Returns whether storage holds it. Rolling checkpoints along the way are a
        convenience and may be skipped; this one is the result of the run.
        """
        path = Path(path)
        for go in range(1, tries + 1):
            if path.name in self.stored:
                return True
            if not path.is_file():
                return False
            try:
                try:
                    self.client.upload_file(str(path), self.bucket, self.folder + path.name, Config=transfer_config())
                except TypeError:
                    self.client.upload_file(str(path), self.bucket, self.folder + path.name)
                self.stored.add(path.name)
                self.problems.pop(path.name, None)
                print(f"Saved {path.name} to R2 (the run's last checkpoint, on try {go})", flush=True)
                if self.on_saved is not None:
                    try:
                        self.on_saved(int(path.stem.split("_")[-1]))
                    except Exception:
                        pass
                return True
            except Exception as error:
                self.problems[path.name] = str(error)[:300]
                print(f"The run's last checkpoint could not be saved to R2 ({error}); trying again ({go} of {tries}).", flush=True)
                wait(min(120, 20 * go))
        return False

    # ---- restore ----
    def get(self, name, folder):
        """One named file of this run's own (not a numbered checkpoint), brought onto this machine. None if it is not there."""
        target = Path(folder) / name
        try:
            try:
                self.client.download_file(self.bucket, self.folder + name, str(target), Config=transfer_config())
            except TypeError:
                self.client.download_file(self.bucket, self.folder + name, str(target))
        except Exception:
            return None
        return target

    def fetch(self, run_name, step, folder):
        """One chosen checkpoint of another run, brought onto this machine. None if it is not in storage."""
        name = f"step_{int(step):07d}.safetensors"
        key = self.folder.rsplit("/runs/", 1)[0] + f"/runs/{run_name}/checkpoints/{name}"
        target = Path(folder) / f"from_{run_name}_{name}"
        try:
            try:
                self.client.download_file(self.bucket, key, str(target), Config=transfer_config())
            except TypeError:
                self.client.download_file(self.bucket, key, str(target))
        except Exception as error:
            print(f"Could not fetch {key}: {error}", flush=True)
            return None
        return target

    def restore_latest(self, folder):
        """Download the newest checkpoint into `folder`. Returns its path, or None."""
        steps = self._steps()
        if not steps:
            return None
        target = Path(folder) / steps[-1].rsplit("/", 1)[-1]
        temporary = Path(str(target) + ".download")
        print(f"Fetching {target.name} from R2...", flush=True)
        try:
            self.client.download_file(self.bucket, steps[-1], str(temporary), Config=transfer_config())
        except TypeError:
            self.client.download_file(self.bucket, steps[-1], str(temporary))
        os.replace(temporary, target)
        return target
