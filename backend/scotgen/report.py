"""
Sends training metrics to the lab API, if one is configured.

Set two environment variables on the training machine:
    LAB_API_URL    e.g. https://lab.example.com
    LAB_API_TOKEN  the token from the server's lab/.env

Without them this does nothing. Sending happens on a background thread and
never stops or slows training: if the server is unreachable, records wait in
memory and are retried, and the local metrics.jsonl stays the source of truth.
"""

import json
import math
import os
import queue
import threading
import urllib.error
import urllib.request


def clean(value):
    """JSON has no NaN or infinity: send them as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def patiently(call, waits=(5, 15, 30, 60), sleep=None):
    """
    Make a call to the lab, trying again if the lab is briefly away.

    The lab restarts whenever it is updated, which takes under a minute and answers
    502 meanwhile. A machine that is paid by the hour should wait that out, not count
    a photo as failed or lose a set of pictures. Refusals that would be the same on a
    second try (a 4xx answer) are raised at once.
    """
    import time
    sleep = sleep or time.sleep
    for wait in (*waits, None):
        try:
            return call()
        except urllib.error.HTTPError as error:
            if error.code not in (502, 503, 504) or wait is None:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if wait is None:
                raise
        sleep(wait)


class Reporter:
    batch_size = 50
    max_waiting = 20000

    def __init__(self, url=None, token=None, timeout=10):
        self.url = (url or "").rstrip("/")
        self.token = token or ""
        self.timeout = timeout
        self.run_id = None
        self._queue = queue.Queue()
        self._waiting = []
        self._stop = threading.Event()
        self._thread = None
        self._progress = None           # the newest (phase, value) to tell the lab, and the last one told
        self._told = None

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("LAB_API_URL"), os.environ.get("LAB_API_TOKEN"))

    @property
    def enabled(self):
        return bool(self.url and self.token)

    def _call(self, method, path, body):
        request = urllib.request.Request(
            self.url + path, method=method,
            data=json.dumps(clean(body)).encode(),
            headers={"Authorization": f"Bearer {self.token}",
                     "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read() or b"null")

    def start_run(self, name, **details):
        """Registers (or resumes) the run. Returns True if reporting is live."""
        if not self.enabled:
            return False
        try:
            # The lab restarts when it is updated; a run that began in that minute still gets registered.
            self.run_id = patiently(lambda: self._call("POST", "/runs", {"name": name, **details}))["id"]
        except (urllib.error.URLError, OSError, KeyError, ValueError) as error:
            print(f"Lab API not reachable ({error}); training continues without it.", flush=True)
            return False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"Reporting to {self.url} as run {self.run_id} ('{name}')", flush=True)
        return True

    def progress(self, phase, value=None):
        """
        Say what the job is doing and how far that has got: "saving" with bytes sent, "drawing" with pictures drawn.
        A machine that still answers is not the same as a job that still moves; this is how the lab tells them apart
        in the stretches where no training step is reported. It costs nothing here: the newest is kept and sent by the
        reporting thread, so nothing in training ever waits on it.
        """
        self._progress = (str(phase), value)

    def _tell_progress(self):
        now = self._progress
        if now is None or now == self._told or self.run_id is None:
            return
        try:
            self._call("POST", f"/runs/{self.run_id}/progress", {"phase": now[0], "value": now[1]})
            self._told = now
        except (urllib.error.URLError, OSError, ValueError):
            pass                                    # told next time round

    def log(self, record):
        if self.run_id is not None:
            self._queue.put(record)

    def _drain(self):
        while len(self._waiting) < self.max_waiting:
            try:
                self._waiting.append(self._queue.get_nowait())
            except queue.Empty:
                break

    def _send(self):
        """Sends what is waiting, oldest first. Returns False if the server refused."""
        self._drain()
        while self._waiting:
            batch = self._waiting[:self.batch_size]
            try:
                self._call("POST", f"/runs/{self.run_id}/metrics", batch)
            except (urllib.error.URLError, OSError, ValueError):
                return False
            del self._waiting[:len(batch)]
            self._drain()
        return True

    def _loop(self):
        while not self._stop.is_set():
            self._send()
            self._tell_progress()
            self._stop.wait(2.0)

    def close(self, status="stopped"):
        """Flushes what is left and records how the session ended."""
        if self.run_id is None:
            return
        self._stop.set()
        self._thread.join(timeout=self.timeout + 5)
        try:
            self._send()
            self._call("PATCH", f"/runs/{self.run_id}", {"status": status})
        except (urllib.error.URLError, OSError, ValueError):
            pass
