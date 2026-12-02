"""One verified model cache for every studio worker; no GPU is needed here.

``python -m scotgen.model_cache warm Qwen/…`` can populate an already mounted
volume on a CPU host. It never provisions a machine or saves an access token.
Normal workers use the same preparation, then give their loader the exact local
snapshot. A directory or an environment variable is not a cache-hit receipt.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import platform
import shutil
import subprocess
import sys
import tempfile
import time


RECEIPT_FILE = "/workspace/lab/model-cache.json"
MAX_RECEIPT = 4096
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}(?:/[A-Za-z0-9][A-Za-z0-9_.-]{0,99})?$")
COMMIT = re.compile(r"^[a-fA-F0-9]{40,64}$")
ALIASES = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
           "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE")


class CacheError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def truth(value):
    return str(value or "").lower() in ("1", "true", "yes")


def safe_code(value, limit=80):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value or ""))[:limit] or None


def remaining_seconds(default=900):
    """The launch's remaining allowance, when the bootstrap supplied one."""
    try:
        deadline = float(os.environ.get("LUVIO_MODEL_CACHE_DEADLINE") or "0")
        left = deadline - time.time() if deadline else float(default)
    except (ValueError, OverflowError):
        raise CacheError("cache_deadline_invalid") from None
    if not 0 < left < float("inf"):
        raise CacheError("cache_prepare_timeout")
    return min(7200.0, left)


def mounted(path, mountinfo=None):
    """Require a distinct, real mount; a same-named overlay directory fails."""
    wanted = str(Path(path).resolve())
    try:
        text = mountinfo if mountinfo is not None else Path("/proc/self/mountinfo").read_text()
        for line in text.splitlines():
            before, after = line.split(" - ", 1)
            fields, device = before.split(), after.split()
            point = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields[4])
            if point == wanted and point != "/":
                filesystem = device[0]
                valid = filesystem not in ("overlay", "tmpfs", "ramfs", "rootfs", "proc", "sysfs", "devtmpfs")
                return {"mount_verified": valid, "filesystem": safe_code(filesystem, 40)}
    except (OSError, ValueError, IndexError):
        pass
    return {"mount_verified": False, "filesystem": None}


@contextmanager
def locked(path, seconds=600):
    """Kernel-backed locks work across processes; unsupported locks fail closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    until = time.monotonic() + seconds
    with path.open("a+") as handle:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise CacheError("cache_lock_timeout") from None
                time.sleep(min(0.1, max(0.001, until - time.monotonic())))
            except OSError:
                raise CacheError("cache_lock_unsupported") from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".cache-receipt-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_receipt(path=None):
    path = Path(path or os.environ.get("LUVIO_CACHE_RECEIPT_FILE", RECEIPT_FILE))
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_RECEIPT + 1)
        result = json.loads(raw) if len(raw) <= MAX_RECEIPT else None
        return result if isinstance(result, dict) and result.get("version") == 1 else None
    except (OSError, ValueError):
        return None


def record(environment=None, model=None, **fields):
    """A small, path-free receipt for machine heartbeats and diagnostic reports."""
    path = Path(os.environ.get("LUVIO_CACHE_RECEIPT_FILE", RECEIPT_FILE))
    with locked(path.with_suffix(".lock"), seconds=5):
        result = read_receipt(path) or {"version": 1, "models": []}
        if environment:
            result.update(environment)
        result.update(fields)
        if model:
            prior = next((row for row in result.get("models", []) if row.get("model") == model["model"]
                          and row.get("revision") == model.get("revision")), None)
            if prior:
                model = {**model, "snapshot_hit_before": prior.get("snapshot_hit_before"),
                    "files_missing_before": prior.get("files_missing_before"),
                    "fetch_requested": bool(prior.get("fetch_requested") or model.get("fetch_requested")),
                    "seconds": round(prior.get("seconds", 0) + model.get("seconds", 0), 3)}
            result["models"] = [row for row in result.get("models", []) if row.get("model") != model["model"]][-5:] + [model]
        result["observed_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        while len(json.dumps(result).encode()) > MAX_RECEIPT and len(result.get("models", [])) > 1:
            result["models"].pop(0)
        if len(json.dumps(result).encode()) > MAX_RECEIPT:
            raise CacheError("cache_receipt_too_large")
        atomic_json(path, result)
    return result


def environment(environ=None, *, mountinfo=None, create=True):
    """Resolve aliases before HF imports, and keep credential files off the volume."""
    source = dict(os.environ if environ is None else environ)
    root = Path(source.get("LUVIO_MODEL_CACHE_PATH") or "/models").absolute()
    required = truth(source.get("LUVIO_MODEL_CACHE_REQUIRED"))
    mode = source.get("LUVIO_MODEL_CACHE_MODE") or ("cached" if required else "auto")
    if mode not in ("cached", "download_fallback", "auto"):
        raise CacheError("cache_mode_invalid")
    mount = mounted(root, mountinfo)
    fallback = re.sub(r"[^a-z0-9_]", "_", str(source.get("LUVIO_MODEL_CACHE_FALLBACK_REASON") or "").lower())[:80] or None
    if mode == "cached" and not mount["mount_verified"]:
        # Only the server knows whether every compatible cached GPU route has
        # been tried. A broken accepted mount cannot silently authorize a large
        # local download on this card, even with an obsolete fallback flag.
        receipt = {"version": 1, "required": required, "mode": mode, "fallback_reason": None,
            **mount, "writable": False, "provider_type_declared": safe_code(source.get("LUVIO_MODEL_CACHE_TYPE"), 40),
            "environment_reused": None, "error_code": "cache_mount_missing", "models": []}
        if create:
            record(receipt)
        raise CacheError("cache_mount_missing")
    persistent = mode != "download_fallback" and mount["mount_verified"]
    home = root / "hf" if persistent else Path(source.get("LUVIO_LOCAL_MODEL_CACHE") or
        (source.get("HF_HOME") if mode == "auto" and source.get("HF_HOME") != str(root / "hf") else "") or "/workspace/hf")
    # Every alias points to the same hub; inherited container defaults cannot
    # quietly put tokenizer/model files on another disk.
    hub = home / "hub"
    if persistent and any(not path.resolve().is_relative_to(root.resolve()) for path in
                          (home, hub, home / "xet", home / "assets", root / "uv", root / "pip", root / "torch")):
        raise CacheError("cache_path_leaves_mount")
    values = {"HF_HOME": str(home), **{name: str(hub) for name in ALIASES},
        "HF_XET_CACHE": str(home / "xet"), "HF_ASSETS_CACHE": str(home / "assets"),
        "HF_TOKEN_PATH": str(Path(source.get("LUVIO_HF_TOKEN_PATH") or "/workspace/hf-auth/token")),
        "UV_CACHE_DIR": str(home.parent / "uv"), "PIP_CACHE_DIR": str(home.parent / "pip"),
        "TORCH_HOME": str(home.parent / "torch"), "LUVIO_MODEL_CACHE_MODE": "cached" if persistent else "download_fallback",
        "LUVIO_MODEL_CACHE_REQUIRED": "1" if required and persistent else "0",
        "LUVIO_LOCAL_MODEL_CACHE": str(home) if not persistent else source.get("LUVIO_LOCAL_MODEL_CACHE", "/workspace/hf"),
        "LUVIO_MODEL_CACHE_FALLBACK_REASON": fallback or ("no_persistent_mount" if not persistent else "")}
    if persistent and Path(values["HF_TOKEN_PATH"]).resolve().is_relative_to(root.resolve()):
        values["HF_TOKEN_PATH"] = "/workspace/hf-auth/token"
    writable = False
    if create:
        try:
            for path in (home, hub, home / "xet", home / "assets", Path(values["HF_TOKEN_PATH"]).parent):
                path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=home) as probe:
                probe.write(b"model-cache-write-check")
                probe.flush()
            writable = True
        except OSError:
            raise CacheError("cache_not_writable") from None
    receipt = {"version": 1, "required": required, "mode": values["LUVIO_MODEL_CACHE_MODE"],
        "fallback_reason": values["LUVIO_MODEL_CACHE_FALLBACK_REASON"] or None,
        "mount_verified": bool(persistent), "filesystem": mount["filesystem"] if persistent else None,
        "writable": writable, "provider_type_declared": safe_code(source.get("LUVIO_MODEL_CACHE_TYPE"), 40),
        "error_code": None}
    return values, receipt


def configure():
    values, receipt = environment()
    os.environ.update(values)
    record(receipt)
    return receipt


def filename(value):
    name = str(value)
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise CacheError("cache_manifest_path_invalid")
    return name


def inference_files(siblings):
    files = {}
    for item in siblings:
        name = filename(item.rfilename if hasattr(item, "rfilename") else item["rfilename"])
        size = item.size if hasattr(item, "size") else item.get("size")
        if isinstance(size, int) and size >= 0:
            files[name] = size
    safe = [name for name in files if name.endswith(".safetensors")]
    weights = safe or [name for name in files if name.endswith(".bin") and ("pytorch_model" in name or name == "model.bin")]
    extensions = (".json", ".txt", ".model", ".tiktoken", ".jinja", ".jinja2", ".py", ".yaml", ".yml")
    selected = {name: size for name, size in files.items() if (name in weights or name.endswith(extensions))
                and not (safe and name.endswith("pytorch_model.bin.index.json"))}
    has_tokenizer = any(name in selected for name in ("tokenizer.json", "tokenizer.model", "vocab.txt")) or all(name in selected for name in ("vocab.json", "merges.txt"))
    if not weights or "config.json" not in selected or not has_tokenizer or len(selected) > 5000:
        raise CacheError("cache_inference_manifest_incomplete")
    return selected


def verify_snapshot(snapshot, files):
    snapshot = Path(snapshot)
    # The files must stay inside the hub cache. They used to be required to sit inside the model's own folder, but the
    # Hub client now keeps large files in one blob store for the whole cache (hub/blobs/ab/abcd...), outside that
    # folder: every big file of a freshly downloaded model was refused though its size was right.
    repository = snapshot.parent.parent.parent.resolve()
    missing, present, total = [], 0, 0
    for name, size in files.items():
        try:
            path = snapshot / filename(name)
            resolved = path.resolve(strict=True)
            valid = resolved.is_relative_to(repository) and resolved.is_file() and resolved.stat().st_size == size
        except (OSError, RuntimeError):
            valid = False
        if valid:
            present += 1
            total += size
        else:
            missing.append(name)
    if not missing:
        for name in files:
            if name.endswith((".safetensors.index.json", "pytorch_model.bin.index.json")):
                try:
                    with (snapshot / name).open("rb") as stream:
                        raw = stream.read(8_000_001)
                    index = json.loads(raw) if len(raw) <= 8_000_000 else {}
                    shards = index.get("weight_map")
                    if not isinstance(shards, dict) or not shards or any(filename(shard) not in files for shard in shards.values()):
                        missing.append(name)
                except (OSError, ValueError, TypeError):
                    missing.append(name)
    return {"complete": not missing, "missing": missing, "files_verified": present, "bytes_verified": total}


def _prepare(model, revision="main", *, api=None, download=None, offline=False, allow_download=True, timeout=None):
    """Verify local files, fetch only missing snapshot entries, and pin the loader."""
    started = time.monotonic()
    allowance = remaining_seconds(3600)
    if timeout is not None:
        try:
            supplied = float(timeout)
        except (TypeError, ValueError, OverflowError):
            raise CacheError("cache_deadline_invalid") from None
        if not 0 < supplied < float("inf"):
            raise CacheError("cache_deadline_invalid")
        allowance = min(allowance, supplied)
    configure()
    if not REPO.fullmatch(model) or len(model) > 180:
        raise CacheError("cache_model_id_invalid")
    if not revision or len(revision) > 200 or any(part == ".." for part in PurePosixPath(revision).parts):
        raise CacheError("cache_revision_invalid")
    home, hub = Path(os.environ["HF_HOME"]), Path(os.environ["HF_HUB_CACHE"])
    key = hashlib.sha256((model + "\0" + revision).encode()).hexdigest()
    manifest_file = home / "luvio" / "manifests" / (key + ".json")
    manifest, metadata_source = None, "none"
    if not offline:
        try:
            if api is None:
                from huggingface_hub import HfApi
                api = HfApi()
            info = api.model_info(model, revision=revision, files_metadata=True, timeout=30)
            if not COMMIT.fullmatch(info.sha or ""):
                raise CacheError("cache_revision_unresolved")
            manifest = {"model": model, "requested_revision": revision, "revision": info.sha,
                        "files": inference_files(info.siblings)}
            metadata_source = "hub"
        except CacheError:
            raise
        except Exception:
            # A complete saved snapshot can be used offline, but the receipt
            # explicitly does not claim it resolved the current remote branch.
            manifest = None
    if manifest is None:
        try:
            with manifest_file.open("rb") as stream:
                raw = stream.read(1_000_001)
            saved = json.loads(raw) if len(raw) <= 1_000_000 else {}
            if (saved.get("model") != model or saved.get("requested_revision") != revision or
                    not COMMIT.fullmatch(saved.get("revision") or "") or not isinstance(saved.get("files"), dict)):
                raise ValueError()
            manifest, metadata_source = saved, "saved_manifest"
        except (OSError, ValueError):
            raise CacheError("cache_metadata_unavailable") from None
    snapshot = hub / ("models--" + model.replace("/", "--")) / "snapshots" / manifest["revision"]
    if not snapshot.resolve().is_relative_to(hub.resolve()):
        raise CacheError("cache_snapshot_location_mismatch")
    files = manifest["files"]
    if not files or any(not isinstance(size, int) or size < 0 for size in files.values()):
        raise CacheError("cache_manifest_invalid")
    if inference_files([{"rfilename": name, "size": size} for name, size in files.items()]) != files:
        raise CacheError("cache_manifest_invalid")
    left = allowance - (time.monotonic() - started)
    if left <= 0:
        raise CacheError("cache_prepare_timeout")
    with locked(home / "luvio" / "locks" / (hashlib.sha256(model.encode()).hexdigest() + ".lock"), seconds=left):
        if time.monotonic() - started >= allowance:
            raise CacheError("cache_prepare_timeout")
        before = verify_snapshot(snapshot, files)
        requested = False
        if not before["complete"]:
            if offline or not allow_download or metadata_source != "hub":
                raise CacheError("cache_snapshot_incomplete")
            requested = True
            if download is None:
                from huggingface_hub import snapshot_download
                download = snapshot_download
            # A normal interrupted Hub download resumes its .incomplete file.
            # A final file with the wrong size must be fetched explicitly;
            # otherwise the Hub client can treat its mere existence as a hit.
            absent = [name for name in before["missing"] if not (snapshot / name).is_file()]
            invalid = [name for name in before["missing"] if name not in absent]
            for names, force in ((absent, False), (invalid, True)):
                if not names:
                    continue
                try:
                    downloaded = download(repo_id=model, revision=manifest["revision"], cache_dir=str(hub),
                        allow_patterns=names, max_workers=4, force_download=force, token=os.environ.get("HF_TOKEN") or None)
                except Exception:
                    raise CacheError("cache_snapshot_download_failed") from None
                if Path(downloaded).resolve() != snapshot.resolve():
                    raise CacheError("cache_snapshot_location_mismatch")
        after = verify_snapshot(snapshot, files)
        if not after["complete"]:
            # Say which files and why (names and sizes only), so the card's log shows the cause and not just the code.
            for name in after["missing"][:20]:
                path = snapshot / name
                try:
                    found = f"{path.resolve(strict=True).stat().st_size} bytes at {path.resolve()}"
                except (OSError, RuntimeError) as problem:
                    found = f"not readable ({type(problem).__name__})"
                print(f"model cache: {model} {name}: expected {files[name]} bytes, found {found}", file=sys.stderr, flush=True)
            raise CacheError("cache_snapshot_verification_failed")
        atomic_json(manifest_file, manifest)
        result = {"model": model, "revision": manifest["revision"], "snapshot_hit_before": before["complete"],
            "snapshot_complete": True, "files_verified": after["files_verified"], "bytes_verified": after["bytes_verified"],
            "files_missing_before": len(before["missing"]), "fetch_requested": requested, "metadata_source": metadata_source,
            "verification": "sizes_and_shards", "seconds": round(time.monotonic() - started, 3)}
        record(model=result, error_code=None)
        return str(snapshot), result


def prepare(model, revision="main", **options):
    try:
        return _prepare(model, revision, **options)
    except (CacheError, OSError) as error:
        code = getattr(error, "code", None) or "cache_io_failed"
        try:
            record(error_code=code)
        except Exception:
            pass
        if isinstance(error, CacheError):
            raise
        raise CacheError(code) from None


def loader_snapshot(model, seconds=900):
    """Use vLLM's existing HF client; the worker parent needs no heavy imports."""
    if Path(model).is_dir():
        return str(Path(model).resolve())
    executable = os.environ.get("VLLM_PYTHON", sys.executable)
    try:
        result = subprocess.run([executable, "-m", "scotgen.model_cache", "prepare", model, "--timeout", str(max(1, seconds))],
            capture_output=True, text=True, timeout=max(1, seconds), check=False)
    except subprocess.TimeoutExpired:
        record(error_code="cache_prepare_timeout")
        raise CacheError("cache_prepare_timeout") from None
    try:
        value = json.loads(result.stdout)
    except ValueError:
        value = {}
    if result.returncode or not value.get("snapshot"):
        raise CacheError(safe_code(value.get("error_code")) or "cache_prepare_failed")
    receipt = read_receipt()
    if receipt:
        print("MODEL_CACHE " + json.dumps(receipt, separators=(",", ":")), flush=True)
    return value["snapshot"]


# vLLM 0.32 is the last release with CUDA 12 wheels. Resolve its CUDA wheel and
# PyTorch together: backend=auto can otherwise combine a CUDA 13 vLLM with CUDA 12 torch.
SERVER_VERSION = "0.32.0"
SERVER_CUDA = "cu129"
MEDIA_VERSION = "0.16.0+cpu"
# Runtime images have no CUDA build toolchain. vLLM's native Triton sampler
# supports both greedy captions and sampled responses without FlashInfer JIT.
# Use the same backend in the preflight and every server it validates.
SERVER_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
SAMPLING_CHECK = (
    "from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p, flashinfer_sampler_supported; "
    "from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample; "
    "assert not flashinfer_sampler_supported(); "
    "logits=torch.arange(512,device='cuda',dtype=torch.float32).repeat(2,1); "
    "indices=torch.arange(2,device='cuda',dtype=torch.int32); "
    "seeds=torch.zeros(2,device='cuda',dtype=torch.int64); "
    "temperatures=torch.tensor([0.,1.],device='cuda'); "
    "filtered=apply_top_k_top_p(logits,torch.ones_like(indices),torch.full((2,),0.95,device='cuda')); "
    "sampled=gumbel_sample(filtered,indices,temperatures,seeds,seeds,apply_temperature=False,is_drafting=False); "
    "torch.cuda.synchronize(); "
    "assert sampled.tolist() == [511,511], 'native token sampling failed'; "
)
COMPILED_PART_LOADS = "import vllm.platforms.cuda; from vllm import _custom_ops as ops; "
# Import the complete HTTP serving path, not just its GPU kernels. Optional media
# packages are imported here even for images and can fail before the server starts.
SERVING_IMPORTS = ("import vllm.entrypoints.openai.api_server; "
                   "from torchcodec.decoders import AudioDecoder, VideoDecoder; ")
SLOW_CHECK_SECONDS = 300            # the longer go a check gets when its first minute ran out
FRESH_CHECK_SECONDS = 600           # an environment only just installed: nothing of it has been read yet


def server_wheel():
    arch = platform.machine()
    if arch not in {"x86_64", "aarch64"}:
        raise CacheError("cache_runtime_architecture_unsupported")
    return (f"https://github.com/vllm-project/vllm/releases/download/v{SERVER_VERSION}/"
            f"vllm-{SERVER_VERSION}%2B{SERVER_CUDA}-cp38-abi3-manylinux_2_28_{arch}.whl")


def media_wheel():
    """Keep CPU media decoding independent of the inference CUDA toolkit."""
    arch = platform.machine()
    if arch not in {"x86_64", "aarch64"}:
        raise CacheError("cache_runtime_architecture_unsupported")
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    version = MEDIA_VERSION.replace("+", "%2B")
    return (f"https://download.pytorch.org/whl/cpu/torchcodec-{version}-{python}-{python}-"
            f"manylinux_2_27_{arch}.manylinux_2_28_{arch}.whl")


def server_environment():
    """Reuse a runtime validated on this GPU; never delete one another pod may use."""
    configure()
    gpu_context = {"driver_families": [], "compute_capabilities": []}
    try:
        probe = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=min(15, remaining_seconds()))
        rows = [line.strip().split(",") for line in str(probe.stdout or "").splitlines()]
        gpu_context = {"driver_families": sorted({row[0].strip().split(".")[0] for row in rows
            if len(row) == 2 and re.fullmatch(r"[0-9.]+", row[0].strip())}),
            "compute_capabilities": sorted({row[1].strip() for row in rows if len(row) == 2 and re.fullmatch(r"[0-9.]+", row[1].strip())})}
    except (OSError, subprocess.TimeoutExpired, AttributeError):
        pass  # Actual CUDA execution below is required even without nvidia-smi metadata.
    print("model cache: GPU compatibility " + json.dumps(gpu_context, sort_keys=True), file=sys.stderr)
    signature = {"python": list(sys.version_info[:2]), "machine": platform.machine(),
        "libc": list(platform.libc_ver()), "recipe": 4, "vllm": SERVER_VERSION,
        "sampler": "native",
        "torchcodec": MEDIA_VERSION, "transformers": ">=5.8.0"}
    signature["driver_families"] = gpu_context["driver_families"]
    signature["compute_capabilities"] = gpu_context["compute_capabilities"]
    signature["torch_backend"] = SERVER_CUDA
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    root = Path(os.environ["HF_HOME"]).parent
    folder = root / "vllm-envs" / key
    pointer = folder / "current.json"
    def usable(candidate, fresh=False):
        """
        Whether this environment starts and can use the card. A check that is merely slow is not a failed one: the
        environment sits on storage reached over the network, and the first start after a card comes up (or straight
        after it is installed) has every file to read. So a check that runs out of time is given one longer go, and
        only one that answers "no" counts as no. Why it failed is printed, so it can be read in the card's log.
        """
        if not candidate or not (candidate / "bin" / "vllm").is_file():
            return False
        # Import the real CUDA platform, including the renamed _C_stable_libtorch
        # extension. A plain import of vllm/torch misses a broken serving runtime.
        check = ("import sys,platform,importlib.metadata,vllm,torch,transformers; from packaging.version import Version; "
                 + SERVING_IMPORTS + COMPILED_PART_LOADS +
                 f"assert Version(vllm.__version__).base_version == '{SERVER_VERSION}'; "
                 f"assert importlib.metadata.version('torchcodec') == '{MEDIA_VERSION}'; "
                 "assert torch.version.cuda == '12.9'; "
                 "assert list(sys.version_info[:2]) == " + repr(signature["python"]) + "; "
                 "assert platform.machine() == " + repr(signature["machine"]) + "; "
                 "assert Version(transformers.__version__) >= Version('5.8.0'); "
                 "assert torch.cuda.is_available(); "
                 "x=torch.ones((8,8),device='cuda'); y=x@x; torch.cuda.synchronize(); "
                 "assert bool(torch.isfinite(y).all().item()); "
                 "x=x.to(torch.float16); y=torch.empty_like(x); w=torch.ones(8,device='cuda',dtype=x.dtype); "
                 "ops.rms_norm(y,x,w,1e-6); torch.cuda.synchronize(); "
                 "assert bool(torch.isfinite(y).all().item()); "
                 "assert torch.allclose(y,torch.ones_like(y),atol=0.01); " + SAMPLING_CHECK)
        for allowed in ((FRESH_CHECK_SECONDS,) if fresh else (60, SLOW_CHECK_SECONDS)):
            try:
                ran = subprocess.run([str(candidate / "bin" / "python"), "-c", check], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, text=True, timeout=min(allowed, remaining_seconds()),
                                     env={**os.environ, **SERVER_ENV})
            except subprocess.TimeoutExpired:
                print(f"model cache: the captioner's server environment did not answer its check in {allowed} seconds"
                      + (" (first start from storage is slow: trying once more with longer)." if allowed == 60 else "."), file=sys.stderr)
                continue
            except OSError as error:
                print(f"model cache: the captioner's server environment could not be started ({type(error).__name__}).", file=sys.stderr)
                return False
            if ran.returncode == 0:
                return True
            said = [line.strip() for line in str(getattr(ran, "stderr", "") or "").splitlines() if line.strip()][-3:]
            print("model cache: the captioner's server environment failed its check"
                  + (": " + " | ".join(line[:300] for line in said) if said else "."), file=sys.stderr)
            return False
        return False
    with locked(root / "vllm-envs" / (key + ".lock"), seconds=remaining_seconds()):
        current = None
        try:
            raw = json.loads(pointer.read_text())
            candidate = Path(raw["path"])
            if candidate.resolve().is_relative_to(folder.resolve()) and raw.get("signature") == signature:
                current = candidate
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if not usable(current):
            legacy = root / "vllm"
            # An environment installed here before but never passed (its check was wrong, or its card was lost) is
            # tried before another is installed: installing is minutes of card time and gigabytes of storage.
            built = sorted(folder.glob("runtime-*"), key=lambda one: one.stat().st_mtime, reverse=True)[:3] if folder.is_dir() else []
            found = next((one for one in built if one != current and usable(one)), None)
            if found is not None:
                current = found
                atomic_json(pointer, {"signature": signature, "build_gpu_context": gpu_context, "path": str(current)})
            elif usable(legacy):
                current = legacy
            else:
                folder.mkdir(parents=True, exist_ok=True)
                # Keep the directory at its final name: virtualenv scripts use
                # absolute interpreter paths. No rename or deletion can break
                # a concurrently running process.
                current = Path(tempfile.mkdtemp(prefix="runtime-", dir=folder))
                if shutil.which("uv") is None:
                    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True, stdout=sys.stderr, timeout=remaining_seconds())
                subprocess.run(["uv", "venv", "--quiet", "--python", sys.executable, str(current)], check=True, stdout=sys.stderr, timeout=remaining_seconds())
                print(f"model cache: installing vLLM {SERVER_VERSION} with {SERVER_CUDA} PyTorch and compatible Transformers", file=sys.stderr)
                subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(current / "bin" / "python"),
                                server_wheel(), media_wheel(), "transformers>=5.8.0", "--torch-backend", SERVER_CUDA],
                               check=True, stdout=sys.stderr, timeout=remaining_seconds())
                if not usable(current, fresh=True):
                    raise CacheError("cache_runtime_compatibility_failed")
                atomic_json(pointer, {"signature": signature, "build_gpu_context": gpu_context, "path": str(current)})
                record(environment_reused=False)
                return {"VLLM": str(current / "bin" / "vllm"), "VLLM_PYTHON": str(current / "bin" / "python"), **SERVER_ENV}
        record(environment_reused=True)
        return {"VLLM": str(current / "bin" / "vllm"), "VLLM_PYTHON": str(current / "bin" / "python"), **SERVER_ENV}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("environment", "server", "prepare", "warm", "verify"))
    parser.add_argument("model", nargs="?")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--shell", action="store_true")
    args = parser.parse_args()
    try:
        if args.action in ("environment", "server"):
            if args.action == "server":
                values = server_environment()
            else:
                values, receipt = environment()
                os.environ.update(values)
                record(receipt)
            if args.shell:
                print("\n".join("export " + key + "=" + shlex.quote(value) for key, value in values.items()))
            else:
                print(json.dumps(read_receipt()))
        else:
            if not args.model:
                parser.error("a model repository is required")
            snapshot, receipt = prepare(args.model, args.revision, offline=args.action == "verify", timeout=args.timeout)
            print(json.dumps({"snapshot": snapshot, "model_cache": read_receipt()}))
    except (CacheError, OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        code = getattr(error, "code", None) or "cache_runtime_setup_failed"
        try:
            record(error_code=code)
        except Exception:
            pass
        print(json.dumps({"error_code": code}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
