# Databricks notebook source
# Cell 1 - Agent Runtime Config, Volume Paths & Databricks Auth
import os
import shutil
import urllib.request
from pathlib import Path

# 1. Extend Spark Connect timeout to practical 48h ceiling
try:
    spark.conf.set("spark.databricks.execution.timeout", "172800")
except Exception:
    pass

# ------------------------------------------------------------------------------
# 2. Model & Blackwell RTX PRO 6000 Tuning
# ------------------------------------------------------------------------------
QUANT_PROFILE = "Q8_0"           # "Q8_0" | "Q6_K" | "Q4_K_M"
MODEL_ALIAS = "Qwen 4"
ENABLE_VISION = False            # Set True in Phase 2 if sending screenshots from Teams

SERVER_PORT = 8000
SERVER_SLOTS = 2                 # 1 interactive slot + 1 background monitor slot
SERVER_TOTAL_CTX = 524288        # 262,144 tokens per slot (raise to 1048576 if needed)
SERVER_CACHE_RAM_MIB = 32768     # 32 GB host prompt cache
SERVER_MTP_DRAFT_MAX = 2         # Optimal MTP depth for Qwen4-35B-A3B (~300 tok/s)
SERVER_BATCH_SIZE = 4096
SERVER_UBATCH_SIZE = 1024

LLM_BASE_URL = f"http://127.0.0.1:{SERVER_PORT}/v1"

# ------------------------------------------------------------------------------
# 3. Auth & Secrets (Env -> Secret Scope -> Widget -> Direct Fallback)
# ------------------------------------------------------------------------------
SECRET_SCOPE = "databricks_agent"
DIRECT_DATABRICKS_HOST = ""      # Leave empty to auto-detect current workspace URL
DIRECT_DATABRICKS_TOKEN = ""     # Paste PAT here for testing (or prefer Env / Secret Scope / Widget)
DIRECT_HF_TOKEN = ""             # Only needed if downloading fresh weights from HF

def load_secret(name: str, fallback: str = "") -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        val = dbutils.secrets.get(scope=SECRET_SCOPE, key=name).strip()
        if val:
            return val
    except Exception:
        pass
    try:
        val = dbutils.widgets.get(name).strip()
        if val:
            return val
    except Exception:
        pass
    return fallback.strip()

def detect_workspace_host() -> str:
    explicit = load_secret("DATABRICKS_HOST", DIRECT_DATABRICKS_HOST)
    if explicit:
        return explicit.rstrip("/")
    try:
        ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
        url = ctx.apiUrl().get()
        if url:
            return str(url).rstrip("/")
    except Exception:
        pass
    return ""

DATABRICKS_HOST = detect_workspace_host()
DATABRICKS_TOKEN = load_secret("DATABRICKS_TOKEN", DIRECT_DATABRICKS_TOKEN)
HF_TOKEN = load_secret("HF_TOKEN", DIRECT_HF_TOKEN)

if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# ------------------------------------------------------------------------------
# 4. Persistent Unity Catalog Volume Paths (Preserved for Instant Cache Hits)
# ------------------------------------------------------------------------------
BASE_DIR = Path(load_secret("AGENT_VOLUME_BASE_DIR", "/Volumes/<catalog>/<schema>/<volume>"))
VOLUME_MODEL_DIR = BASE_DIR / "models"
VOLUME_RUNTIME_DIR = BASE_DIR / "runtime"
PERSISTED_BIN_DIR = VOLUME_RUNTIME_DIR / "llama_bin_sm120"
BUILD_MARKER = VOLUME_RUNTIME_DIR / ".qwen4_35b_a3b_sm120_ready"

# Dedicated folder on Volume for agent memory, checkpoints, and audit logs
AGENT_VOLUME_DIR = BASE_DIR / "agent_ops"

# Fast local NVMe staging
WORK_DIR = Path("/tmp/qwen4_databricks")
LOCAL_MODEL_DIR = WORK_DIR / "models"
LOCAL_BIN_DIR = WORK_DIR / "runtime" / "bin"
LOG_DIR = WORK_DIR / "logs"
PID_FILE = WORK_DIR / ".qwen4_server.pid"
SERVER_LOG = LOG_DIR / "qwen4_server.log"

for d in (VOLUME_MODEL_DIR, VOLUME_RUNTIME_DIR, AGENT_VOLUME_DIR, LOCAL_MODEL_DIR, LOCAL_BIN_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 5. Model Profile Registry
# ------------------------------------------------------------------------------
MODEL_PROFILES = {
    "Q8_0": {
        "hf_repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        "model_files": ["Qwen4-35B-A3B-Uncensored-Q8_0.gguf"],
        "mmproj_file": "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp_file": "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        "subdir": "openuncensored-qwen4-35b-a3b-q8_0",
        "expected_total_gb": 59.4,
    },
    "Q6_K": {
        "hf_repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        "model_files": ["Qwen4-35B-A3B-Uncensored-Q6_K.gguf"],
        "mmproj_file": "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp_file": "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        "subdir": "openuncensored-qwen4-35b-a3b-q6_k",
        "expected_total_gb": 48.0,
    },
    "Q4_K_M": {
        "hf_repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        "model_files": ["Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"],
        "mmproj_file": "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp_file": "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "subdir": "openuncensored-qwen4-35b-a3b-q4_k_m",
        "expected_total_gb": 36.0,
    },
}

if QUANT_PROFILE not in MODEL_PROFILES:
    raise ValueError(f"Unknown QUANT_PROFILE={QUANT_PROFILE!r}. Choose from {list(MODEL_PROFILES)}")

PROFILE = MODEL_PROFILES[QUANT_PROFILE]

print("=" * 72)
print(f"Model Profile:     {QUANT_PROFILE} (~{PROFILE['expected_total_gb']} GB) | Vision: {ENABLE_VISION}")
print(f"LLM Endpoint:      {LLM_BASE_URL} (slots={SERVER_SLOTS}, ctx={SERVER_TOTAL_CTX:,})")
print(f"Workspace Host:    {DATABRICKS_HOST or 'NOT DETECTED (set DIRECT_DATABRICKS_HOST)'}")
print(f"Databricks PAT:    {'LOADED' if DATABRICKS_TOKEN else 'NOT SET (will use notebook context)'}")
print(f"NVMe Free Space:   {shutil.disk_usage('/tmp').free / 1e9:.1f} GB")
print(f"Agent Volume Dir:  {AGENT_VOLUME_DIR}")
print("=" * 72)

# COMMAND ----------

# Cell 2 - Stage Qwen4-35B-A3B GGUF, MTP Draft Head & Optional Vision Projector to NVMe
import os
import sys
import shutil
import subprocess
from pathlib import Path

vol_profile_dir = VOLUME_MODEL_DIR / PROFILE["subdir"]
local_profile_dir = LOCAL_MODEL_DIR / PROFILE["subdir"]
vol_profile_dir.mkdir(parents=True, exist_ok=True)
local_profile_dir.mkdir(parents=True, exist_ok=True)

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import hf_hub_download

try:
    import hf_transfer  # noqa: F401
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
except ImportError:
    pass

def stage_file(rel_file: str, vol_dir: Path, local_dir: Path, min_bytes: int) -> Path:
    fname = Path(rel_file).name
    vol_file = vol_dir / fname
    local_file = local_dir / fname

    if local_file.is_file() and local_file.stat().st_size > min_bytes:
        if (not vol_file.is_file()) or (local_file.stat().st_size == vol_file.stat().st_size):
            print(f"[NVMe HIT]   {local_file.name} ({local_file.stat().st_size / 1e9:.3f} GB)")
            return local_file

    if vol_file.is_file() and vol_file.stat().st_size > min_bytes:
        print(f"[VOLUME HIT] Copying {fname} ({vol_file.stat().st_size / 1e9:.3f} GB) -> NVMe...")
        shutil.copy2(vol_file, local_file)
        return local_file

    print(f"[DOWNLOAD]   {PROFILE['hf_repo']} -> {rel_file} ...")
    dl = Path(
        hf_hub_download(
            repo_id=PROFILE["hf_repo"],
            filename=rel_file,
            local_dir=str(local_dir),
            token=HF_TOKEN or None,
        )
    )
    if dl.resolve() != local_file.resolve():
        if local_file.exists():
            local_file.unlink()
        shutil.move(str(dl), str(local_file))

    print(f"[PERSIST]    Saving {fname} -> {vol_file} ...")
    shutil.copy2(local_file, vol_file)
    return local_file

local_model_paths = [
    stage_file(f, vol_profile_dir, local_profile_dir, min_bytes=1_000_000_000)
    for f in PROFILE["model_files"]
]
model_path = local_model_paths[0]
mtp_path = (
    stage_file(PROFILE["mtp_file"], VOLUME_MODEL_DIR, LOCAL_MODEL_DIR, min_bytes=500_000_000)
    if PROFILE.get("mtp_file")
    else None
)
mmproj_path = (
    stage_file(PROFILE["mmproj_file"], VOLUME_MODEL_DIR, LOCAL_MODEL_DIR, min_bytes=100_000_000)
    if ENABLE_VISION and PROFILE.get("mmproj_file")
    else None
)

print(f"\nModel GGUF:       {model_path}")
print(f"MTP Draft Head:   {mtp_path}")
print(f"Vision Projector: {mmproj_path or 'disabled'}")

# COMMAND ----------

# Cell 3 - Restore or Compile llama.cpp for Blackwell (sm_120a, CUDA 13.0 + pip nvidia-nvml-dev)
import os
import sys
import site
import time
import shutil
import subprocess
from pathlib import Path

server = LOCAL_BIN_DIR / "llama-server"

def build_cuda_ld_path(bin_dir: Path) -> str:
    candidates = [str(bin_dir)]
    for sp in sys.path:
        nv_root = Path(sp) / "nvidia"
        if nv_root.is_dir():
            for lib_dir in sorted(nv_root.glob("*/lib")):
                if lib_dir.is_dir():
                    candidates.append(str(lib_dir))
    for sys_dir in (
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ):
        if Path(sys_dir).is_dir():
            candidates.append(sys_dir)

    existing = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    dedup = []
    for p in candidates + existing:
        if p and p not in dedup:
            dedup.append(p)
    return ":".join(dedup)

def verify_server_binary(bin_path: Path) -> tuple[bool, str]:
    if not bin_path.is_file():
        return False, "binary missing"
    if not os.access(bin_path, os.X_OK):
        bin_path.chmod(bin_path.stat().st_mode | 0o111)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = build_cuda_ld_path(bin_path.parent)
    ldd = subprocess.run(["ldd", str(bin_path)], capture_output=True, text=True, env=env)
    missing = [ln.strip() for ln in ldd.stdout.splitlines() if "not found" in ln]
    if missing:
        return False, "missing libs: " + "; ".join(missing)
    ver = subprocess.run([str(bin_path), "--version"], capture_output=True, text=True, env=env)
    if ver.returncode != 0:
        return False, (ver.stdout + "\n" + ver.stderr).strip()[-300:]
    first_line = (ver.stdout + "\n" + ver.stderr).strip().splitlines()[0]
    return True, first_line

def locate_system_nvcc() -> Path:
    for cand in (
        Path("/usr/local/cuda/bin/nvcc"),
        Path("/usr/local/cuda-13.0/bin/nvcc"),
        Path(shutil.which("nvcc") or ""),
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("Executable nvcc not found under /usr/local/cuda/bin or PATH.")

def find_nvml_include_dir() -> Path | None:
    search_dirs = [
        Path("/usr/local/cuda/include"),
        Path("/usr/local/cuda/targets/x86_64-linux/include"),
        Path("/usr/include"),
    ]
    roots = list(sys.path) + list(site.getsitepackages()) + [site.getusersitepackages(), sys.prefix]
    for r in roots:
        rp = Path(r) / "nvidia"
        if rp.is_dir():
            search_dirs.extend(rp.glob("*/include"))
            search_dirs.extend(rp.glob("*/targets/*/include"))
    for d in search_dirs:
        if (d / "nvml.h").is_file():
            return d
    return None

def ensure_nvml_include_dir() -> Path:
    inc = find_nvml_include_dir()
    if inc is not None:
        return inc
    print("nvml.h missing from system CUDA toolkit — installing nvidia-nvml-dev via pip...")
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "nvidia-nvml-dev>=13.0,<13.1"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-nvml-dev"], check=True)
    inc = find_nvml_include_dir()
    if inc is None:
        found = next(Path(sys.prefix).rglob("nvml.h"), None)
        if found is None:
            raise FileNotFoundError("nvml.h still not found after installing nvidia-nvml-dev.")
        inc = found.parent
    return inc

def find_shared_lib(candidates: list[str]) -> Path | None:
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    return None

def compile_from_source_sm120a(dest_dir: Path):
    print("=== Compiling llama.cpp from source for Blackwell sm_120a (CUDA 13.0) ===")
    t0 = time.monotonic()

    nvcc_path = locate_system_nvcc()
    nvml_inc = ensure_nvml_include_dir()
    print("Using system nvcc:", nvcc_path)
    print("Using nvml.h from:", nvml_inc)

    py_bin = Path(sys.executable).parent
    if shutil.which("ninja") is None and not (py_bin / "ninja").is_file():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=True)

    os.environ["PATH"] = ":".join([str(nvcc_path.parent), str(py_bin), os.environ.get("PATH", "")])
    os.environ["CUDACXX"] = str(nvcc_path)
    os.environ["CPATH"] = ":".join([str(nvml_inc)] + ([os.environ["CPATH"]] if os.environ.get("CPATH") else []))

    src_dir = WORK_DIR / "llama_src"
    build_dir = WORK_DIR / "llama_build"
    if not src_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(src_dir)],
            check=True,
        )
    if build_dir.exists():
        shutil.rmtree(build_dir)

    stub_dir = WORK_DIR / "cuda_driver_stub"
    stub_dir.mkdir(parents=True, exist_ok=True)

    driver_lib = find_shared_lib([
        "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so",
        "/usr/local/cuda/lib64/stubs/libcuda.so",
        "/usr/lib64/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ])
    nvml_lib = find_shared_lib([
        str(nvml_inc.parent / "lib/stubs/libnvidia-ml.so"),
        str(nvml_inc.parent / "lib/libnvidia-ml.so"),
        "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libnvidia-ml.so",
        "/usr/lib64/libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
    ])

    extra_cmake = []
    if driver_lib is not None:
        link = stub_dir / "libcuda.so"
        link.unlink(missing_ok=True)
        link.symlink_to(driver_lib)
        extra_cmake.append(f"-DCUDA_cuda_driver_LIBRARY={link}")
        print(f"Linked libcuda.so -> {driver_lib}")
    if nvml_lib is not None:
        link = stub_dir / "libnvidia-ml.so"
        link.unlink(missing_ok=True)
        link.symlink_to(nvml_lib)
        print(f"Linked libnvidia-ml.so -> {nvml_lib}")

    ninja_bin = shutil.which("ninja") or (str(py_bin / "ninja") if (py_bin / "ninja").is_file() else None)
    cmake_cmd = [
        "cmake", "-S", str(src_dir), "-B", str(build_dir),
        *(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja_bin}"] if ninja_bin else []),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_CUDA=ON",
        "-DGGML_CUDA_NCCL=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=120a",
        f"-DCMAKE_CUDA_COMPILER={nvcc_path}",
        f"-DCUDAToolkit_ROOT={nvcc_path.parent.parent}",
        f"-DCMAKE_INCLUDE_PATH={nvml_inc}",
        f"-DCMAKE_CUDA_FLAGS=-I{nvml_inc}",
        f"-DCMAKE_CXX_FLAGS=-I{nvml_inc}",
        f"-DCMAKE_C_FLAGS=-I{nvml_inc}",
        f"-DCMAKE_LIBRARY_PATH={stub_dir}",
        f"-DCMAKE_EXE_LINKER_FLAGS=-L{stub_dir} -Wl,-rpath-link,{stub_dir}",
        "-DLLAMA_CURL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        *extra_cmake,
    ]

    subprocess.run(cmake_cmd, check=True, env=os.environ)
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(os.cpu_count() or 16)],
        check=True,
        env=os.environ,
    )

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    compiled_bin = build_dir / "bin"
    shutil.copy2(compiled_bin / "llama-server", dest_dir / "llama-server", follow_symlinks=True)
    for item in compiled_bin.iterdir():
        if ".so" in item.name and (item.is_file() or item.is_symlink()):
            shutil.copy2(item, dest_dir / item.name, follow_symlinks=True)
    print(f"Compiled sm_120a llama-server in {(time.monotonic() - t0) / 60:.1f} min.")

# 1. Reuse local NVMe runtime if already built
ok, info = verify_server_binary(server)
if ok:
    print(f"[NVMe HIT] Reusing local llama-server: {info}")
else:
    # 2. Restore persisted runtime from Unity Catalog Volume if available
    if BUILD_MARKER.is_file() and (PERSISTED_BIN_DIR / "llama-server").is_file():
        print(f"[VOLUME HIT] Restoring persisted runtime from {PERSISTED_BIN_DIR} -> {LOCAL_BIN_DIR}...")
        if LOCAL_BIN_DIR.exists():
            shutil.rmtree(LOCAL_BIN_DIR)
        shutil.copytree(PERSISTED_BIN_DIR, LOCAL_BIN_DIR)
        ok, info = verify_server_binary(server)

    # 3. Compile once for sm_120a and persist to Unity Catalog Volume
    if not ok:
        compile_from_source_sm120a(LOCAL_BIN_DIR)
        ok, info = verify_server_binary(server)
        if not ok:
            raise RuntimeError(f"llama-server verification failed: {info}")

        print(f"[PERSIST] Saving verified runtime -> {PERSISTED_BIN_DIR} ...")
        if PERSISTED_BIN_DIR.exists():
            shutil.rmtree(PERSISTED_BIN_DIR)
        shutil.copytree(LOCAL_BIN_DIR, PERSISTED_BIN_DIR)
        BUILD_MARKER.write_text(f"{info}\n")

os.environ["LD_LIBRARY_PATH"] = build_cuda_ld_path(LOCAL_BIN_DIR)
print("\nRuntime verified (zero missing shared libraries):")
print("  Server: ", server)
print("  Version:", info)

# COMMAND ----------

# Cell 4 - Launch Local Blackwell llama-server (127.0.0.1:8000) & Verify Tool Calling
import os
import time
import subprocess
import requests
from pathlib import Path

SERVER = str(server)
MODEL = str(model_path)
MTP = str(mtp_path) if globals().get("mtp_path") is not None else None
MMPROJ = str(mmproj_path) if globals().get("mmproj_path") is not None else None
LOG = str(SERVER_LOG)
Path(LOG).parent.mkdir(parents=True, exist_ok=True)

def kill_existing_servers():
    if subprocess.run(["pkill", "-f", "llama-server"], capture_output=True).returncode == 0:
        time.sleep(2)

kill_existing_servers()

base_env = os.environ.copy()
base_env["LD_LIBRARY_PATH"] = build_cuda_ld_path(LOCAL_BIN_DIR)

common_base = [
    SERVER,
    "--model", MODEL,
    "--alias", MODEL_ALIAS,
    "--jinja",
    "--host", "127.0.0.1",
    "--port", str(SERVER_PORT),
    "--n-gpu-layers", "999",
    "--parallel", str(SERVER_SLOTS),
    "--no-kv-unified",
    "--flash-attn", "on",
    "--backend-sampling",
    "--cache-ram", str(SERVER_CACHE_RAM_MIB),
    "--batch-size", str(SERVER_BATCH_SIZE),
    "--ubatch-size", str(SERVER_UBATCH_SIZE),
    "--threads", "8",
    "--threads-batch", "16",
    "--fit", "off",
    "--ctx-size", str(SERVER_TOTAL_CTX),
    "--no-warmup",
    "--no-webui",
]

if MMPROJ is not None:
    common_base += ["--mmproj", MMPROJ, "--image-min-tokens", "1024"]

mtp_flags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(SERVER_MTP_DRAFT_MAX)]
if MTP is not None:
    mtp_flags = ["--model-draft", MTP] + mtp_flags

profiles = [
    (
        "BLACKWELL_FULL_GPU_F16KV_MTP",
        common_base + mtp_flags + [
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--cache-type-k-draft", "f16", "--cache-type-v-draft", "f16",
        ],
    ),
    (
        "BLACKWELL_FULL_GPU_Q8KV_MTP",
        common_base + mtp_flags + [
            "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--cache-type-k-draft", "q8_0", "--cache-type-v-draft", "q8_0",
        ],
    ),
    (
        "BLACKWELL_ENGRAM_RAM_Q8KV_MTP",
        common_base + mtp_flags + [
            "--load-mode", "none", "--lazy-mode", "off",
            "-ot", "per_layer_token_embd=CPU",
            "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--cache-type-k-draft", "q8_0", "--cache-type-v-draft", "q8_0",
        ],
    ),
    (
        "BLACKWELL_ENGRAM_RAM_Q8KV_NO_MTP",
        common_base + [
            "--load-mode", "none", "--lazy-mode", "off",
            "-ot", "per_layer_token_embd=CPU",
            "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        ],
    ),
]

def launch_and_verify(label, cmd):
    print(f"\nTrying profile: {label}")
    kill_existing_servers()

    with open(LOG, "w") as log_file:
        proc = subprocess.Popen(
            cmd, stdout=log_file, stderr=subprocess.STDOUT,
            env=base_env, start_new_session=True,
        )
    PID_FILE.write_text(str(proc.pid))

    healthy = False
    for _ in range(720):
        time.sleep(0.5)
        if proc.poll() is not None:
            print(f"[{label}] exited early (code={proc.returncode})")
            return None
        try:
            if requests.get(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=3).ok:
                healthy = True
                break
        except requests.RequestException:
            pass

    if not healthy:
        print(f"[{label}] timed out waiting for /health.")
        proc.terminate()
        return None

    # Smoke-test native OpenAI tool calling directly against llama-server
    try:
        smoke = requests.post(
            f"{LLM_BASE_URL}/chat/completions",
            json={
                "model": MODEL_ALIAS,
                "max_tokens": 128,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "list_jobs",
                        "description": "List Databricks jobs in the workspace.",
                        "parameters": {"type": "object", "properties": {}, "required": []},
                    },
                }],
                "messages": [{"role": "user", "content": "Call list_jobs now."}],
            },
            timeout=120,
        )
        if smoke.ok and proc.poll() is None:
            msg = smoke.json()["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            print(f"[{label}] HEALTHY | Tool-call smoke: {[t['function']['name'] for t in tcalls]}")
            return proc
        print(f"[{label}] smoke failed: HTTP {smoke.status_code} {smoke.text[:300]}")
    except requests.RequestException as exc:
        print(f"[{label}] smoke error: {exc}")

    if proc.poll() is None:
        proc.terminate()
        time.sleep(2)
    return None

active_profile, proc = None, None
for label, cmd in profiles:
    proc = launch_and_verify(label, cmd)
    if proc is not None:
        active_profile = label
        break
    print(Path(LOG).read_text(errors="replace")[-2000:] if Path(LOG).exists() else "No log.")

if proc is None:
    raise RuntimeError("All llama-server profiles failed. Check log tail above.")

props = requests.get(f"http://127.0.0.1:{SERVER_PORT}/props", timeout=10).json()
n_ctx = props.get("default_generation_settings", {}).get("n_ctx", SERVER_TOTAL_CTX)
print(f"\nREADY | Profile: {active_profile} | Context: {n_ctx:,} ({n_ctx // SERVER_SLOTS:,}/slot x {SERVER_SLOTS})")
print(subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True
).stdout.strip())

# COMMAND ----------

# Cell 5 - Production Databricks Agent Toolkit (21 Tools = 100% Workspace Coverage + AUTONOMY_MODE + 3-Class Classifier)
import io
import os
import re
import sys
import json
import math
import time
import base64
import random
import traceback
import contextlib
import importlib.util
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if importlib.util.find_spec("databricks") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "databricks-sdk"], check=True)

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import SecurableType, VolumeType
from databricks.sdk.service.jobs import NotebookTask, Source, Task
from databricks.sdk.service.sql import Disposition, Format
from databricks.sdk.service.workspace import ExportFormat, ImportFormat, Language

# ------------------------------------------------------------------------------
# 1. WorkspaceClient Init & Autonomy Mode Switch
# ------------------------------------------------------------------------------
if DATABRICKS_HOST and DATABRICKS_TOKEN:
    w = WorkspaceClient(host=DATABRICKS_HOST.rstrip("/"), token=DATABRICKS_TOKEN.strip())
    AUTH_MODE = "PAT"
else:
    w = WorkspaceClient()
    AUTH_MODE = "NOTEBOOK_CONTEXT"

WORKSPACE_URL = (w.config.host or DATABRICKS_HOST or "").rstrip("/")
ME = w.current_user.me()
CURRENT_USER = ME.user_name or ME.display_name or "unknown"

# Single production switch:
#   "autonomous" -> Tier 1 (reads) & Tier 2 (creates/inserts/edits/runs/PySpark) AUTO-RUN;
#                   Tier 3 (DROP/DELETE/TRUNCATE/REVOKE/delete_resource/prod overwrites) ALWAYS ASK.
#   "strict"     -> Tier 1 AUTO-RUN; Tier 2 & Tier 3 ALWAYS ASK (enterprise client mode).
AUTONOMY_MODE = "autonomous"

POLICY_PRESETS = {
    "autonomous": {1: "auto", 2: "auto", 3: "ask"},
    "strict":     {1: "auto", 2: "ask",  3: "ask"},
}
POLICY_MODE = dict(POLICY_PRESETS[AUTONOMY_MODE])

SAFE_DRAFT_PREFIX = f"/Users/{CURRENT_USER}/Agent_Drafts"
MAX_TOOL_OUTPUT_CHARS = 14000
MANAGED_DEFAULT_LOC_NAME = "__databricks_managed_storage_location"

# Thread-safe local NVMe state + Databricks SDK Files API Volume mirror (zero FUSE Errno 126)
LOCAL_AGENT_DIR = WORK_DIR / "agent_ops"
LOCAL_THREADS_DIR = LOCAL_AGENT_DIR / "threads"
LOCAL_THREADS_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_AUDIT_FILE = LOCAL_AGENT_DIR / "audit_log.jsonl"
LOCAL_LESSONS_FILE = LOCAL_AGENT_DIR / "lessons.json"

VOL_AGENT_ROOT = str(AGENT_VOLUME_DIR).rstrip("/")
VOL_AUDIT_PATH = f"{VOL_AGENT_ROOT}/audit_log.jsonl"
VOL_LESSONS_PATH = f"{VOL_AGENT_ROOT}/lessons.json"

def _vol_upload_bytes(vol_path: str, data: bytes) -> None:
    try:
        w.files.upload(vol_path, io.BytesIO(data), overwrite=True)
    except Exception:
        pass

def _vol_download_bytes(vol_path: str) -> bytes | None:
    try:
        resp = w.files.download(vol_path)
        return resp.contents.read() if resp and resp.contents else None
    except Exception:
        return None

def log_audit(
    thread_id: str,
    actor: str,
    tool_name: str,
    tier: int,
    arguments: dict,
    status: str,
    approver: str | None = None,
    summary: str = "",
) -> None:
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "actor": actor,
        "tool": tool_name,
        "tier": tier,
        "arguments": arguments,
        "status": status,
        "approver": approver,
        "summary": summary[:500],
    }
    with LOCAL_AUDIT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    _vol_upload_bytes(VOL_AUDIT_PATH, LOCAL_AUDIT_FILE.read_bytes())

def _enum_val(v: Any) -> str | None:
    if v is None:
        return None
    return v.value if hasattr(v, "value") else str(v)

def _ts_iso(ms: int | None) -> str | None:
    if not ms:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def _clip(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"

def _valid_ident(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name))

def _strip_sql_noise(sql: str) -> str:
    s = re.sub(r"--.*?$|/\*.*?\*/", " ", sql, flags=re.MULTILINE | re.DOTALL)
    s = re.sub(r"'(?:''|[^'])*'", "''", s)
    return s.strip()

def _classify_sql_tier(sql: str) -> int:
    cleaned = _strip_sql_noise(sql).rstrip(";").strip()
    if not cleaned:
        return 1
    upper = cleaned.upper()
    # Any destructive or privilege-changing statement -> ALWAYS Tier 3
    if re.search(r"\b(DROP|TRUNCATE|DELETE|REVOKE|GRANT|REPLACE\s+TABLE)\b", upper):
        return 3
    if re.search(r"\bALTER\s+\w+.*\bDROP\b", upper, flags=re.DOTALL):
        return 3
    first_kw = upper.split(None, 1)[0]
    if first_kw in {"SELECT", "SHOW", "DESCRIBE", "DESC", "EXPLAIN", "WITH"}:
        if not re.search(r"\b(CREATE|INSERT|UPDATE|MERGE|ALTER|COPY|OPTIMIZE|VACUUM)\b", upper):
            return 1
    if re.search(r"\bVACUUM\b", upper):
        return 3
    return 2

def _classify_python_tier(code: str) -> int:
    """Escalate Python/PySpark snippets containing destructive or shell/delete operations to Tier 3."""
    destructive_patterns = [
        r"\b(DROP\s+TABLE|DROP\s+SCHEMA|DROP\s+CATALOG|DROP\s+VOLUME|DROP\s+VIEW|TRUNCATE\s+TABLE|DELETE\s+FROM|VACUUM\b|REVOKE\b)\b",
        r"\.\s*(delete|drop|rmtree|unlink|remove)\s*\(",
        r"\b(os\.system|subprocess\.|shutil\.rmtree|dbutils\.fs\.rm)\b",
        r"api_client\.do\s*\(\s*['\"]DELETE['\"]",
    ]
    for pat in destructive_patterns:
        if re.search(pat, code, flags=re.IGNORECASE):
            return 3
    return 2

def _exec_sql_statement(statement: str, max_rows: int = 200) -> dict:
    """Thread-safe SQL runner: prefers HTTP SQL Warehouse API, falls back to local Spark."""
    warehouses = list(w.warehouses.list())
    if warehouses:
        running = [wh for wh in warehouses if _enum_val(wh.state) == "RUNNING"]
        wh_id = running[0].id if running else warehouses[0].id
        res = w.statement_execution.execute_statement(
            warehouse_id=wh_id,
            statement=statement,
            wait_timeout="50s",
            row_limit=max_rows,
            byte_limit=2 * 1024 * 1024,
            disposition=Disposition.INLINE,
            format=Format.JSON_ARRAY,
        )
        state = _enum_val(res.status.state) if res.status else None
        if state in ("FAILED", "CANCELED", "CLOSED"):
            err_msg = res.status.error.message if res.status and res.status.error else f"SQL state={state}"
            return {"engine": f"sql_warehouse:{wh_id}", "state": state, "error": err_msg}
        cols = [c.name for c in (res.manifest.schema.columns or [])] if res.manifest and res.manifest.schema else []
        rows = (res.result.data_array or []) if res.result else []
        truncated = bool(res.manifest.truncated) if res.manifest else False
        return {
            "engine": f"sql_warehouse:{wh_id}",
            "statement_id": res.statement_id,
            "state": state,
            "columns": cols,
            "row_count": len(rows),
            "truncated": truncated,
            "rows": rows,
        }

    if "spark" in globals() and spark is not None:
        df = spark.sql(statement)
        cols = df.columns
        rows = [[str(v)[:200] if v is not None else None for v in r] for r in df.limit(max_rows).collect()]
        return {"engine": "spark", "state": "SUCCEEDED", "columns": cols, "row_count": len(rows), "rows": rows}

    return {"error": "No SQL Warehouse or Spark session available."}

# ------------------------------------------------------------------------------
# 2. Live Workspace Capability Fingerprinting & 3-Class Error Classifier
# ------------------------------------------------------------------------------
def detect_workspace_capabilities() -> dict[str, Any]:
    caps: dict[str, Any] = {
        "uses_default_storage": False,
        "metastore_storage_root": None,
        "customer_external_locations": [],
        "warehouses": [],
    }
    try:
        ms = w.metastores.summary()
        caps["metastore_storage_root"] = getattr(ms, "storage_root", None)
    except Exception:
        pass
    try:
        for loc in w.external_locations.list():
            lname = getattr(loc, "name", "") or ""
            lurl = (getattr(loc, "url", "") or "").rstrip("/")
            if lname == MANAGED_DEFAULT_LOC_NAME:
                caps["uses_default_storage"] = True
            elif lurl:
                caps["customer_external_locations"].append({"name": lname, "url": lurl})
    except Exception:
        pass
    if not caps["metastore_storage_root"] and not caps["customer_external_locations"]:
        caps["uses_default_storage"] = True
    try:
        caps["warehouses"] = [
            {
                "id": wh.id,
                "name": wh.name,
                "state": _enum_val(wh.state),
                "serverless": bool(getattr(wh, "enable_serverless_compute", False)),
            }
            for wh in w.warehouses.list()
        ]
    except Exception:
        pass
    return caps

WORKSPACE_CAPABILITIES = detect_workspace_capabilities()

def _validate_storage_root(storage_root: str) -> str | None:
    if not storage_root:
        return None
    registered = [loc["url"] for loc in WORKSPACE_CAPABILITIES["customer_external_locations"]]
    if not registered:
        return (
            "INVALID_INPUT: This workspace uses Databricks Default Storage and has no customer "
            "External Locations. Leave storage_root empty."
        )
    if not any(storage_root.rstrip("/").startswith(url) for url in registered):
        return (
            f"INVALID_INPUT: storage_root '{storage_root}' does not match any registered customer "
            f"External Location. Valid prefixes: {registered}"
        )
    return None

def classify_error(tool_name: str, err_text: str) -> dict[str, Any]:
    """3-Class Error Taxonomy: TERMINAL (halt) vs FIXABLE_CODE_ERROR (self-heal) vs TRANSIENT (retry)."""
    low = err_text.lower()

    # 1. TERMINAL — never self-heal or guess around these
    if any(k in low for k in ("permissiondenied", "unauthorized", "forbidden", "insufficient_permissions", "does not have", "not authorized")):
        return {
            "ok": False, "tool": tool_name, "error_class": "PERMISSION_DENIED",
            "retryable": False, "self_heal": False, "error": err_text,
            "hint": "Terminal permission error. Stop retrying and report the missing privilege.",
        }
    if any(k in low for k in ("delta_sharing_provisioning_state_not_active", "default storage is enabled", "storage root url does not exist", "invalidstate", "feature_not_enabled", "unsupported")):
        return {
            "ok": False, "tool": tool_name, "error_class": "TERMINAL_CONFIG",
            "retryable": False, "self_heal": False, "error": err_text,
            "hint": "Terminal workspace/edition limit. Report directly to the user.",
        }
    if any(k in low for k in ("alreadyexists", "already exists")):
        return {
            "ok": False, "tool": tool_name, "error_class": "ALREADY_EXISTS",
            "retryable": False, "self_heal": False, "error": err_text,
            "hint": "Resource already exists; no need to recreate.",
        }

    # 2. FIXABLE_CODE_ERROR — safe for autonomous self-healing retries
    fixable_markers = (
        "unresolved_routine", "invalid_array_index", "seed_expression_is_unfoldable",
        "parse_syntax_error", "syntax_error", "syntaxerror", "datatype_mismatch",
        "unresolved_column", "cannot_resolve", "wrong_num_args", "cast_invalid_input",
        "ambiguous_reference", "analysisexception", "sparksql", "invalid_parameter_value",
        "typeerror", "valueerror", "nameerror", "keyerror", "attributeerror", "indexerror",
        "zerodivisionerror", "importerror", "modulenotfounderror", "indentationerror",
        "cannot_parse_timestamp", "cannot_up_cast", "column_already_exists",
    )
    if any(k in low for k in fixable_markers):
        return {
            "ok": False, "tool": tool_name, "error_class": "FIXABLE_CODE_ERROR",
            "retryable": True, "self_heal": True, "error": err_text,
            "hint": "Fixable code/SQL bug. Diagnose the exact error, fix the query/code directly, and retry (or switch to run_python_pyspark if SQL is awkward).",
        }

    # 3. TRANSIENT — retryable infrastructure hiccup
    if any(k in low for k in ("429", "too many requests", "timeout", "temporarily unavailable", "503", "502", "connection", "starting")):
        return {
            "ok": False, "tool": tool_name, "error_class": "TRANSIENT",
            "retryable": True, "self_heal": True, "error": err_text,
            "hint": "Transient backend error; safe to retry once.",
        }

    # 4. NOT FOUND / INVALID INPUT — non-retryable unless user gave wrong path
    if any(k in low for k in ("notfound", "does not exist", "resource_does_not_exist", "table_or_view_not_found", "invalid_input")):
        return {
            "ok": False, "tool": tool_name, "error_class": "NOT_FOUND_OR_INVALID_INPUT",
            "retryable": False, "self_heal": False, "error": err_text,
            "hint": "Target resource or argument was not found or invalid. Inspect actual names/paths instead of guessing.",
        }

    return {
        "ok": False, "tool": tool_name, "error_class": "RUNTIME_ERROR",
        "retryable": False, "self_heal": False, "error": err_text,
        "hint": "Report the exact error clearly to the user.",
    }

# ------------------------------------------------------------------------------
# 3. Tool Registry (21 High-Leverage Tools = 100% Databricks Workspace Control)
# ------------------------------------------------------------------------------
TOOL_REGISTRY: dict[str, dict[str, Any]] = {}

def register_tool(name: str, tier: int, description: str, parameters: dict):
    def decorator(fn):
        TOOL_REGISTRY[name] = {
            "name": name,
            "tier": tier,
            "handler": fn,
            "schema": {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"[Tier {tier}] {description}",
                    "parameters": parameters,
                },
            },
        }
        return fn
    return decorator

# ========================= A. INSPECTION & PROFILING (8) ======================

@register_tool(
    name="workspace_overview",
    tier=1,
    description="Get a live workspace snapshot: user, auth mode, jobs, active/failed runs, SQL warehouses, catalogs, and Lakeflow pipelines.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def tool_workspace_overview() -> dict:
    jobs = list(w.jobs.list(limit=100))
    runs = list(w.jobs.list_runs(limit=25))
    failed_runs = [
        {
            "run_id": r.run_id, "job_id": r.job_id, "run_name": r.run_name,
            "result": _enum_val(r.state.result_state) if r.state else None,
            "started": _ts_iso(r.start_time),
            "url": r.run_page_url or f"{WORKSPACE_URL}/#job/{r.job_id}/run/{r.run_id}",
        }
        for r in runs
        if r.state and _enum_val(r.state.result_state) in ("FAILED", "TIMEDOUT", "INTERNAL_ERROR")
    ]
    active_runs = [
        {
            "run_id": r.run_id, "job_id": r.job_id, "run_name": r.run_name,
            "lifecycle": _enum_val(r.state.life_cycle_state) if r.state else None,
            "started": _ts_iso(r.start_time),
        }
        for r in runs
        if r.state and _enum_val(r.state.life_cycle_state) in ("PENDING", "RUNNING", "QUEUED", "TERMINATING")
    ]
    warehouses = [
        {"id": wh.id, "name": wh.name, "state": _enum_val(wh.state), "size": wh.cluster_size}
        for wh in w.warehouses.list()
    ]
    catalogs = [c.name for c in w.catalogs.list()]
    pipelines = []
    try:
        pipelines = [{"id": p.pipeline_id, "name": p.name, "state": _enum_val(p.state)} for p in w.pipelines.list_pipelines(max_results=25)]
    except Exception:
        pass
    return {
        "workspace_url": WORKSPACE_URL,
        "current_user": CURRENT_USER,
        "auth_mode": AUTH_MODE,
        "autonomy_mode": AUTONOMY_MODE,
        "default_storage_mode": WORKSPACE_CAPABILITIES["uses_default_storage"],
        "total_jobs": len(jobs),
        "active_runs": active_runs,
        "recent_failed_runs": failed_runs[:10],
        "sql_warehouses": warehouses,
        "catalogs": catalogs,
        "pipelines": pipelines,
    }

@register_tool(
    name="list_jobs",
    tier=1,
    description="List Databricks jobs (including IDs, names, schedule status, and URLs), optionally filtered by name substring.",
    parameters={
        "type": "object",
        "properties": {
            "name_contains": {"type": "string", "description": "Case-insensitive name filter."},
            "limit": {"type": "integer", "description": "Max jobs to return (default 30, max 100)."},
        },
        "required": [],
    },
)
def tool_list_jobs(name_contains: str = "", limit: int = 30) -> dict:
    limit = max(1, min(int(limit), 100))
    needle = name_contains.strip().lower()
    out = []
    for j in w.jobs.list():
        name = j.settings.name if j.settings else ""
        if needle and needle not in (name or "").lower():
            continue
        sched = None
        if j.settings and j.settings.schedule:
            sched = {
                "cron": j.settings.schedule.quartz_cron_expression,
                "pause_status": _enum_val(j.settings.schedule.pause_status),
            }
        out.append({
            "job_id": j.job_id,
            "name": name,
            "creator": j.creator_user_name,
            "schedule": sched,
            "created": _ts_iso(j.created_time),
            "url": f"{WORKSPACE_URL}/#job/{j.job_id}",
        })
        if len(out) >= limit:
            break
    return {"count": len(out), "jobs": out}

@register_tool(
    name="list_runs",
    tier=1,
    description="List recent job runs, optionally filtered by job_id, active_only, or only_failed.",
    parameters={
        "type": "object",
        "properties": {
            "job_id": {"type": "integer", "description": "Optional job_id filter."},
            "active_only": {"type": "boolean", "description": "Only currently active runs."},
            "only_failed": {"type": "boolean", "description": "Only failed/timed-out runs."},
            "limit": {"type": "integer", "description": "Max runs (default 15, max 50)."},
        },
        "required": [],
    },
)
def tool_list_runs(
    job_id: int | None = None,
    active_only: bool = False,
    only_failed: bool = False,
    limit: int = 15,
) -> dict:
    limit = max(1, min(int(limit), 50))
    kwargs: dict[str, Any] = {"limit": 50 if only_failed else limit}
    if job_id is not None:
        kwargs["job_id"] = int(job_id)
    if active_only:
        kwargs["active_only"] = True
    runs = []
    for r in w.jobs.list_runs(**kwargs):
        life = _enum_val(r.state.life_cycle_state) if r.state else None
        res = _enum_val(r.state.result_state) if r.state else None
        if only_failed and res not in ("FAILED", "TIMEDOUT", "INTERNAL_ERROR"):
            continue
        runs.append({
            "run_id": r.run_id, "job_id": r.job_id, "run_name": r.run_name,
            "lifecycle": life, "result": res,
            "state_message": _clip(r.state.state_message or "", 300) if r.state else "",
            "started": _ts_iso(r.start_time), "ended": _ts_iso(r.end_time),
            "url": r.run_page_url or f"{WORKSPACE_URL}/#job/{r.job_id}/run/{r.run_id}",
        })
        if len(runs) >= limit:
            break
    return {"count": len(runs), "runs": runs}

@register_tool(
    name="inspect_run",
    tier=1,
    description="Inspect a job run_id (or job definition if job_id is passed instead): task states, notebook paths, error messages, and tracebacks.",
    parameters={
        "type": "object",
        "properties": {
            "run_id": {"type": "integer", "description": "Job run_id to inspect."},
            "job_id": {"type": "integer", "description": "Optional job_id to inspect the job definition & tasks instead of a single run."},
        },
        "required": [],
    },
)
def tool_inspect_run(run_id: int | None = None, job_id: int | None = None) -> dict:
    if run_id is None and job_id is not None:
        j = w.jobs.get(job_id=int(job_id))
        tasks = []
        for t in (j.settings.tasks or []) if j.settings else []:
            tasks.append({
                "task_key": t.task_key,
                "notebook_path": t.notebook_task.notebook_path if t.notebook_task else None,
                "base_parameters": t.notebook_task.base_parameters if t.notebook_task else None,
                "depends_on": [d.task_key for d in (t.depends_on or [])],
            })
        return {
            "job_id": j.job_id,
            "name": j.settings.name if j.settings else None,
            "creator": j.creator_user_name,
            "tasks": tasks,
            "url": f"{WORKSPACE_URL}/#job/{j.job_id}",
        }
    if run_id is None:
        return {"error": "INVALID_INPUT: Provide either run_id or job_id."}

    run = w.jobs.get_run(run_id=int(run_id), include_history=True)
    result: dict[str, Any] = {
        "run_id": run.run_id, "job_id": run.job_id, "run_name": run.run_name,
        "lifecycle": _enum_val(run.state.life_cycle_state) if run.state else None,
        "result": _enum_val(run.state.result_state) if run.state else None,
        "state_message": run.state.state_message if run.state else None,
        "started": _ts_iso(run.start_time), "ended": _ts_iso(run.end_time),
        "url": run.run_page_url or f"{WORKSPACE_URL}/#job/{run.job_id}/run/{run.run_id}",
        "tasks": [],
    }
    if run.repair_history:
        ids = [h.id for h in run.repair_history if h.id is not None]
        if ids:
            result["latest_repair_id"] = ids[-1]

    def _fetch_output(target_run_id: int) -> dict:
        try:
            out = w.jobs.get_run_output(run_id=target_run_id)
            return {
                "error": _clip(out.error or "", 1500) if out.error else None,
                "error_trace": _clip(out.error_trace or "", 3500) if out.error_trace else None,
                "notebook_result": _clip(out.notebook_output.result or "", 1000) if out.notebook_output else None,
                "logs": _clip(out.logs or "", 2000) if out.logs else None,
            }
        except Exception as e:
            return {"output_fetch_note": str(e)[:300]}

    if run.tasks:
        fetched = 0
        for t in run.tasks:
            t_res = _enum_val(t.state.result_state) if t.state else None
            t_info: dict[str, Any] = {
                "task_key": t.task_key, "task_run_id": t.run_id,
                "lifecycle": _enum_val(t.state.life_cycle_state) if t.state else None,
                "result": t_res,
                "state_message": t.state.state_message if t.state else None,
                "notebook_path": t.notebook_task.notebook_path if t.notebook_task else None,
            }
            if t.run_id and (t_res in ("FAILED", "TIMEDOUT", "INTERNAL_ERROR") or len(run.tasks) == 1) and fetched < 4:
                t_info["output"] = _fetch_output(t.run_id)
                fetched += 1
            result["tasks"].append(t_info)
    else:
        result["output"] = _fetch_output(run.run_id)
    return result

@register_tool(
    name="list_workspace_dir",
    tier=1,
    description="List notebooks, files, and folders inside a Databricks workspace directory path (defaults to current user's home folder).",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Workspace directory path."},
        },
        "required": [],
    },
)
def tool_list_workspace_dir(path: str = "") -> dict:
    target = path.strip() or f"/Users/{CURRENT_USER}"
    items = [
        {
            "path": obj.path, "type": _enum_val(obj.object_type),
            "language": _enum_val(obj.language), "object_id": obj.object_id,
        }
        for obj in w.workspace.list(target)
    ]
    return {"path": target, "count": len(items), "items": items[:150]}

@register_tool(
    name="read_notebook",
    tier=1,
    description="Read a Databricks notebook or workspace file of ANY size with pagination (offset_chars + limit_chars) OR regex search (search_regex returns matching lines with context).",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Full workspace path of the notebook/file."},
            "offset_chars": {"type": "integer", "description": "Character offset for paginated reading (default 0)."},
            "limit_chars": {"type": "integer", "description": "Chars to return per page (default 12000, max 30000)."},
            "search_regex": {"type": "string", "description": "Optional regex pattern to search inside the notebook instead of dumping full text."},
        },
        "required": ["path"],
    },
)
def tool_read_notebook(path: str, offset_chars: int = 0, limit_chars: int = 12000, search_regex: str = "") -> dict:
    resp = w.workspace.export(path=path.strip(), format=ExportFormat.SOURCE)
    raw = base64.b64decode(resp.content or "").decode("utf-8", errors="replace")
    total = len(raw)

    if search_regex.strip():
        lines = raw.splitlines()
        matches = []
        pat = re.compile(search_regex, re.IGNORECASE)
        for idx, ln in enumerate(lines):
            if pat.search(ln):
                start = max(0, idx - 2)
                end = min(len(lines), idx + 3)
                matches.append({
                    "line": idx + 1,
                    "snippet": "\n".join(f"{j+1}: {lines[j]}" for j in range(start, end)),
                })
                if len(matches) >= 30:
                    break
        return {"path": path.strip(), "total_chars": total, "total_lines": len(lines), "match_count": len(matches), "matches": matches}

    offset = max(0, int(offset_chars))
    limit = max(500, min(int(limit_chars), 30000))
    chunk = raw[offset : offset + limit]
    next_off = offset + len(chunk)
    return {
        "path": path.strip(),
        "total_chars": total,
        "offset_chars": offset,
        "returned_chars": len(chunk),
        "has_more": next_off < total,
        "next_offset": next_off if next_off < total else None,
        "content": chunk,
    }

@register_tool(
    name="explore_unity_catalog",
    tier=1,
    description="Explore Unity Catalog: omit args to list catalogs; pass catalog for schemas; pass catalog+schema for tables & volumes; pass table_full_name ('cat.sch.tbl') for columns; set include_grants=true to view grants.",
    parameters={
        "type": "object",
        "properties": {
            "catalog": {"type": "string", "description": "Catalog name."},
            "schema": {"type": "string", "description": "Schema name (requires catalog)."},
            "table_full_name": {"type": "string", "description": "Three-part name 'catalog.schema.table'."},
            "include_grants": {"type": "boolean", "description": "If true, also return Unity Catalog grants on the target object."},
        },
        "required": [],
    },
)
def tool_explore_unity_catalog(
    catalog: str = "",
    schema: str = "",
    table_full_name: str = "",
    include_grants: bool = False,
) -> dict:
    def _grants(sec_type: SecurableType, full_name: str) -> list[dict]:
        try:
            g = w.grants.get_effective(securable_type=sec_type, full_name=full_name)
            return [
                {"principal": p.principal, "privileges": [_enum_val(pr) for pr in (p.privileges or [])]}
                for p in (g.privilege_assignments or [])
            ]
        except Exception as e:
            return [{"grants_note": str(e)[:200]}]

    if table_full_name.strip():
        fn = table_full_name.strip()
        t = w.tables.get(full_name=fn)
        out = {
            "full_name": t.full_name, "table_type": _enum_val(t.table_type),
            "data_source_format": _enum_val(t.data_source_format),
            "owner": t.owner, "comment": t.comment,
            "columns": [
                {"name": c.name, "type": c.type_text, "nullable": c.nullable, "comment": c.comment}
                for c in (t.columns or [])
            ],
        }
        if include_grants:
            out["grants"] = _grants(SecurableType.TABLE, fn)
        return out
    if catalog.strip() and schema.strip():
        cat, sch = catalog.strip(), schema.strip()
        tables = [
            {"name": t.name, "full_name": t.full_name, "type": _enum_val(t.table_type), "format": _enum_val(t.data_source_format)}
            for t in w.tables.list(catalog_name=cat, schema_name=sch)
        ]
        volumes = [
            {"name": v.name, "full_name": v.full_name, "type": _enum_val(v.volume_type)}
            for v in w.volumes.list(catalog_name=cat, schema_name=sch)
        ]
        out = {"catalog": cat, "schema": sch, "tables": tables[:100], "volumes": volumes[:50]}
        if include_grants:
            out["grants"] = _grants(SecurableType.SCHEMA, f"{cat}.{sch}")
        return out
    if catalog.strip():
        cat = catalog.strip()
        schemas = [{"name": s.name, "owner": s.owner} for s in w.schemas.list(catalog_name=cat)]
        out = {"catalog": cat, "schemas": schemas[:100]}
        if include_grants:
            out["grants"] = _grants(SecurableType.CATALOG, cat)
        return out
    catalogs = [{"name": c.name, "owner": c.owner, "comment": c.comment} for c in w.catalogs.list()]
    return {"catalogs": catalogs}

@register_tool(
    name="profile_table",
    tier=1,
    description="Profile a Unity Catalog table of any size in one call: exact row count, per-column null count, distinct count, min/max, and 5 sample rows.",
    parameters={
        "type": "object",
        "properties": {
            "table_full_name": {"type": "string", "description": "Three-part table name 'catalog.schema.table'."},
            "sample_rows": {"type": "integer", "description": "Number of sample rows to include (default 5, max 20)."},
        },
        "required": ["table_full_name"],
    },
)
def tool_profile_table(table_full_name: str, sample_rows: int = 5) -> dict:
    fn = table_full_name.strip()
    parts = [p.strip("`") for p in fn.split(".")]
    if len(parts) != 3 or not all(_valid_ident(p) for p in parts):
        return {"error": f"INVALID_INPUT: Expected three-part name 'catalog.schema.table', got {fn!r}."}
    quoted = ".".join(f"`{p}`" for p in parts)
    t = w.tables.get(full_name=".".join(parts))
    cols = t.columns or []

    # Build a single-pass aggregate query (up to 25 columns for fast execution)
    agg_exprs = ["COUNT(*) AS __total_rows"]
    profiled_cols = cols[:25]
    for idx, c in enumerate(profiled_cols):
        cname = c.name.replace("`", "``")
        agg_exprs.append(f"SUM(CASE WHEN `{cname}` IS NULL THEN 1 ELSE 0 END) AS __null_{idx}")
        agg_exprs.append(f"APPROX_COUNT_DISTINCT(`{cname}`) AS __dist_{idx}")
        agg_exprs.append(f"CAST(MIN(`{cname}`) AS STRING) AS __min_{idx}")
        agg_exprs.append(f"CAST(MAX(`{cname}`) AS STRING) AS __max_{idx}")

    agg_res = _exec_sql_statement(f"SELECT {', '.join(agg_exprs)} FROM {quoted}", max_rows=1)
    if agg_res.get("error"):
        return agg_res

    row = agg_res["rows"][0] if agg_res.get("rows") else []
    total_rows = int(row[0]) if row and row[0] is not None else 0
    col_stats = []
    for idx, c in enumerate(profiled_cols):
        base = 1 + idx * 4
        col_stats.append({
            "column": c.name,
            "type": c.type_text,
            "nulls": int(row[base]) if base < len(row) and row[base] is not None else None,
            "approx_distinct": int(row[base + 1]) if base + 1 < len(row) and row[base + 1] is not None else None,
            "min": row[base + 2] if base + 2 < len(row) else None,
            "max": row[base + 3] if base + 3 < len(row) else None,
        })

    n_sample = max(0, min(int(sample_rows), 20))
    samp = _exec_sql_statement(f"SELECT * FROM {quoted} LIMIT {n_sample}", max_rows=n_sample) if n_sample else {"rows": []}
    return {
        "table": ".".join(parts),
        "total_rows": total_rows,
        "total_columns": len(cols),
        "column_stats": col_stats,
        "sample_columns": samp.get("columns", []),
        "sample_rows": samp.get("rows", []),
    }

# ==================== B. EXECUTION & UNIVERSAL POWER TOOLS (3) ================

@register_tool(
    name="execute_sql",
    tier=2,
    description="Execute ANY Databricks SQL statement (SELECT/SHOW/DESCRIBE = Tier 1 auto up to 200 rows; CREATE/INSERT/UPDATE/MERGE = Tier 2 auto in autonomous mode; DROP/DELETE/TRUNCATE/GRANT/REVOKE = Tier 3 always-ask).",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "SQL statement to execute."},
            "max_rows": {"type": "integer", "description": "Max rows returned for SELECT/SHOW queries (default 50, max 200)."},
        },
        "required": ["query"],
    },
)
def tool_execute_sql(query: str, max_rows: int = 50) -> dict:
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        return {"error": "INVALID_INPUT: Empty SQL statement."}
    max_rows = max(1, min(int(max_rows), 200))
    return _exec_sql_statement(cleaned, max_rows=max_rows)

@register_tool(
    name="run_python_pyspark",
    tier=2,
    description="Execute Python/PySpark code directly inside the Databricks notebook runtime with preloaded `w` (WorkspaceClient), `spark`, `sql(query)` (SQL Warehouse helper), `pd` (pandas), `json`, `re`, `random`, `datetime`. Ideal for generating synthetic data, multi-schema loops, complex SDK ops, or large-table analysis. Destructive/delete/shell calls auto-escalate to Tier 3.",
    parameters={
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python/PySpark code to execute. Print concise summaries to stdout."},
        },
        "required": ["code"],
    },
)
def tool_run_python_pyspark(code: str) -> dict:
    src = code.strip()
    if not src:
        return {"error": "INVALID_INPUT: Empty Python code."}

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    def _sql_helper(q: str, max_rows: int = 200) -> dict:
        return _exec_sql_statement(q.strip().rstrip(";"), max_rows=max_rows)

    sandbox: dict[str, Any] = {
        "__builtins__": __builtins__,
        "w": w,
        "spark": globals().get("spark"),
        "sql": _sql_helper,
        "json": json,
        "re": re,
        "math": math,
        "random": random,
        "time": time,
        "datetime": datetime,
        "timezone": timezone,
        "Path": Path,
        "WORKSPACE_URL": WORKSPACE_URL,
        "CURRENT_USER": CURRENT_USER,
        "SAFE_DRAFT_PREFIX": SAFE_DRAFT_PREFIX,
    }
    try:
        import pandas as pd
        sandbox["pd"] = pd
    except Exception:
        pass

    t0 = time.monotonic()
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            exec(compile(src, "<agent_python>", "exec"), sandbox, sandbox)
        elapsed = round(time.monotonic() - t0, 2)
        out = stdout_buf.getvalue().strip()
        err = stderr_buf.getvalue().strip()
        res_val = sandbox.get("result")
        return {
            "status": "succeeded",
            "elapsed_s": elapsed,
            "stdout": _clip(out, 8000) if out else "",
            "stderr": _clip(err, 2000) if err else "",
            "result": _clip(json.dumps(res_val, default=str), 3000) if res_val is not None else None,
        }
    except Exception as e:
        tb = traceback.format_exc()
        return {
            "error": f"{type(e).__name__}: {e}\n{_clip(tb, 2500)}",
            "stdout": _clip(stdout_buf.getvalue().strip(), 2000),
        }

@register_tool(
    name="databricks_api_request",
    tier=2,
    description="Universal Databricks Workspace REST API tool (w.api_client.do) for any endpoint not covered by dedicated tools (e.g., Lakeflow Pipelines, Serving Endpoints, Vector Search, Secrets, Permissions, Dashboards, Repos). GET=Tier 1, POST/PUT/PATCH=Tier 2, DELETE=Tier 3.",
    parameters={
        "type": "object",
        "properties": {
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"], "description": "HTTP method."},
            "path": {"type": "string", "description": "Workspace API path starting with '/api/' (e.g., '/api/2.0/pipelines')."},
            "query": {"type": "object", "description": "Optional query string parameters."},
            "body": {"type": "object", "description": "Optional JSON request body."},
        },
        "required": ["method", "path"],
    },
)
def tool_databricks_api_request(
    method: str,
    path: str,
    query: dict | None = None,
    body: dict | None = None,
) -> dict:
    clean_path = path.strip()
    if not clean_path.startswith("/api/"):
        return {"error": f"INVALID_INPUT: path must start with '/api/', got {clean_path!r}."}
    resp = w.api_client.do(method.upper(), clean_path, query=query or None, body=body or None)
    return {"method": method.upper(), "path": clean_path, "response": resp}

# ==================== C. CORE WORKSPACE OPERATIONS (8) ========================

@register_tool(
    name="create_catalog",
    tier=2,
    description="Create a new Unity Catalog catalog. Automatically uses Default Storage when enabled; leave storage_root empty unless user provides a customer External Location URL.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Catalog name (letters, numbers, underscores only)."},
            "comment": {"type": "string", "description": "Optional comment."},
            "storage_root": {"type": "string", "description": "Leave empty for Default Storage."},
        },
        "required": ["name"],
    },
)
def tool_create_catalog(name: str, comment: str = "", storage_root: str = "") -> dict:
    clean = name.strip()
    if not _valid_ident(clean):
        return {"error": f"INVALID_INPUT: Invalid catalog name '{clean}'. Use letters, numbers, and underscores only."}
    sroot = storage_root.strip()
    if sroot:
        bad = _validate_storage_root(sroot)
        if bad:
            return {"error": bad}

    def _create_via_sql() -> dict:
        stmt = f"CREATE CATALOG IF NOT EXISTS `{clean}`"
        if comment.strip():
            stmt += f" COMMENT '{comment.strip().replace(chr(39), chr(39)*2)}'"
        sql_res = _exec_sql_statement(stmt, max_rows=5)
        if sql_res.get("error"):
            return {"error": sql_res["error"]}
        try:
            cat = w.catalogs.get(name=clean)
            return {"status": "created", "method": "serverless_sql_default_storage", "name": cat.name, "owner": cat.owner}
        except Exception:
            return {"status": "created", "method": "serverless_sql_default_storage", "name": clean}

    if not sroot and WORKSPACE_CAPABILITIES["uses_default_storage"]:
        return _create_via_sql()
    try:
        kwargs: dict[str, Any] = {"name": clean}
        if comment.strip():
            kwargs["comment"] = comment.strip()
        if sroot:
            kwargs["storage_root"] = sroot
        created = w.catalogs.create(**kwargs)
        return {"status": "created", "method": "uc_sdk", "name": created.name, "owner": created.owner}
    except Exception as e:
        if not sroot and ("Default Storage" in str(e) or "storage root URL does not exist" in str(e)):
            return _create_via_sql()
        return {"error": f"{type(e).__name__}: {e}"}

@register_tool(
    name="create_schema",
    tier=2,
    description="Create a new schema inside an existing Unity Catalog catalog.",
    parameters={
        "type": "object",
        "properties": {
            "catalog_name": {"type": "string", "description": "Parent catalog name."},
            "name": {"type": "string", "description": "New schema name."},
            "comment": {"type": "string", "description": "Optional comment."},
        },
        "required": ["catalog_name", "name"],
    },
)
def tool_create_schema(catalog_name: str, name: str, comment: str = "") -> dict:
    cat, sch = catalog_name.strip(), name.strip()
    if not (_valid_ident(cat) and _valid_ident(sch)):
        return {"error": "INVALID_INPUT: Invalid catalog_name or schema name."}
    kwargs: dict[str, Any] = {"catalog_name": cat, "name": sch}
    if comment.strip():
        kwargs["comment"] = comment.strip()
    created = w.schemas.create(**kwargs)
    return {"status": "created", "full_name": created.full_name, "owner": created.owner}

@register_tool(
    name="create_volume",
    tier=2,
    description="Create a new Unity Catalog volume (MANAGED by default, or EXTERNAL with storage_location).",
    parameters={
        "type": "object",
        "properties": {
            "catalog_name": {"type": "string", "description": "Parent catalog name."},
            "schema_name": {"type": "string", "description": "Parent schema name."},
            "name": {"type": "string", "description": "New volume name."},
            "volume_type": {"type": "string", "enum": ["MANAGED", "EXTERNAL"], "description": "Volume type (default MANAGED)."},
            "storage_location": {"type": "string", "description": "Required only for EXTERNAL volumes."},
            "comment": {"type": "string", "description": "Optional comment."},
        },
        "required": ["catalog_name", "schema_name", "name"],
    },
)
def tool_create_volume(
    catalog_name: str, schema_name: str, name: str,
    volume_type: str = "MANAGED", storage_location: str = "", comment: str = "",
) -> dict:
    cat, sch, vol = catalog_name.strip(), schema_name.strip(), name.strip()
    if not (_valid_ident(cat) and _valid_ident(sch) and _valid_ident(vol)):
        return {"error": "INVALID_INPUT: Invalid catalog/schema/volume name."}
    kwargs: dict[str, Any] = {
        "catalog_name": cat, "schema_name": sch, "name": vol,
        "volume_type": VolumeType[volume_type.upper()],
    }
    if storage_location.strip():
        bad = _validate_storage_root(storage_location.strip())
        if bad:
            return {"error": bad}
        kwargs["storage_location"] = storage_location.strip()
    if comment.strip():
        kwargs["comment"] = comment.strip()
    created = w.volumes.create(**kwargs)
    return {"status": "created", "full_name": created.full_name, "path": f"/Volumes/{cat}/{sch}/{vol}"}

@register_tool(
    name="save_notebook",
    tier=2,
    description=f"Create or update a Databricks notebook from source code. Safe drafts under '{SAFE_DRAFT_PREFIX}/' are Tier 2; overwriting an existing notebook outside Agent_Drafts escalates to Tier 3 approval.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Full workspace path for the notebook."},
            "source_code": {"type": "string", "description": "Complete notebook source code."},
            "language": {"type": "string", "enum": ["PYTHON", "SQL", "SCALA", "R"], "description": "Language (default PYTHON)."},
            "overwrite": {"type": "boolean", "description": "Overwrite if path exists (default false)."},
        },
        "required": ["path", "source_code"],
    },
)
def tool_save_notebook(path: str, source_code: str, language: str = "PYTHON", overwrite: bool = False) -> dict:
    clean_path = path.strip()
    parent = str(Path(clean_path).parent)
    if parent and parent != "/":
        w.workspace.mkdirs(parent)
    b64 = base64.b64encode(source_code.encode("utf-8")).decode("ascii")
    w.workspace.import_(
        path=clean_path, content=b64, format=ImportFormat.SOURCE,
        language=Language[language.upper()], overwrite=bool(overwrite),
    )
    return {"status": "saved", "path": clean_path, "language": language.upper(), "bytes": len(source_code)}

@register_tool(
    name="create_serverless_job",
    tier=2,
    description="Create a new Serverless Lakeflow Job running a workspace notebook.",
    parameters={
        "type": "object",
        "properties": {
            "job_name": {"type": "string", "description": "Job display name."},
            "notebook_path": {"type": "string", "description": "Workspace notebook path."},
            "task_key": {"type": "string", "description": "Task identifier (default 'main_task')."},
            "base_parameters": {"type": "object", "description": "Optional string parameters."},
        },
        "required": ["job_name", "notebook_path"],
    },
)
def tool_create_serverless_job(
    job_name: str, notebook_path: str, task_key: str = "main_task", base_parameters: dict | None = None,
) -> dict:
    safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", task_key)[:64] or "main_task"
    nb_task = NotebookTask(
        notebook_path=notebook_path.strip(), source=Source.WORKSPACE,
        base_parameters={str(k): str(v) for k, v in (base_parameters or {}).items()} or None,
    )
    created = w.jobs.create(name=job_name.strip(), tasks=[Task(task_key=safe_key, notebook_task=nb_task)])
    return {"status": "created", "job_id": created.job_id, "job_name": job_name.strip(), "url": f"{WORKSPACE_URL}/#job/{created.job_id}"}

@register_tool(
    name="update_job",
    tier=2,
    description="Modify an existing Databricks job safely (preserves untouched settings): rename job, repoint a task's notebook_path, update base_parameters, or pause/unpause its schedule.",
    parameters={
        "type": "object",
        "properties": {
            "job_id": {"type": "integer", "description": "Existing job_id to update."},
            "new_name": {"type": "string", "description": "Optional new job name."},
            "task_key": {"type": "string", "description": "Task key to modify (optional if job has only 1 task)."},
            "new_notebook_path": {"type": "string", "description": "Optional new notebook_path for the target task."},
            "base_parameters": {"type": "object", "description": "Optional dict to set/replace task base_parameters."},
            "pause_schedule": {"type": "boolean", "description": "If true, pauses existing schedule; if false, unpauses it."},
        },
        "required": ["job_id"],
    },
)
def tool_update_job(
    job_id: int,
    new_name: str = "",
    task_key: str = "",
    new_notebook_path: str = "",
    base_parameters: dict | None = None,
    pause_schedule: bool | None = None,
) -> dict:
    job = w.jobs.get(job_id=int(job_id))
    settings = job.settings
    if settings is None:
        return {"error": f"NOTFOUND: Job {job_id} has no editable settings."}

    changes = []
    if new_name.strip():
        settings.name = new_name.strip()
        changes.append(f"name='{settings.name}'")

    if new_notebook_path.strip() or base_parameters is not None:
        tasks = settings.tasks or []
        if not tasks:
            return {"error": f"INVALID_INPUT: Job {job_id} has no tasks to update."}
        target = None
        if task_key.strip():
            target = next((t for t in tasks if t.task_key == task_key.strip()), None)
        elif len(tasks) == 1:
            target = tasks[0]
        if target is None:
            return {"error": f"INVALID_INPUT: Specify task_key from {[t.task_key for t in tasks]}."}
        if target.notebook_task is None:
            target.notebook_task = NotebookTask(notebook_path=new_notebook_path.strip(), source=Source.WORKSPACE)
        if new_notebook_path.strip():
            target.notebook_task.notebook_path = new_notebook_path.strip()
            changes.append(f"task[{target.task_key}].notebook_path='{new_notebook_path.strip()}'")
        if base_parameters is not None:
            target.notebook_task.base_parameters = {str(k): str(v) for k, v in base_parameters.items()}
            changes.append(f"task[{target.task_key}].base_parameters updated")

    if pause_schedule is not None and settings.schedule is not None:
        from databricks.sdk.service.jobs import PauseStatus
        settings.schedule.pause_status = PauseStatus.PAUSED if pause_schedule else PauseStatus.UNPAUSED
        changes.append(f"schedule={'PAUSED' if pause_schedule else 'UNPAUSED'}")

    if not changes:
        return {"error": "INVALID_INPUT: No fields provided to update."}

    w.jobs.reset(job_id=int(job_id), new_settings=settings)
    return {"status": "updated", "job_id": int(job_id), "changes": changes, "url": f"{WORKSPACE_URL}/#job/{job_id}"}

@register_tool(
    name="run_notebook_once",
    tier=2,
    description="Execute any Databricks workspace notebook ad-hoc on Serverless compute (one-time run without creating a permanent job). Optionally waits up to wait_seconds and returns output or error trace.",
    parameters={
        "type": "object",
        "properties": {
            "notebook_path": {"type": "string", "description": "Full workspace path of the notebook to execute."},
            "base_parameters": {"type": "object", "description": "Optional string parameters for the notebook."},
            "wait_seconds": {"type": "integer", "description": "Seconds to wait for completion (default 90, max 240; 0 = fire-and-forget)."},
        },
        "required": ["notebook_path"],
    },
)
def tool_run_notebook_once(
    notebook_path: str, base_parameters: dict | None = None, wait_seconds: int = 90,
) -> dict:
    clean_path = notebook_path.strip()
    body: dict[str, Any] = {
        "run_name": f"Agent Adhoc: {Path(clean_path).name}",
        "tasks": [{
            "task_key": "adhoc_task",
            "notebook_task": {
                "notebook_path": clean_path,
                "source": "WORKSPACE",
                **({"base_parameters": {str(k): str(v) for k, v in base_parameters.items()}} if base_parameters else {}),
            },
        }],
    }
    resp = w.api_client.do("POST", "/api/2.2/jobs/runs/submit", body=body)
    run_id = resp.get("run_id")
    url = f"{WORKSPACE_URL}/#job/runs/{run_id}" if run_id else WORKSPACE_URL

    wait_s = max(0, min(int(wait_seconds), 240))
    if wait_s == 0 or not run_id:
        return {"status": "submitted", "run_id": run_id, "url": url}

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        run = w.jobs.get_run(run_id=int(run_id))
        life = _enum_val(run.state.life_cycle_state) if run.state else None
        if life in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            res = _enum_val(run.state.result_state) if run.state else None
            task_run_id = run.tasks[0].run_id if run.tasks else run.run_id
            out_info = {}
            try:
                out = w.jobs.get_run_output(run_id=task_run_id)
                out_info = {
                    "notebook_result": _clip(out.notebook_output.result or "", 2000) if out.notebook_output else None,
                    "error": _clip(out.error or "", 1500) if out.error else None,
                    "error_trace": _clip(out.error_trace or "", 3000) if out.error_trace else None,
                }
            except Exception:
                pass
            return {
                "status": "completed", "run_id": run_id, "lifecycle": life,
                "result": res, "url": run.run_page_url or url, **out_info,
            }
        time.sleep(3)

    return {"status": "still_running", "run_id": run_id, "url": url, "note": f"Still running after {wait_s}s; use inspect_run(run_id={run_id}) to check later."}

@register_tool(
    name="manage_job_run",
    tier=2,
    description="Control job runs: action='trigger' (requires job_id), action='repair' (reruns failed tasks, requires run_id), or action='cancel' (cancels active run, requires run_id).",
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["trigger", "repair", "cancel"], "description": "Action to perform."},
            "job_id": {"type": "integer", "description": "Required when action='trigger'."},
            "run_id": {"type": "integer", "description": "Required when action='repair' or 'cancel'."},
            "job_parameters": {"type": "object", "description": "Optional parameters when action='trigger'."},
        },
        "required": ["action"],
    },
)
def tool_manage_job_run(
    action: str, job_id: int | None = None, run_id: int | None = None, job_parameters: dict | None = None,
) -> dict:
    act = action.strip().lower()
    if act == "trigger":
        if job_id is None:
            return {"error": "INVALID_INPUT: job_id is required for action='trigger'."}
        kwargs: dict[str, Any] = {"job_id": int(job_id)}
        if job_parameters:
            kwargs["job_parameters"] = {str(k): str(v) for k, v in job_parameters.items()}
        run_wait = w.jobs.run_now(**kwargs)
        rid = run_wait.response.run_id if run_wait.response else None
        return {"status": "triggered", "job_id": int(job_id), "run_id": rid, "url": f"{WORKSPACE_URL}/#job/{job_id}/run/{rid}" if rid else f"{WORKSPACE_URL}/#job/{job_id}"}
    if act == "repair":
        if run_id is None:
            return {"error": "INVALID_INPUT: run_id is required for action='repair'."}
        run = w.jobs.get_run(run_id=int(run_id), include_history=True)
        kwargs = {"run_id": int(run_id), "rerun_all_failed_tasks": True}
        if run.repair_history:
            ids = [h.id for h in run.repair_history if h.id is not None]
            if ids:
                kwargs["latest_repair_id"] = ids[-1]
        rep = w.jobs.repair_run(**kwargs)
        return {"status": "repair_triggered", "run_id": int(run_id), "repair_id": rep.response.repair_id if rep.response else None, "url": f"{WORKSPACE_URL}/#job/{run.job_id}/run/{run_id}"}
    if act == "cancel":
        if run_id is None:
            return {"error": "INVALID_INPUT: run_id is required for action='cancel'."}
        w.jobs.cancel_run(run_id=int(run_id))
        return {"status": "cancel_requested", "run_id": int(run_id)}
    return {"error": f"INVALID_INPUT: Unsupported action {action!r}."}

# ==================== D. VOLUME FILES & DESTRUCTIVE CLEANUP (2) ===============

@register_tool(
    name="manage_volume_files",
    tier=2,
    description="Manage files inside Unity Catalog Volumes (/Volumes/cat/sch/vol/...) via thread-safe SDK Files API: 'list' or 'read_text' (Tier 1), 'write_text' (Tier 2), 'delete' (Tier 3).",
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "read_text", "write_text", "delete"], "description": "File action."},
            "volume_path": {"type": "string", "description": "Full path starting with '/Volumes/'."},
            "content": {"type": "string", "description": "Text content for action='write_text'."},
            "max_chars": {"type": "integer", "description": "Max characters to read for action='read_text' (default 10000)."},
        },
        "required": ["action", "volume_path"],
    },
)
def tool_manage_volume_files(action: str, volume_path: str, content: str = "", max_chars: int = 10000) -> dict:
    vp = volume_path.strip()
    if not vp.startswith("/Volumes/"):
        return {"error": f"INVALID_INPUT: volume_path must start with '/Volumes/', got {vp!r}."}
    act = action.strip().lower()
    if act == "list":
        entries = [
            {"path": e.path, "name": e.name, "is_dir": bool(e.is_directory), "size_bytes": e.file_size}
            for e in w.files.list_directory_contents(vp)
        ]
        return {"path": vp, "count": len(entries), "entries": entries[:150]}
    if act == "read_text":
        resp = w.files.download(vp)
        raw = resp.contents.read().decode("utf-8", errors="replace") if resp and resp.contents else ""
        return {"path": vp, "total_chars": len(raw), "content": _clip(raw, max(500, min(int(max_chars), 30000)))}
    if act == "write_text":
        data = content.encode("utf-8")
        w.files.upload(vp, io.BytesIO(data), overwrite=True)
        return {"status": "written", "path": vp, "bytes": len(data)}
    if act == "delete":
        w.files.delete(vp)
        return {"status": "deleted", "path": vp}
    return {"error": f"INVALID_INPUT: Unsupported action {action!r}."}

@register_tool(
    name="delete_resource",
    tier=3,
    description="Permanently delete a Databricks resource (job, workspace_object, catalog, schema, table, or volume). ALWAYS requires human approval.",
    parameters={
        "type": "object",
        "properties": {
            "resource_type": {
                "type": "string",
                "enum": ["job", "workspace_object", "catalog", "schema", "table", "volume"],
                "description": "Type of resource to delete.",
            },
            "job_id": {"type": "integer", "description": "Required when resource_type='job'."},
            "path": {"type": "string", "description": "Required when resource_type='workspace_object'."},
            "full_name": {"type": "string", "description": "Required for catalog, schema, table, or volume."},
            "force": {"type": "boolean", "description": "For catalog/schema deletion, force drop even if non-empty (default false)."},
        },
        "required": ["resource_type"],
    },
)
def tool_delete_resource(
    resource_type: str, job_id: int | None = None, path: str = "", full_name: str = "", force: bool = False,
) -> dict:
    if resource_type == "job":
        if job_id is None:
            return {"error": "INVALID_INPUT: job_id is required when resource_type='job'."}
        w.jobs.delete(job_id=int(job_id))
        return {"status": "deleted", "resource_type": "job", "job_id": int(job_id)}
    if resource_type == "workspace_object":
        clean_path = path.strip()
        if not clean_path or clean_path in ("/", "/Users", f"/Users/{CURRENT_USER}"):
            return {"error": f"INVALID_INPUT: Refused to delete protected root path: {clean_path!r}"}
        w.workspace.delete(path=clean_path, recursive=False)
        return {"status": "deleted", "resource_type": "workspace_object", "path": clean_path}
    name = full_name.strip()
    if not name:
        return {"error": f"INVALID_INPUT: full_name is required when resource_type='{resource_type}'."}
    if resource_type == "catalog":
        w.catalogs.delete(name=name, force=bool(force))
        return {"status": "deleted", "resource_type": "catalog", "name": name}
    if resource_type == "schema":
        w.schemas.delete(full_name=name, force=bool(force))
        return {"status": "deleted", "resource_type": "schema", "full_name": name}
    if resource_type == "table":
        w.tables.delete(full_name=name)
        return {"status": "deleted", "resource_type": "table", "full_name": name}
    if resource_type == "volume":
        w.volumes.delete(name=name)
        return {"status": "deleted", "resource_type": "volume", "full_name": name}
    return {"error": f"INVALID_INPUT: Unsupported resource_type: {resource_type}"}

# ------------------------------------------------------------------------------
# 4. Dynamic Policy Evaluation & Structured Tool Executor
# ------------------------------------------------------------------------------
def set_autonomy_mode(mode: str) -> None:
    global AUTONOMY_MODE, POLICY_MODE
    if mode not in POLICY_PRESETS:
        raise ValueError(f"Mode must be one of {list(POLICY_PRESETS)}")
    AUTONOMY_MODE = mode
    POLICY_MODE = dict(POLICY_PRESETS[mode])

def evaluate_policy(tool_name: str, args: dict) -> tuple[int, str]:
    meta = TOOL_REGISTRY.get(tool_name)
    if meta is None:
        return 3, "ask"
    tier = meta["tier"]

    if tool_name == "execute_sql":
        tier = _classify_sql_tier(str(args.get("query", "")))
    elif tool_name == "run_python_pyspark":
        tier = _classify_python_tier(str(args.get("code", "")))
    elif tool_name == "save_notebook":
        target = str(args.get("path", "")).strip()
        if args.get("overwrite") and not target.startswith(SAFE_DRAFT_PREFIX):
            tier = 3
    elif tool_name == "manage_volume_files":
        act = str(args.get("action", "")).lower()
        tier = 1 if act in ("list", "read_text") else (3 if act == "delete" else 2)
    elif tool_name == "databricks_api_request":
        m = str(args.get("method", "GET")).upper()
        p = str(args.get("path", "")).lower()
        if m == "GET":
            tier = 1
        elif m == "DELETE" or any(k in p for k in ("/delete", "/remove", "/revoke")):
            tier = 3
        else:
            tier = 2

    return tier, POLICY_MODE.get(tier, "ask")

def execute_tool(tool_name: str, args: dict) -> str:
    meta = TOOL_REGISTRY.get(tool_name)
    if meta is None:
        return json.dumps(classify_error(tool_name, f"INVALID_INPUT: Unknown tool '{tool_name}'"), indent=2)
    try:
        res = meta["handler"](**args)
        if isinstance(res, dict) and res.get("error"):
            payload = classify_error(tool_name, str(res["error"]))
        elif isinstance(res, dict):
            payload = {"ok": True, **res}
        else:
            payload = {"ok": True, "result": res}
        return _clip(json.dumps(payload, indent=2, default=str), MAX_TOOL_OUTPUT_CHARS)
    except Exception as e:
        return _clip(json.dumps(classify_error(tool_name, f"{type(e).__name__}: {e}"), indent=2), MAX_TOOL_OUTPUT_CHARS)

OPENAI_TOOLS = [m["schema"] for m in TOOL_REGISTRY.values()]

_uc_catalogs = [c.name for c in w.catalogs.list()]
print("=" * 76)
print(f"Cell 5 READY | User: {CURRENT_USER} | Auth: {AUTH_MODE} | Autonomy: {AUTONOMY_MODE.upper()}")
print(f"Workspace URL:        {WORKSPACE_URL}")
print(f"Default Storage Mode: {WORKSPACE_CAPABILITIES['uses_default_storage']}")
print(f"Unity Catalogs:       {_uc_catalogs}")
print(f"Tools Registered:     {len(OPENAI_TOOLS)} (100% workspace coverage via SDK + PySpark + REST)")
print(f"Policy Gate:          {POLICY_MODE}")
print(f"Audit & Lessons Dir:  NVMe -> {VOL_AGENT_ROOT}")
print("=" * 76)

# COMMAND ----------

# Cell 6 - Production Self-Healing Orchestrator (Scoped Retry Lease + lessons.json Self-Improvement + Live Hooks)
import re
import json
import time
import uuid
import requests
from datetime import datetime, timezone
from typing import Any, Callable

AGENT_MAX_STEPS = 18
MAX_SELF_HEAL_ATTEMPTS = 4          # Auto-heal budget for fixable SQL/Python/transient errors per turn
MAX_CONSECUTIVE_TERMINAL_ERRORS = 2 # Halt if model hits 2 consecutive non-fixable errors
MAX_IDENTICAL_TOOL_CALLS = 2        # Block exact duplicate tool calls
MAX_LESSONS_STORED = 25             # Cap persistent lessons injected into system prompt

THINKING_CONFIGS = {
    "none":  {"kw": {"enable_thinking": False}, "max_tokens": 4096},
    "low":   {"kw": {"enable_thinking": True, "reasoning_effort": "low",   "preserve_thinking": True}, "max_tokens": 6144},
    "high":  {"kw": {"enable_thinking": True, "reasoning_effort": "high",  "preserve_thinking": True}, "max_tokens": 10240},
    "xhigh": {"kw": {"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": True}, "max_tokens": 16384},
}
ACTIVE_THINKING_LEVEL = "none"

# ------------------------------------------------------------------------------
# 1. Persistent Self-Improvement Memory (lessons.json on NVMe + Unity Catalog Volume)
# ------------------------------------------------------------------------------
def load_lessons() -> list[dict[str, Any]]:
    if LOCAL_LESSONS_FILE.is_file():
        try:
            data = json.loads(LOCAL_LESSONS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    raw = _vol_download_bytes(VOL_LESSONS_PATH)
    if raw:
        try:
            LOCAL_LESSONS_FILE.write_bytes(raw)
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []

def save_lessons(lessons: list[dict[str, Any]]) -> None:
    trimmed = lessons[-MAX_LESSONS_STORED:]
    raw = json.dumps(trimmed, indent=2).encode("utf-8")
    LOCAL_LESSONS_FILE.write_bytes(raw)
    _vol_upload_bytes(VOL_LESSONS_PATH, raw)

def clear_lessons() -> None:
    save_lessons([])

def _add_lesson_if_new(rule: str, tool_name: str, error_class: str) -> str | None:
    clean = re.sub(r"\s+", " ", rule).strip().strip("-•* ").strip()
    if len(clean) < 15 or len(clean) > 260:
        return None
    lessons = load_lessons()
    norm_new = re.sub(r"[^a-z0-9]+", " ", clean.lower()).strip()
    for existing in lessons:
        norm_old = re.sub(r"[^a-z0-9]+", " ", str(existing.get("rule", "")).lower()).strip()
        if norm_new == norm_old or norm_new in norm_old or norm_old in norm_new:
            return None
    lessons.append({
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "tool": tool_name,
        "error_class": error_class,
        "rule": clean,
    })
    save_lessons(lessons)
    return clean

def _distill_lesson(tool_name: str, failed_errors: list[str], winning_summary: str) -> str | None:
    """Uses local Qwen4 (non-thinking, ~0.3s) to extract one reusable workspace rule after a self-heal."""
    try:
        err_block = "\n".join(f"- {e[:320]}" for e in failed_errors[-3:])
        prompt = (
            f"Tool `{tool_name}` failed with these Databricks workspace error(s):\n{err_block}\n\n"
            f"Then a corrected call succeeded:\n{winning_summary[:350]}\n\n"
            "Write ONE concise, concrete technical rule (max 25 words) to avoid this exact mistake "
            "next time on this Databricks workspace. Output ONLY the single rule sentence."
        )
        resp = requests.post(
            f"{LLM_BASE_URL}/chat/completions",
            json={
                "model": MODEL_ALIAS,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 80,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=30,
        )
        if resp.ok:
            text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            first_line = text.splitlines()[0].strip() if text else ""
            return first_line
    except Exception:
        pass
    return None

# ------------------------------------------------------------------------------
# 2. Dynamic System Prompt (Capabilities + Learned Workspace Lessons)
# ------------------------------------------------------------------------------
def build_system_prompt() -> str:
    lessons = load_lessons()
    lessons_block = ""
    if lessons:
        bullet_lines = "\n".join(f"- {item['rule']}" for item in lessons[-15:])
        lessons_block = f"\nLearned Workspace Lessons (apply automatically to avoid repeat errors):\n{bullet_lines}\n"

    ext_locs = [loc["url"] for loc in WORKSPACE_CAPABILITIES["customer_external_locations"]]
    warehouses = [f"{wh['name']} ({wh['state']})" for wh in WORKSPACE_CAPABILITIES["warehouses"]]

    return f"""You are an autonomous Databricks Operations Engineer running 100% locally inside the user's Databricks workspace.
Workspace URL: {WORKSPACE_URL}
Authenticated User: {CURRENT_USER}
Autonomy Mode: {AUTONOMY_MODE}
Safe Drafts Folder: {SAFE_DRAFT_PREFIX}

Workspace Capabilities (verified live):
- Default Storage Mode: {WORKSPACE_CAPABILITIES['uses_default_storage']} (always leave storage_root empty when creating catalogs)
- Customer External Locations: {ext_locs or 'NONE (never invent s3:// or abfss:// URLs)'}
- SQL Warehouses: {warehouses}
{lessons_block}
Operating Rules:
1. Act autonomously end-to-end: inspect live state, execute constructive steps, verify your output, and reply once the task is complete. Never stop to ask "Want me to proceed?" on Tier 1/2 work.
2. Self-heal fixable errors: if a SQL query or Python snippet returns `FIXABLE_CODE_ERROR`, immediately diagnose the error, fix the code, and retry in the same turn. For complex synthetic data, multi-schema loops, or multi-step SDK tasks, prefer `run_python_pyspark` over brittle nested SQL expressions.
3. Respect terminal errors: if a tool returns `PERMISSION_DENIED` or `TERMINAL_CONFIG`, stop retrying and report the exact blocker concisely.
4. Use `read_notebook` with `search_regex` or `offset_chars` pagination for large notebooks, `profile_table` for large tables, `update_job` to edit existing jobs, and `databricks_api_request` for any specialized Databricks REST endpoint.
5. For notebook edits, default to saving under '{SAFE_DRAFT_PREFIX}/' unless the user explicitly asks to overwrite an existing production path.
6. Keep final answers crisp, concrete, and formatted in Markdown with clickable Databricks UI links whenever available. Never dump raw PII or huge tables."""

# ------------------------------------------------------------------------------
# 3. Thread Persistence (NVMe + SDK Files API Volume Sync)
# ------------------------------------------------------------------------------
def _safe_tid(thread_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", thread_id)[:80] or "default"

def load_thread(thread_id: str) -> dict[str, Any]:
    tid = _safe_tid(thread_id)
    local_p = LOCAL_THREADS_DIR / f"{tid}.json"
    if local_p.is_file():
        state = json.loads(local_p.read_text(encoding="utf-8"))
    else:
        raw = _vol_download_bytes(f"{VOL_AGENT_ROOT}/threads/{tid}.json")
        if raw:
            local_p.write_bytes(raw)
            state = json.loads(raw.decode("utf-8"))
        else:
            state = {
                "thread_id": thread_id,
                "messages": [{"role": "system", "content": build_system_prompt()}],
                "pending_approval": None,
            }

    sys_prompt = build_system_prompt()
    if state.get("messages") and state["messages"][0].get("role") == "system":
        state["messages"][0]["content"] = sys_prompt
    else:
        state["messages"] = [{"role": "system", "content": sys_prompt}] + state.get("messages", [])
    return state

def save_thread(state: dict[str, Any]) -> None:
    tid = _safe_tid(state["thread_id"])
    raw = json.dumps(state, indent=2).encode("utf-8")
    (LOCAL_THREADS_DIR / f"{tid}.json").write_bytes(raw)
    _vol_upload_bytes(f"{VOL_AGENT_ROOT}/threads/{tid}.json", raw)

def reset_thread(thread_id: str = "default") -> None:
    tid = _safe_tid(thread_id)
    local_p = LOCAL_THREADS_DIR / f"{tid}.json"
    if local_p.is_file():
        local_p.unlink()
    try:
        w.files.delete(f"{VOL_AGENT_ROOT}/threads/{tid}.json")
    except Exception:
        pass

# ------------------------------------------------------------------------------
# 4. Local LLM Caller & Envelope / Lease Helpers
# ------------------------------------------------------------------------------
def _resolve_thinking_level(thinking_level: str | None, enable_thinking: bool | None) -> str:
    if thinking_level and thinking_level in THINKING_CONFIGS:
        return thinking_level
    if enable_thinking is not None:
        return "low" if enable_thinking else "none"
    return ACTIVE_THINKING_LEVEL if ACTIVE_THINKING_LEVEL in THINKING_CONFIGS else "none"

def _call_local_llm(
    messages: list[dict],
    thinking_level: str = "none",
    allow_tools: bool = True,
) -> tuple[dict, dict, str]:
    level = thinking_level if thinking_level in THINKING_CONFIGS else "none"
    cfg = THINKING_CONFIGS[level]
    payload: dict[str, Any] = {
        "model": MODEL_ALIAS,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": cfg["max_tokens"],
        "chat_template_kwargs": dict(cfg["kw"]),
    }
    if allow_tools:
        payload["tools"] = OPENAI_TOOLS
        payload["tool_choice"] = "auto"

    t0 = time.monotonic()
    resp = requests.post(f"{LLM_BASE_URL}/chat/completions", json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    elapsed = time.monotonic() - t0

    usage = data.get("usage", {})
    out_toks = usage.get("completion_tokens", 0)
    msg = data["choices"][0]["message"]
    reasoning = (msg.get("reasoning_content") or "").strip()
    stats = {
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": out_toks,
        "tps": round(out_toks / max(elapsed, 0.001), 1),
        "thinking_level": level,
    }
    return msg, stats, reasoning

def _parse_args(raw_args: Any) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}

def _inspect_tool_envelope(output_str: str) -> dict[str, Any]:
    try:
        obj = json.loads(output_str)
        if isinstance(obj, dict):
            ok = not (obj.get("ok") is False or bool(obj.get("error")))
            return {
                "ok": ok,
                "self_heal": bool(obj.get("self_heal", False)),
                "retryable": bool(obj.get("retryable", False)),
                "error_class": str(obj.get("error_class", "" if ok else "ERROR")),
                "error": str(obj.get("error", "")),
            }
    except Exception:
        pass
    return {"ok": True, "self_heal": False, "retryable": True, "error_class": "", "error": ""}

def _lease_allows(lease: dict[str, Any] | None, tool_name: str, tier: int, args: dict) -> bool:
    """Allows approved actions to self-heal fixable errors without re-prompting, while blocking escalation."""
    if not lease or lease.get("remaining", 0) <= 0:
        return False
    # Never allow privilege escalation or switching to delete_resource
    if tool_name == "delete_resource" or tier > lease["tier"]:
        return False
    same_tool = tool_name == lease["tool_name"]
    sql_to_pyspark = (lease["tool_name"] == "execute_sql" and tool_name == "run_python_pyspark" and tier <= 2)
    if not (same_tool or sql_to_pyspark):
        return False
    # If the approved call was non-destructive, block any retry that introduces destructive SQL/Python verbs
    if not lease.get("was_destructive", False) and tier >= 3:
        return False
    return True

def _emit(on_event: Callable[[dict], None] | None, event: dict[str, Any]) -> None:
    if on_event is not None:
        try:
            on_event(event)
        except Exception:
            pass

# ------------------------------------------------------------------------------
# 5. Core Self-Healing Loop, run_agent() & resume_approval()
# ------------------------------------------------------------------------------
def _finalize_without_tools(
    state: dict[str, Any],
    reason: str,
    trace: list[dict],
    thoughts: list[str],
    lessons_learned: list[str],
    thinking_level: str,
) -> dict[str, Any]:
    state["messages"].append({
        "role": "system",
        "content": (
            f"CIRCUIT BREAKER ({reason}). Tools are disabled for this final reply. "
            "Summarize what succeeded and/or the exact error clearly, with one concrete next step."
        ),
    })
    assistant_msg, stats, reasoning = _call_local_llm(state["messages"], thinking_level=thinking_level, allow_tools=False)
    if reasoning:
        thoughts.append(reasoning)
    reply = (assistant_msg.get("content") or "").strip()
    state["messages"].append({"role": "assistant", "content": reply})
    save_thread(state)
    return {
        "status": "completed",
        "thread_id": state["thread_id"],
        "reply": reply,
        "trace": trace,
        "thoughts": thoughts,
        "lessons_learned": lessons_learned,
        "last_llm_stats": stats,
        "circuit_breaker": reason,
    }

def _run_loop(
    state: dict[str, Any],
    actor: str,
    thinking_level: str,
    on_event: Callable[[dict], None] | None = None,
    initial_trace: list[dict] | None = None,
    initial_failures: dict[str, list[str]] | None = None,
    heal_lease: dict[str, Any] | None = None,
    start_breaker_reason: str = "",
) -> dict[str, Any]:
    trace: list[dict[str, Any]] = list(initial_trace or [])
    thoughts: list[str] = []
    lessons_learned: list[str] = []
    tool_failures: dict[str, list[str]] = {k: list(v) for k, v in (initial_failures or {}).items()}

    if start_breaker_reason:
        return _finalize_without_tools(state, start_breaker_reason, trace, thoughts, lessons_learned, thinking_level)

    heal_attempts = 0
    consecutive_terminal_errors = 0
    seen_calls: dict[str, int] = {}

    for step in range(1, AGENT_MAX_STEPS + 1):
        _emit(on_event, {"type": "llm_step", "step": step, "thinking_level": thinking_level})
        assistant_msg, stats, reasoning = _call_local_llm(state["messages"], thinking_level=thinking_level, allow_tools=True)
        if reasoning:
            thoughts.append(reasoning)

        stored_msg: dict[str, Any] = {"role": "assistant", "content": assistant_msg.get("content") or ""}
        tool_calls = assistant_msg.get("tool_calls") or []
        if tool_calls:
            stored_msg["tool_calls"] = tool_calls
        state["messages"].append(stored_msg)

        if not tool_calls:
            save_thread(state)
            return {
                "status": "completed",
                "thread_id": state["thread_id"],
                "reply": (assistant_msg.get("content") or "").strip(),
                "trace": trace,
                "thoughts": thoughts,
                "lessons_learned": lessons_learned,
                "last_llm_stats": stats,
            }

        breaker_reason = ""
        for idx, tc in enumerate(tool_calls):
            fn_name = tc["function"]["name"]
            args = _parse_args(tc["function"].get("arguments"))
            call_sig = f"{fn_name}:{json.dumps(args, sort_keys=True)}"
            seen_calls[call_sig] = seen_calls.get(call_sig, 0) + 1

            if seen_calls[call_sig] > MAX_IDENTICAL_TOOL_CALLS:
                dup_msg = json.dumps({
                    "ok": False, "error_class": "LOOP_BLOCKED", "retryable": False, "self_heal": False,
                    "error": f"Blocked repeated identical call to {fn_name}. Change approach or report to user.",
                })
                state["messages"].append({"role": "tool", "tool_call_id": tc["id"], "content": dup_msg})
                breaker_reason = f"duplicate call loop on {fn_name}"
                continue

            tier, decision = evaluate_policy(fn_name, args)
            approver_tag = "auto"

            # Check Scoped Self-Heal Lease before prompting user again
            if decision == "ask" and _lease_allows(heal_lease, fn_name, tier, args):
                decision = "auto"
                approver_tag = "self_heal_lease"
                heal_lease["remaining"] -= 1

            if decision == "ask":
                approval_id = str(uuid.uuid4())[:8]
                state["pending_approval"] = {
                    "approval_id": approval_id,
                    "tool_call_id": tc["id"],
                    "tool_name": fn_name,
                    "tier": tier,
                    "arguments": args,
                    "remaining_tool_calls": tool_calls[idx + 1:],
                    "actor": actor,
                    "thinking_level": thinking_level,
                    "prior_failures": tool_failures,
                }
                save_thread(state)
                log_audit(state["thread_id"], actor, fn_name, tier, args, status="pending_approval")
                return {
                    "status": "awaiting_approval",
                    "thread_id": state["thread_id"],
                    "pending_action": {
                        "approval_id": approval_id,
                        "tool_name": fn_name,
                        "tier": tier,
                        "arguments": args,
                    },
                    "trace": trace,
                    "thoughts": thoughts,
                    "lessons_learned": lessons_learned,
                }

            _emit(on_event, {"type": "tool_start", "tool": fn_name, "tier": tier, "step": step})
            t_start = time.monotonic()
            output_str = execute_tool(fn_name, args)
            dt = round(time.monotonic() - t_start, 2)

            env = _inspect_tool_envelope(output_str)
            log_audit(state["thread_id"], actor, fn_name, tier, args, status="executed", approver=approver_tag, summary=output_str)
            trace.append({
                "step": step, "tool": fn_name, "tier": tier, "sec": dt,
                "ok": env["ok"], "error_class": env["error_class"],
                "via_lease": (approver_tag == "self_heal_lease"),
            })
            state["messages"].append({"role": "tool", "tool_call_id": tc["id"], "content": output_str})

            if env["ok"]:
                consecutive_terminal_errors = 0
                # If this tool (or SQL->PySpark fallback) just succeeded after prior fixable errors, distill a lesson!
                prior_errs = tool_failures.pop(fn_name, [])
                if not prior_errs and fn_name == "run_python_pyspark" and "execute_sql" in tool_failures:
                    prior_errs = tool_failures.pop("execute_sql", [])
                if prior_errs:
                    raw_rule = _distill_lesson(fn_name, prior_errs, output_str)
                    if raw_rule:
                        saved_rule = _add_lesson_if_new(raw_rule, fn_name, "SELF_HEALED")
                        if saved_rule:
                            lessons_learned.append(saved_rule)
                            # Refresh system prompt immediately for subsequent steps
                            state["messages"][0]["content"] = build_system_prompt()
                            _emit(on_event, {"type": "lesson_learned", "lesson": saved_rule})
            else:
                if env["self_heal"] and heal_attempts < MAX_SELF_HEAL_ATTEMPTS:
                    heal_attempts += 1
                    tool_failures.setdefault(fn_name, []).append(env["error"])
                    _emit(on_event, {
                        "type": "self_heal",
                        "tool": fn_name,
                        "attempt": heal_attempts,
                        "max_attempts": MAX_SELF_HEAL_ATTEMPTS,
                        "error_class": env["error_class"],
                    })
                else:
                    consecutive_terminal_errors += 1
                    if tier >= 2 or consecutive_terminal_errors >= MAX_CONSECUTIVE_TERMINAL_ERRORS or heal_attempts >= MAX_SELF_HEAL_ATTEMPTS:
                        breaker_reason = f"{fn_name} stopped ({env['error_class'] or 'MAX_HEALS'})"

        if breaker_reason:
            return _finalize_without_tools(state, breaker_reason, trace, thoughts, lessons_learned, thinking_level)

    return _finalize_without_tools(state, f"reached max {AGENT_MAX_STEPS} tool steps", trace, thoughts, lessons_learned, thinking_level)

def run_agent(
    message: str,
    thread_id: str = "default",
    actor: str = CURRENT_USER,
    thinking_level: str | None = None,
    enable_thinking: bool | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> dict[str, Any]:
    """Primary entrypoint for both Phase 1 Chat UI and Phase 2 MS Teams Adapter."""
    state = load_thread(thread_id)
    if state.get("pending_approval") is not None:
        return {
            "status": "awaiting_approval",
            "thread_id": thread_id,
            "pending_action": {
                k: state["pending_approval"][k]
                for k in ("approval_id", "tool_name", "tier", "arguments")
            },
            "note": "An action is already awaiting approval on this thread. Approve or reject it first.",
        }

    level = _resolve_thinking_level(thinking_level, enable_thinking)
    state["messages"].append({"role": "user", "content": message})
    return _run_loop(state, actor=actor, thinking_level=level, on_event=on_event)

def resume_approval(
    thread_id: str,
    approval_id: str,
    approved: bool,
    approver: str = CURRENT_USER,
    on_event: Callable[[dict], None] | None = None,
) -> dict[str, Any]:
    """Resumes a paused thread after Human-in-the-Loop approval or rejection (with Scoped Self-Heal Lease)."""
    state = load_thread(thread_id)
    pending = state.get("pending_approval")
    if not pending or pending["approval_id"] != approval_id:
        return {"status": "error", "reply": f"No matching pending approval '{approval_id}' on thread '{thread_id}'."}

    fn_name = pending["tool_name"]
    args = pending["arguments"]
    tier = pending["tier"]
    thinking_level = pending.get("thinking_level", ACTIVE_THINKING_LEVEL)
    prior_failures: dict[str, list[str]] = dict(pending.get("prior_failures") or {})

    breaker_reason = ""
    heal_lease: dict[str, Any] | None = None
    initial_trace: list[dict[str, Any]] = []

    if approved:
        _emit(on_event, {"type": "tool_start", "tool": fn_name, "tier": tier, "step": 0})
        t_start = time.monotonic()
        output_str = execute_tool(fn_name, args)
        dt = round(time.monotonic() - t_start, 2)
        env = _inspect_tool_envelope(output_str)

        log_audit(thread_id, pending["actor"], fn_name, tier, args, status="approved_and_executed", approver=approver, summary=output_str)
        initial_trace.append({"step": 0, "tool": fn_name, "tier": tier, "sec": dt, "ok": env["ok"], "error_class": env["error_class"]})

        if not env["ok"]:
            if env["self_heal"]:
                # Grant a scoped self-heal lease so the approved action can fix syntax/SQL errors without re-asking
                prior_failures.setdefault(fn_name, []).append(env["error"])
                heal_lease = {
                    "tool_name": fn_name,
                    "tier": tier,
                    "was_destructive": (tier >= 3),
                    "remaining": 3,
                }
                _emit(on_event, {
                    "type": "self_heal", "tool": fn_name, "attempt": 1,
                    "max_attempts": 3, "error_class": env["error_class"],
                })
            else:
                breaker_reason = f"approved tool {fn_name} returned terminal error ({env['error_class']})"
    else:
        output_str = json.dumps({"ok": False, "status": "rejected_by_human", "retryable": False, "self_heal": False, "message": f"User {approver} rejected {fn_name}."})
        log_audit(thread_id, pending["actor"], fn_name, tier, args, status="rejected", approver=approver)
        breaker_reason = f"user rejected {fn_name}"

    state["messages"].append({"role": "tool", "tool_call_id": pending["tool_call_id"], "content": output_str})
    remaining = pending.get("remaining_tool_calls") or []
    state["pending_approval"] = None

    for idx, tc in enumerate(remaining):
        r_name = tc["function"]["name"]
        r_args = _parse_args(tc["function"].get("arguments"))
        r_tier, r_dec = evaluate_policy(r_name, r_args)
        if not approved or breaker_reason:
            state["messages"].append({
                "role": "tool", "tool_call_id": tc["id"],
                "content": json.dumps({"ok": False, "status": "skipped", "reason": "Prior action stopped or rejected."}),
            })
            continue
        if r_dec == "ask" and _lease_allows(heal_lease, r_name, r_tier, r_args):
            r_dec = "auto"
            heal_lease["remaining"] -= 1
        if r_dec == "ask":
            new_id = str(uuid.uuid4())[:8]
            state["pending_approval"] = {
                "approval_id": new_id, "tool_call_id": tc["id"], "tool_name": r_name,
                "tier": r_tier, "arguments": r_args, "remaining_tool_calls": remaining[idx + 1:],
                "actor": pending["actor"], "thinking_level": thinking_level, "prior_failures": prior_failures,
            }
            save_thread(state)
            log_audit(thread_id, pending["actor"], r_name, r_tier, r_args, status="pending_approval")
            return {
                "status": "awaiting_approval", "thread_id": thread_id,
                "pending_action": {"approval_id": new_id, "tool_name": r_name, "tier": r_tier, "arguments": r_args},
                "trace": initial_trace,
            }
        t_r = time.monotonic()
        r_out = execute_tool(r_name, r_args)
        r_env = _inspect_tool_envelope(r_out)
        log_audit(thread_id, pending["actor"], r_name, r_tier, r_args, status="executed", approver="auto", summary=r_out)
        initial_trace.append({"step": 0, "tool": r_name, "tier": r_tier, "sec": round(time.monotonic() - t_r, 2), "ok": r_env["ok"], "error_class": r_env["error_class"]})
        state["messages"].append({"role": "tool", "tool_call_id": tc["id"], "content": r_out})

    return _run_loop(
        state,
        actor=pending["actor"],
        thinking_level=thinking_level,
        on_event=on_event,
        initial_trace=initial_trace,
        initial_failures=prior_failures,
        heal_lease=heal_lease,
        start_breaker_reason=breaker_reason,
    )

print("=" * 76)
print(f"Cell 6 Self-Healing Orchestrator READY | {len(OPENAI_TOOLS)} tools | Autonomy: {AUTONOMY_MODE.upper()}")
print(f"Self-Heal Budget:  {MAX_SELF_HEAL_ATTEMPTS} fixes/turn | Scoped Approval Lease: ON")
print(f"Lessons Loaded:    {len(load_lessons())} (Volume: {VOL_LESSONS_PATH})")
print("=" * 76)

# COMMAND ----------

# Cell 7 - Channel-Agnostic Agent Gateway (Shared Core for Telegram Now & MS Teams Later)
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

# ------------------------------------------------------------------------------
# 1. Normalized Channel Contracts (Transport-Agnostic)
# ------------------------------------------------------------------------------
@dataclass
class ApprovalCard:
    approval_id: str
    tool_name: str
    tier: int
    arguments: dict[str, Any]

    def pretty_args(self, max_chars: int = 1200) -> str:
        raw = json.dumps(self.arguments, indent=2, default=str)
        return raw if len(raw) <= max_chars else raw[:max_chars] + "\n... [truncated]"

    def to_adaptive_card(self) -> dict[str, Any]:
        """Ready-to-send MS Teams Adaptive Card v1.5 payload (for future Teams adapter)."""
        return {
            "type": "AdaptiveCard",
            "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
            "version": "1.5",
            "body": [
                {
                    "type": "TextBlock",
                    "text": f"Approval Required [Tier {self.tier}]",
                    "weight": "Bolder",
                    "color": "Warning",
                    "size": "Medium",
                },
                {
                    "type": "TextBlock",
                    "text": f"Tool: `{self.tool_name}` (ID: `{self.approval_id}`)",
                    "wrap": True,
                },
                {
                    "type": "CodeBlock",
                    "codeSnippet": self.pretty_args(1500),
                    "language": "JSON",
                },
            ],
            "actions": [
                {
                    "type": "Action.Submit",
                    "title": "Approve Action",
                    "style": "positive",
                    "data": {"action": "approval", "approval_id": self.approval_id, "approved": True},
                },
                {
                    "type": "Action.Submit",
                    "title": "Reject",
                    "style": "destructive",
                    "data": {"action": "approval", "approval_id": self.approval_id, "approved": False},
                },
            ],
        }


@dataclass
class IncomingMessage:
    channel: str                  # e.g. "telegram", "teams", "web"
    conversation_id: str          # chat_id (Telegram) or conversation.id (Teams)
    user_id: str                  # numeric user id (Telegram) or aadObjectId (Teams)
    user_name: str                # display handle / email for audit log
    text: str


@dataclass
class ChannelReply:
    text: str
    meta: str = ""
    approval_card: ApprovalCard | None = None
    lessons_learned: list[str] = field(default_factory=list)
    status: str = "completed"


# ------------------------------------------------------------------------------
# 2. Shared Gateway (Commands, Concurrency Locks, Audit Attribution, Agent Calls)
# ------------------------------------------------------------------------------
class AgentChannelGateway:
    def __init__(self) -> None:
        self._locks_guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._thread_thinking: dict[str, str] = {}

    def _namespaced_tid(self, channel: str, conversation_id: str) -> str:
        return f"{channel}_{conversation_id}"

    def _get_lock(self, tid: str) -> threading.Lock:
        with self._locks_guard:
            if tid not in self._thread_locks:
                self._thread_locks[tid] = threading.Lock()
            return self._thread_locks[tid]

    def _get_thinking(self, tid: str) -> str:
        return self._thread_thinking.get(tid, ACTIVE_THINKING_LEVEL)

    def _format_trace(self, trace: list[dict]) -> str:
        if not trace:
            return ""
        return " -> ".join(f"{t['tool']} {'ok' if t.get('ok', True) else 'heal'} ({t['sec']}s)" for t in trace)

    def _build_reply(self, res: dict[str, Any]) -> ChannelReply:
        lessons = res.get("lessons_learned") or []
        trace_str = self._format_trace(res.get("trace") or [])

        if res.get("status") == "awaiting_approval":
            act = res["pending_action"]
            card = ApprovalCard(
                approval_id=act["approval_id"],
                tool_name=act["tool_name"],
                tier=int(act["tier"]),
                arguments=act.get("arguments") or {},
            )
            note = res.get("note") or "Action paused for human approval."
            return ChannelReply(
                text=note,
                meta=trace_str,
                approval_card=card,
                lessons_learned=lessons,
                status="awaiting_approval",
            )

        meta_parts = []
        if trace_str:
            meta_parts.append(f"Tools: {trace_str}")
        if res.get("last_llm_stats"):
            s = res["last_llm_stats"]
            meta_parts.append(f"{s['completion_tokens']} tok @ {s['tps']} tok/s | think={s.get('thinking_level', 'none')}")
        if res.get("circuit_breaker"):
            meta_parts.append(f"Breaker: {res['circuit_breaker']}")

        return ChannelReply(
            text=(res.get("reply") or json.dumps(res, indent=2)).strip(),
            meta=" | ".join(meta_parts),
            lessons_learned=lessons,
            status=res.get("status", "completed"),
        )

    def _handle_command(self, tid: str, text: str) -> ChannelReply | None:
        parts = text.strip().split()
        if not parts or not parts[0].startswith("/"):
            return None
        # Strip optional @BotUsername suffix in Telegram commands (e.g. /status@mybot)
        cmd = parts[0].split("@")[0].lower()
        arg = parts[1].lower() if len(parts) > 1 else ""

        if cmd in ("/start", "/help"):
            return ChannelReply(
                text=(
                    f"Databricks Ops Agent ready ({MODEL_ALIAS}, {len(OPENAI_TOOLS)} tools).\n\n"
                    "Commands:\n"
                    "- /status : workspace, mode, thinking level & lessons count\n"
                    "- /mode auto | strict : switch autonomy level\n"
                    "- /think off | low | high | xhigh : set reasoning effort\n"
                    "- /lessons : view learned workspace rules\n"
                    "- /new : start a fresh conversation thread\n\n"
                    "Send any Databricks request to begin."
                )
            )

        if cmd in ("/new", "/reset"):
            reset_thread(tid)
            return ChannelReply(text="Started a fresh conversation thread.")

        if cmd == "/status":
            state = load_thread(tid)
            pending = state.get("pending_approval")
            pending_txt = f"{pending['tool_name']} (ID {pending['approval_id']})" if pending else "None"
            return ChannelReply(
                text=(
                    f"Model: {MODEL_ALIAS}\n"
                    f"Workspace: {WORKSPACE_URL}\n"
                    f"User: {CURRENT_USER} ({AUTH_MODE})\n"
                    f"Autonomy Mode: {AUTONOMY_MODE.upper()} {POLICY_MODE}\n"
                    f"Thinking Level: {self._get_thinking(tid)}\n"
                    f"Tools Active: {len(OPENAI_TOOLS)}\n"
                    f"Lessons Saved: {len(load_lessons())}\n"
                    f"Pending Approval: {pending_txt}"
                )
            )

        if cmd == "/mode":
            if arg in ("auto", "autonomous"):
                set_autonomy_mode("autonomous")
                return ChannelReply(text=f"Switched to AUTONOMOUS mode. Policy: {POLICY_MODE}")
            if arg == "strict":
                set_autonomy_mode("strict")
                return ChannelReply(text=f"Switched to STRICT mode. Policy: {POLICY_MODE}")
            return ChannelReply(text=f"Current mode: {AUTONOMY_MODE.upper()}. Usage: /mode auto | /mode strict")

        if cmd == "/think":
            alias = {"off": "none", "none": "none", "low": "low", "high": "high", "xhigh": "xhigh"}
            if arg in alias:
                self._thread_thinking[tid] = alias[arg]
                return ChannelReply(text=f"Thinking level set to: {alias[arg]}")
            return ChannelReply(text=f"Current thinking level: {self._get_thinking(tid)}. Usage: /think off | low | high | xhigh")

        if cmd == "/lessons":
            lessons = load_lessons()
            if not lessons:
                return ChannelReply(text="No workspace lessons saved yet — learned automatically after self-healed fixes.")
            lines = [f"{i+1}. [{l.get('tool', '')}] {l.get('rule', '')}" for i, l in enumerate(lessons[-15:])]
            return ChannelReply(text="Learned Workspace Lessons:\n" + "\n".join(lines))

        return None

    def handle_message(
        self,
        msg: IncomingMessage,
        on_event: Callable[[dict], None] | None = None,
    ) -> ChannelReply:
        tid = self._namespaced_tid(msg.channel, msg.conversation_id)
        text = (msg.text or "").strip()
        if not text:
            return ChannelReply(text="Empty message ignored.")

        lock = self._get_lock(tid)
        with lock:
            cmd_reply = self._handle_command(tid, text)
            if cmd_reply is not None:
                return cmd_reply

            actor = f"{msg.channel}:{msg.user_name or msg.user_id}"
            res = run_agent(
                text,
                thread_id=tid,
                actor=actor,
                thinking_level=self._get_thinking(tid),
                on_event=on_event,
            )
            return self._build_reply(res)

    def handle_approval(
        self,
        channel: str,
        conversation_id: str,
        user_id: str,
        user_name: str,
        approval_id: str,
        approved: bool,
        on_event: Callable[[dict], None] | None = None,
    ) -> ChannelReply:
        tid = self._namespaced_tid(channel, conversation_id)
        lock = self._get_lock(tid)
        with lock:
            approver = f"{channel}:{user_name or user_id}"
            res = resume_approval(
                thread_id=tid,
                approval_id=approval_id,
                approved=approved,
                approver=approver,
                on_event=on_event,
            )
            return self._build_reply(res)


gateway = AgentChannelGateway()

# Built-in smoke test (verifies channel-agnostic routing with zero external network calls)
_test = gateway.handle_message(
    IncomingMessage(channel="smoke_test", conversation_id="0", user_id="0", user_name=CURRENT_USER, text="/status")
)
print("=" * 76)
print("Cell 7 Channel-Agnostic Gateway READY (Telegram + future MS Teams compatible)")
print("-" * 76)
print(_test.text)
print("=" * 76)

# COMMAND ----------

# Cell 8 - Thin Telegram Adapter (Long Polling -> Cell 7 AgentChannelGateway)
# Swappable with an MS Teams Adapter later with zero changes to Cells 1-7.
# Includes:
#   1. message_thread_id / topic preservation across messages, live status edits, callbacks & approvals
#   2. Markdown -> Telegram HTML formatter (tables as monospace blocks) with safe plain-text fallback
import re
import html
import time
import threading
import requests
from typing import Any

# ------------------------------------------------------------------------------
# 1. Configuration (Replace with your @BotFather token & @userinfobot numeric ID)
# ------------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = load_secret("TELEGRAM_BOT_TOKEN", "PASTE_YOUR_BOT_TOKEN_HERE")
_allowed_ids_raw = load_secret("ALLOWED_TELEGRAM_USER_IDS", "")
ALLOWED_TELEGRAM_USER_IDS: set[int] = {
    int(x.strip()) for x in _allowed_ids_raw.split(",") if x.strip().isdigit()
}  # Or set directly locally, e.g. {123456789}

TG_API_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN.strip()}"
TG_POLL_TIMEOUT = 25
TG_MAX_MSG_LEN = 4000

# Stop any previously running poller cleanly if this cell is re-run
if "_tg_stop_event" in globals() and isinstance(_tg_stop_event, threading.Event):
    _tg_stop_event.set()
    if "_tg_thread" in globals() and _tg_thread.is_alive():
        _tg_thread.join(timeout=3)

_tg_stop_event = threading.Event()
_TOPIC_CACHE: dict[tuple[int, int], int] = {}

# ------------------------------------------------------------------------------
# 2. Minimal Telegram Bot API Helpers (Topic-Aware + HTML Formatter + Fallback)
# ------------------------------------------------------------------------------
def _extract_thread_id(msg: dict[str, Any]) -> int | None:
    tid = msg.get("message_thread_id")
    if tid is not None:
        return int(tid)
    reply = msg.get("reply_to_message") or {}
    if reply.get("forum_topic_created"):
        return reply.get("message_id")
    return reply.get("message_thread_id")

def _conv_key(chat_id: int, thread_id: int | None) -> str:
    return f"{chat_id}:{thread_id}" if thread_id is not None else f"{chat_id}:main"

def _tg_call(method: str, payload: dict[str, Any] | None = None, timeout: int = 35) -> dict[str, Any]:
    resp = requests.post(f"{TG_API_BASE}/{method}", json=payload or {}, timeout=timeout)
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API {method} failed: {data.get('description', resp.text)}")
    return data["result"]

def _format_tables_to_pre(text: str) -> str:
    sep_re = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\$")
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and "|" in lines[i] and sep_re.match(lines[i + 1].strip()):
            tbl = [lines[i]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                tbl.append(lines[i])
                i += 1
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in tbl]
            col_count = max(len(r) for r in rows)
            widths = [
                max(len(r[c]) if c < len(r) else 0 for r in rows)
                for c in range(col_count)
            ]
            fmt_rows = [
                " | ".join((r[c] if c < len(r) else "").ljust(widths[c]) for c in range(col_count))
                for r in rows
            ]
            out.append("```text\n" + "\n".join(fmt_rows) + "\n```")
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)

def _markdown_to_telegram_html(text: str) -> str:
    src = _format_tables_to_pre(text or "")
    placeholders: list[str] = []

    def _stash(raw_html: str) -> str:
        key = f"ZZZTGPLACEHOLDER{len(placeholders)}ZZZ"
        placeholders.append(raw_html)
        return key

    # 1. Fenced code blocks -> <pre><code>...</code></pre>
    src = re.sub(
        r"```[a-zA-Z0-9_-]*\n(.*?)```",
        lambda m: _stash(f"<pre><code>{html.escape(m.group(1).strip())}</code></pre>"),
        src,
        flags=re.DOTALL,
    )
    # 2. Inline code -> <code>...</code>
    src = re.sub(
        r"`([^`\n]+)`",
        lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"),
        src,
    )

    escaped = html.escape(src)
    escaped = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", escaped, flags=re.MULTILINE)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"<i>\1</i>", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r'<a href="\2">\1</a>', escaped)
    escaped = re.sub(r"^&gt;\s?(.*)$", r"<blockquote>\1</blockquote>", escaped, flags=re.MULTILINE)
    escaped = re.sub(r"</blockquote>\n<blockquote>", "\n", escaped)

    for idx, block in enumerate(placeholders):
        escaped = escaped.replace(f"ZZZTGPLACEHOLDER{idx}ZZZ", block)
    return escaped.strip()

def _split_tg_chunks(text: str, limit: int = TG_MAX_MSG_LEN) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            split_at = text.rfind("\n", start, end)
            if split_at > start + 200:
                end = split_at
        chunks.append(text[start:end])
        start = end
    return chunks

def _tg_send_text(
    chat_id: int,
    text: str,
    reply_markup: dict | None = None,
    message_thread_id: int | None = None,
    use_html: bool = True,
) -> int | None:
    payload_text = _markdown_to_telegram_html(text) if use_html else text
    chunks = _split_tg_chunks(payload_text, TG_MAX_MSG_LEN)
    last_id = None

    for idx, chunk in enumerate(chunks):
        body: dict[str, Any] = {
            "chat_id": chat_id,
            "text": chunk,
            "disable_web_page_preview": True,
        }
        if use_html:
            body["parse_mode"] = "HTML"
        if message_thread_id is not None:
            body["message_thread_id"] = int(message_thread_id)
        if reply_markup and idx == len(chunks) - 1:
            body["reply_markup"] = reply_markup
        try:
            res = _tg_call("sendMessage", body)
        except Exception:
            plain_chunks = _split_tg_chunks(text, TG_MAX_MSG_LEN)
            for p_idx, p_chunk in enumerate(plain_chunks):
                fb: dict[str, Any] = {
                    "chat_id": chat_id,
                    "text": p_chunk,
                    "disable_web_page_preview": True,
                }
                if message_thread_id is not None:
                    fb["message_thread_id"] = int(message_thread_id)
                if reply_markup and p_idx == len(plain_chunks) - 1:
                    fb["reply_markup"] = reply_markup
                res = _tg_call("sendMessage", fb)
                last_id = res.get("message_id")
            return last_id
        last_id = res.get("message_id")
    return last_id

def _tg_edit_text(
    chat_id: int,
    message_id: int,
    text: str,
    reply_markup: dict | None = None,
    message_thread_id: int | None = None,
) -> None:
    body: dict[str, Any] = {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text[:TG_MAX_MSG_LEN],
        "disable_web_page_preview": True,
    }
    if message_thread_id is not None:
        body["message_thread_id"] = int(message_thread_id)
    if reply_markup is not None:
        body["reply_markup"] = reply_markup
    try:
        _tg_call("editMessageText", body)
    except Exception:
        pass

def _tg_clear_buttons(chat_id: int, message_id: int) -> None:
    try:
        _tg_call(
            "editMessageReplyMarkup",
            {"chat_id": chat_id, "message_id": message_id, "reply_markup": {"inline_keyboard": []}},
        )
    except Exception:
        pass

def _tg_answer_callback(callback_query_id: str, text: str = "") -> None:
    try:
        _tg_call("answerCallbackQuery", {"callback_query_id": callback_query_id, "text": text[:190]})
    except Exception:
        pass

# ------------------------------------------------------------------------------
# 3. Render ChannelReply -> Telegram Messages & Inline Approval Keyboard
# ------------------------------------------------------------------------------
def _deliver_reply(
    chat_id: int,
    status_msg_id: int | None,
    reply: ChannelReply,
    message_thread_id: int | None = None,
) -> None:
    if status_msg_id:
        try:
            _tg_call("deleteMessage", {"chat_id": chat_id, "message_id": status_msg_id})
        except Exception:
            pass

    if reply.approval_card:
        card = reply.approval_card
        body = (
            f"**APPROVAL REQUIRED [Tier {card.tier}]**\n"
            f"Tool: `{card.tool_name}` (ID: `{card.approval_id}`)\n\n"
            f"```json\n{card.pretty_args(2200)}\n```"
        )
        if reply.meta:
            body += f"\n\n`{reply.meta}`"
        keyboard = {
            "inline_keyboard": [[
                {"text": "Approve Action", "callback_data": f"appr:1:{card.approval_id}"},
                {"text": "Reject",         "callback_data": f"appr:0:{card.approval_id}"},
            ]]
        }
        _tg_send_text(
            chat_id,
            body,
            reply_markup=keyboard,
            message_thread_id=message_thread_id,
            use_html=True,
        )
        return

    parts = []
    if reply.lessons_learned:
        rules = "\n".join(f"- {r}" for r in reply.lessons_learned)
        parts.append(f"**Saved Workspace Rule:**\n{rules}")
    parts.append(reply.text)
    if reply.meta:
        parts.append(f"`{reply.meta}`")
    _tg_send_text(
        chat_id,
        "\n\n".join(parts),
        message_thread_id=message_thread_id,
        use_html=True,
    )

def _make_live_status_hook(
    chat_id: int,
    status_msg_id: int | None,
    message_thread_id: int | None = None,
):
    last_edit = [0.0]

    def _on_event(ev: dict) -> None:
        if not status_msg_id:
            return
        now = time.monotonic()
        if now - last_edit[0] < 1.2:
            return
        etype = ev.get("type")
        if etype == "llm_step":
            txt = f"Step {ev['step']}: Thinking ({ev['thinking_level']})..."
        elif etype == "tool_start":
            txt = f"Running {ev['tool']} [Tier {ev['tier']}]..."
        elif etype == "self_heal":
            txt = f"Self-healing {ev['tool']} ({ev['error_class']}) — retry {ev['attempt']}/{ev['max_attempts']}..."
        elif etype == "lesson_learned":
            txt = "Saved new workspace lesson to Volume..."
        else:
            return
        last_edit[0] = now
        _tg_edit_text(chat_id, status_msg_id, txt, message_thread_id=message_thread_id)

    return _on_event

# ------------------------------------------------------------------------------
# 4. Update Handlers (Messages + Inline Button Callbacks)
# ------------------------------------------------------------------------------
def _process_message(msg: dict[str, Any]) -> None:
    chat_id = msg["chat"]["id"]
    sender = msg.get("from") or {}
    user_id = int(sender.get("id", 0))
    user_name = sender.get("username") or sender.get("first_name") or str(user_id)
    text = (msg.get("text") or "").strip()
    thread_id = _extract_thread_id(msg)

    if not text:
        return

    if ALLOWED_TELEGRAM_USER_IDS and user_id not in ALLOWED_TELEGRAM_USER_IDS:
        print(f"[Telegram] Blocked unauthorized user_id={user_id} (@{user_name})")
        _tg_send_text(
            chat_id,
            f"Unauthorized (your user_id={user_id} is not in ALLOWED_TELEGRAM_USER_IDS).",
            message_thread_id=thread_id,
            use_html=False,
        )
        return

    if thread_id is not None:
        _TOPIC_CACHE[(int(chat_id), user_id)] = thread_id

    conv_id = _conv_key(chat_id, thread_id)
    is_cmd = text.startswith("/")
    status_id = (
        None
        if is_cmd
        else _tg_send_text(
            chat_id,
            f"Working ({MODEL_ALIAS})...",
            message_thread_id=thread_id,
            use_html=False,
        )
    )
    try:
        reply = gateway.handle_message(
            IncomingMessage(
                channel="telegram",
                conversation_id=conv_id,
                user_id=str(user_id),
                user_name=user_name,
                text=text,
            ),
            on_event=_make_live_status_hook(chat_id, status_id, thread_id),
        )
        _deliver_reply(chat_id, status_id, reply, message_thread_id=thread_id)
    except Exception as e:
        err_txt = f"Error: {type(e).__name__}: {e}"
        if status_id:
            _tg_edit_text(chat_id, status_id, err_txt, message_thread_id=thread_id)
        else:
            _tg_send_text(chat_id, err_txt, message_thread_id=thread_id, use_html=False)

def _process_callback(cq: dict[str, Any]) -> None:
    cq_id = cq["id"]
    sender = cq.get("from") or {}
    user_id = int(sender.get("id", 0))
    user_name = sender.get("username") or sender.get("first_name") or str(user_id)
    data = cq.get("data") or ""
    msg = cq.get("message") or {}
    chat_id = msg.get("chat", {}).get("id")
    msg_id = msg.get("message_id")
    thread_id = _extract_thread_id(msg)
    if thread_id is None and chat_id is not None:
        thread_id = _TOPIC_CACHE.get((int(chat_id), user_id))

    if ALLOWED_TELEGRAM_USER_IDS and user_id not in ALLOWED_TELEGRAM_USER_IDS:
        _tg_answer_callback(cq_id, "Unauthorized user.")
        return

    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "appr" or not chat_id:
        _tg_answer_callback(cq_id, "Invalid action.")
        return

    approved = parts[1] == "1"
    approval_id = parts[2]
    label = "Approved" if approved else "Rejected"

    # Answer immediately (<10s Telegram limit) and lock buttons
    _tg_answer_callback(cq_id, f"{label} ({approval_id})")
    if msg_id:
        _tg_clear_buttons(chat_id, msg_id)

    conv_id = _conv_key(chat_id, thread_id)
    status_id = _tg_send_text(
        chat_id,
        f"[{label.upper()}] Resuming Databricks agent...",
        message_thread_id=thread_id,
        use_html=False,
    )
    try:
        reply = gateway.handle_approval(
            channel="telegram",
            conversation_id=conv_id,
            user_id=str(user_id),
            user_name=user_name,
            approval_id=approval_id,
            approved=approved,
            on_event=_make_live_status_hook(chat_id, status_id, thread_id),
        )
        _deliver_reply(chat_id, status_id, reply, message_thread_id=thread_id)
    except Exception as e:
        err_txt = f"Resume error: {type(e).__name__}: {e}"
        if status_id:
            _tg_edit_text(chat_id, status_id, err_txt, message_thread_id=thread_id)
        else:
            _tg_send_text(chat_id, err_txt, message_thread_id=thread_id, use_html=False)

# ------------------------------------------------------------------------------
# 5. Background Polling Loop & Control Helpers
# ------------------------------------------------------------------------------
def _poll_loop() -> None:
    offset = 0
    while not _tg_stop_event.is_set():
        try:
            updates = _tg_call(
                "getUpdates",
                {
                    "offset": offset,
                    "timeout": TG_POLL_TIMEOUT,
                    "allowed_updates": ["message", "callback_query"],
                },
                timeout=TG_POLL_TIMEOUT + 10,
            )
            for upd in updates:
                offset = max(offset, int(upd["update_id"]) + 1)
                if "message" in upd:
                    threading.Thread(target=_process_message, args=(upd["message"],), daemon=True).start()
                elif "callback_query" in upd:
                    threading.Thread(target=_process_callback, args=(upd["callback_query"],), daemon=True).start()
        except Exception as e:
            if not _tg_stop_event.is_set():
                print(f"[Telegram poll warning] {type(e).__name__}: {e}")
                time.sleep(3)

def stop_telegram_bot() -> None:
    _tg_stop_event.set()
    print("Telegram bot stop signal sent.")

# Verify bot credentials, clear any old webhook/backlog, and start polling
if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "PASTE_YOUR_BOT_TOKEN_HERE":
    raise ValueError("Set TELEGRAM_BOT_TOKEN and ALLOWED_TELEGRAM_USER_IDS before running Cell 8.")

_bot_info = _tg_call("getMe")
_tg_call("deleteWebhook", {"drop_pending_updates": True})

_tg_thread = threading.Thread(target=_poll_loop, name="telegram_poller", daemon=True)
_tg_thread.start()

print("=" * 76)
print(f"Cell 8 Telegram Bot LIVE -> @{_bot_info['username']} (id={_bot_info['id']})")
print(f"Allowed User IDs:   {sorted(ALLOWED_TELEGRAM_USER_IDS)}")
print(f"Gateway Connected:  {MODEL_ALIAS} | {len(OPENAI_TOOLS)} tools | Mode: {AUTONOMY_MODE.upper()}")
print("Run stop_telegram_bot() anytime to stop polling.")
print("=" * 76)

# COMMAND ----------

# Cell 7 - Agent Chat UI (Enter-to-Send, Thinking Levels, Autonomy Toggle, Live Self-Heal & Lessons)
import re
import sys
import html
import json
import warnings
import importlib.util
import subprocess

if importlib.util.find_spec("ipywidgets") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ipywidgets"], check=True)

import ipywidgets as widgets
from IPython.display import display

THREAD_ID = "phase1_live_chat"
reset_thread(THREAD_ID)

current_pending: dict | None = None
_is_busy = False
msg_widgets: list[widgets.Widget] = []

# ------------------------------------------------------------------------------
# 1. Safe Markdown-to-HTML Renderer (Code Blocks, Tables, Headers, Links)
# ------------------------------------------------------------------------------
def _render_md_table(block_lines: list[str]) -> str:
    rows = []
    for ln in block_lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return "<br>".join(block_lines)
    header = rows[0]
    body = rows[2:]
    th_style = "border:1px solid #334155;padding:5px 8px;background:#0f172a;color:#e2e8f0;text-align:left;font-size:12px;"
    td_style = "border:1px solid #334155;padding:5px 8px;color:#cbd5e1;font-size:12px;"
    thead = "<tr>" + "".join(f"<th style='{th_style}'>{c}</th>" for c in header) + "</tr>"
    tbody = "".join(
        "<tr>" + "".join(f"<td style='{td_style}'>{c}</td>" for c in r) + "</tr>"
        for r in body
    )
    return (
        "<div style='overflow-x:auto;margin:6px 0;'>"
        "<table style='border-collapse:collapse;width:100%;background:#0b1220;'>"
        f"<thead>{thead}</thead><tbody>{tbody}</tbody></table></div>"
    )

def _md_to_html(text: str) -> str:
    raw = text or ""
    code_blocks: list[str] = []

    def _stash_code(m):
        idx = len(code_blocks)
        code_html = (
            "<pre style='background:#020617;color:#e2e8f0;padding:10px;border-radius:6px;"
            "overflow-x:auto;margin:6px 0;font-size:12px;border:1px solid #1e293b;'><code>"
            + html.escape(m.group(1))
            + "</code></pre>"
        )
        code_blocks.append(code_html)
        return f"@@CODEBLOCK_{idx}@@"

    s = re.sub(r"```[a-zA-Z0-9_-]*\n(.*?)```", _stash_code, raw, flags=re.DOTALL)
    s = html.escape(s)

    # Inline formatting before table/line parsing
    s = re.sub(
        r"`([^`\n]+)`",
        r"<code style='background:#0f172a;color:#93c5fd;padding:1px 5px;border-radius:4px;font-size:12px;'>\1</code>",
        s,
    )
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r"<a href='\2' target='_blank' style='color:#38bdf8;text-decoration:underline;'>\1</a>",
        s,
    )

    # Parse Markdown tables and headings line-by-line
    lines = s.splitlines()
    out_lines: list[str] = []
    i = 0
    sep_re = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and "|" in lines[i]
            and sep_re.match(lines[i + 1].strip())
        ):
            tbl = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                tbl.append(lines[i])
                i += 1
            out_lines.append(_render_md_table(tbl))
            continue

        ln = lines[i]
        if ln.startswith("### "):
            out_lines.append(f"<div style='font-weight:700;color:#e2e8f0;margin:8px 0 3px 0;font-size:13.5px;'>{ln[4:]}</div>")
        elif ln.startswith("## "):
            out_lines.append(f"<div style='font-weight:700;color:#f8fafc;margin:10px 0 4px 0;font-size:14.5px;'>{ln[3:]}</div>")
        elif ln.startswith("&gt; "):
            out_lines.append(f"<div style='border-left:3px solid #38bdf8;padding-left:8px;color:#cbd5e1;margin:4px 0;'>{ln[5:]}</div>")
        else:
            out_lines.append(ln + "<br>")
        i += 1

    rendered = "".join(out_lines)
    for idx, block in enumerate(code_blocks):
        rendered = rendered.replace(f"@@CODEBLOCK_{idx}@@<br>", block).replace(f"@@CODEBLOCK_{idx}@@", block)
    return rendered

# ------------------------------------------------------------------------------
# 2. Viewport Bubbles & Status Helpers
# ------------------------------------------------------------------------------
def _make_welcome_widget() -> widgets.HTML:
    n_lessons = len(load_lessons())
    return widgets.HTML(
        value=(
            "<div style='color:#94a3b8;font-size:13px;padding:10px 12px;background:#1e293b;"
            "border:1px solid #334155;border-radius:8px;margin:4px 0;font-family:system-ui,-apple-system,sans-serif;'>"
            f"Connected to <strong style='color:#f8fafc;'>{html.escape(MODEL_ALIAS)}</strong> "
            f"&bull; User: <strong style='color:#38bdf8;'>{html.escape(CURRENT_USER)}</strong> "
            f"&bull; Mode: <strong style='color:#4ade80;'>{html.escape(AUTONOMY_MODE.upper())}</strong> "
            f"&bull; <strong>{len(OPENAI_TOOLS)} tools</strong> &bull; "
            f"<strong style='color:#c084fc;'>{n_lessons} learned lessons</strong>.<br>"
            "<span style='font-size:12px;color:#cbd5e1;'>Press <strong>Enter</strong> to send &bull; "
            "Self-healing auto-fixes SQL/PySpark errors &bull; Destructive Tier 3 actions always require approval.</span>"
            "</div>"
        ),
        layout=widgets.Layout(width="100%", flex="0 0 auto"),
    )

def _append_bubble(
    role: str,
    text: str,
    meta: str = "",
    thoughts: list[str] | None = None,
    lessons: list[str] | None = None,
):
    if role == "user":
        inner = (
            "<div style='display:flex;justify-content:flex-end;margin:6px 0;font-family:system-ui,-apple-system,sans-serif;'>"
            "<div style='background:#1d4ed8;color:#f8fafc;padding:9px 13px;border-radius:12px 12px 2px 12px;"
            "max-width:78%;font-size:13px;line-height:1.45;word-break:break-word;'>"
            f"{_md_to_html(text)}</div></div>"
        )
    elif role == "assistant":
        meta_html = (
            "<div style='color:#94a3b8;font-size:11px;margin-bottom:6px;border-bottom:1px solid #334155;padding-bottom:4px;'>"
            f"{html.escape(meta)}</div>"
            if meta else ""
        )
        thought_html = ""
        if thoughts:
            joined = "\n\n---\n\n".join(thoughts)
            thought_html = (
                "<details style='margin:0 0 8px 0;background:#0f172a;border:1px solid #334155;"
                "border-radius:6px;padding:6px 9px;'>"
                f"<summary style='cursor:pointer;color:#a78bfa;font-size:11.5px;font-weight:600;'>"
                f"Thinking ({len(joined):,} chars)</summary>"
                "<div style='color:#cbd5e1;font-size:12px;margin-top:6px;white-space:pre-wrap;"
                "max-height:220px;overflow-y:auto;line-height:1.4;'>"
                f"{html.escape(joined)}</div></details>"
            )
        lesson_html = ""
        if lessons:
            items = "".join(f"<li>{html.escape(r)}</li>" for r in lessons)
            lesson_html = (
                "<div style='margin:0 0 8px 0;background:#1e1b4b;border:1px solid #6366f1;"
                "border-radius:6px;padding:6px 10px;color:#e0e7ff;font-size:12px;'>"
                "<strong>Self-Improvement — Saved Workspace Rule:</strong>"
                f"<ul style='margin:4px 0 0 16px;padding:0;'>{items}</ul></div>"
            )
        inner = (
            "<div style='display:flex;justify-content:flex-start;margin:6px 0;font-family:system-ui,-apple-system,sans-serif;'>"
            "<div style='background:#1e293b;color:#f1f5f9;padding:10px 14px;border-radius:12px 12px 12px 2px;"
            "max-width:92%;font-size:13px;line-height:1.5;border:1px solid #334155;word-break:break-word;'>"
            f"{meta_html}{thought_html}{lesson_html}{_md_to_html(text)}</div></div>"
        )
    else:
        inner = (
            "<div style='color:#fbbf24;font-size:12px;margin:4px 4px;font-family:system-ui,-apple-system,sans-serif;'>"
            f"{html.escape(text)}</div>"
        )

    msg_widgets.append(widgets.HTML(value=inner, layout=widgets.Layout(width="100%", flex="0 0 auto")))
    _sync_viewport()

def _set_status(note: str = "", color: str = "#38bdf8"):
    if note:
        status_widget.value = (
            f"<div style='color:{color};font-size:12px;margin:6px 4px 2px 4px;font-style:italic;"
            "font-family:system-ui,-apple-system,sans-serif;'>"
            f"{html.escape(note)}</div>"
        )
    else:
        status_widget.value = ""

def _sync_viewport():
    # column-reverse pins index 0 to the bottom; scrolling up stays locked on older messages
    scroll_viewport.children = (status_widget, *reversed(msg_widgets))

def _set_busy(flag: bool):
    global _is_busy
    _is_busy = flag
    locked = flag or (current_pending is not None)
    send_btn.disabled = locked
    prompt_box.disabled = locked
    thinking_dd.disabled = flag
    autonomy_dd.disabled = flag
    lessons_btn.disabled = flag
    approve_btn.disabled = flag
    reject_btn.disabled = flag

def _show_approval(act: dict):
    global current_pending
    current_pending = act
    args_pretty = html.escape(json.dumps(act["arguments"], indent=2))
    approval_info.value = (
        "<div style='background:#451a03;color:#fef3c7;border:1px solid #f59e0b;"
        "border-radius:8px;padding:10px 12px;font-family:system-ui,sans-serif;font-size:12.5px;'>"
        f"<strong>APPROVAL REQUIRED [Tier {act['tier']}]</strong> &mdash; "
        f"Tool: <code style='background:#1c1917;padding:1px 5px;border-radius:4px;'>{html.escape(act['tool_name'])}</code> "
        f"(ID: {html.escape(act['approval_id'])})"
        f"<pre style='background:#1c1917;color:#fde68a;padding:8px;border-radius:6px;"
        f"margin:6px 0 0 0;max-height:200px;overflow:auto;font-size:11.5px;'>{args_pretty}</pre>"
        "</div>"
    )
    approval_box.layout.display = "flex"
    _set_busy(False)

def _hide_approval():
    global current_pending
    current_pending = None
    approval_box.layout.display = "none"
    _set_busy(False)

def _format_trace(trace: list[dict]) -> str:
    parts = []
    for t in trace:
        icon = "✓" if t.get("ok", True) else "↻"
        parts.append(f"{t['tool']} {icon} ({t['sec']}s)")
    return " -> ".join(parts)

def _on_live_event(ev: dict):
    etype = ev.get("type")
    if etype == "llm_step":
        _set_status(f"Step {ev['step']}: Thinking locally ({ev['thinking_level']})...")
    elif etype == "tool_start":
        _set_status(f"Running {ev['tool']} [Tier {ev['tier']}]...")
    elif etype == "self_heal":
        _set_status(
            f"Self-healing {ev['tool']} ({ev['error_class']}) — auto-retry {ev['attempt']}/{ev['max_attempts']}...",
            color="#f59e0b",
        )
    elif etype == "lesson_learned":
        _set_status("Saved new workspace lesson to Volume!", color="#a78bfa")

def _handle_result(res: dict):
    thoughts = res.get("thoughts") or []
    lessons = res.get("lessons_learned") or []

    if res.get("status") == "awaiting_approval":
        if thoughts or res.get("trace"):
            meta = _format_trace(res.get("trace") or [])
            _append_bubble("assistant", "_Prepared an action that requires your approval below._", meta=meta, thoughts=thoughts, lessons=lessons)
        _set_status("Paused — review and approve or reject the action below.", color="#f59e0b")
        _show_approval(res["pending_action"])
        return

    _hide_approval()
    _set_status("")
    meta_parts = []
    if res.get("trace"):
        meta_parts.append("Tools: " + _format_trace(res["trace"]))
    if res.get("last_llm_stats"):
        s = res["last_llm_stats"]
        meta_parts.append(f"{s['completion_tokens']} tok @ {s['tps']} tok/s | think={s.get('thinking_level', ACTIVE_THINKING_LEVEL)}")
    if res.get("circuit_breaker"):
        meta_parts.append(f"Breaker: {res['circuit_breaker']}")

    _append_bubble(
        "assistant",
        res.get("reply") or json.dumps(res, indent=2),
        meta=" | ".join(meta_parts),
        thoughts=thoughts,
        lessons=lessons,
    )

# ------------------------------------------------------------------------------
# 3. Event Handlers
# ------------------------------------------------------------------------------
def _on_thinking_change(change):
    global ACTIVE_THINKING_LEVEL
    ACTIVE_THINKING_LEVEL = change["new"]

def _on_autonomy_change(change):
    new_mode = change["new"]
    set_autonomy_mode(new_mode)
    _append_bubble("system", f"Switched mode -> {new_mode.upper()} (Policy: {POLICY_MODE})")

def _on_show_lessons(_):
    lessons = load_lessons()
    if not lessons:
        _append_bubble("system", "No workspace lessons saved yet — they are learned automatically after self-healed fixes.")
        return
    lines = [f"{i+1}. [{l.get('ts', '')}] ({l.get('tool', '')}) {l.get('rule', '')}" for i, l in enumerate(lessons)]
    _append_bubble("assistant", "**Learned Workspace Lessons (saved on Unity Catalog Volume):**\n" + "\n".join(lines), meta=f"{len(lessons)} rules active")

def _on_send(_=None):
    if _is_busy or current_pending is not None:
        return
    msg = prompt_box.value.strip()
    if not msg:
        return
    prompt_box.value = ""
    _append_bubble("user", msg)
    _set_busy(True)
    _set_status(f"Starting {MODEL_ALIAS} (mode={AUTONOMY_MODE}, think={thinking_dd.value})...")
    try:
        res = run_agent(
            msg,
            thread_id=THREAD_ID,
            thinking_level=thinking_dd.value,
            on_event=_on_live_event,
        )
        _handle_result(res)
    except Exception as e:
        _set_status("")
        _append_bubble("system", f"Error: {type(e).__name__}: {e}")
        _set_busy(False)

def _on_decision(approved: bool):
    if _is_busy or current_pending is None:
        return
    act = current_pending
    _set_busy(True)
    label = "APPROVED" if approved else "REJECTED"
    _append_bubble("system", f"[{label}] {act['tool_name']} (Tier {act['tier']})")
    _set_status(f"Resuming after {label.lower()}...")
    try:
        res = resume_approval(
            THREAD_ID,
            act["approval_id"],
            approved=approved,
            on_event=_on_live_event,
        )
        _handle_result(res)
    except Exception as e:
        _hide_approval()
        _set_status("")
        _append_bubble("system", f"Resume error: {type(e).__name__}: {e}")

def _on_reset(_):
    if _is_busy:
        return
    reset_thread(THREAD_ID)
    msg_widgets.clear()
    msg_widgets.append(_make_welcome_widget())
    _hide_approval()
    _set_status("Started a fresh conversation thread.")
    _sync_viewport()

# ------------------------------------------------------------------------------
# 4. Layout Assembly
# ------------------------------------------------------------------------------
style_injector = widgets.HTML(
    value="""
    <style>
      .dbx-agent-viewport {
        background: #0f172a !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        padding: 12px !important;
        box-sizing: border-box !important;
        overflow-anchor: auto !important;
      }
    </style>
    """
)

status_widget = widgets.HTML(value="", layout=widgets.Layout(width="100%", flex="0 0 auto"))
scroll_viewport = widgets.Box(
    layout=widgets.Layout(
        display="flex",
        flex_flow="column-reverse",
        height="480px",
        width="100%",
        overflow="auto",
        border="1px solid #334155",
    )
)
scroll_viewport.add_class("dbx-agent-viewport")

approval_info = widgets.HTML(layout=widgets.Layout(width="100%"))
approve_btn = widgets.Button(description="Approve Action", button_style="success", icon="check")
reject_btn = widgets.Button(description="Reject", button_style="danger", icon="times")
approve_btn.on_click(lambda _: _on_decision(True))
reject_btn.on_click(lambda _: _on_decision(False))

approval_box = widgets.VBox(
    [approval_info, widgets.HBox([approve_btn, reject_btn], layout=widgets.Layout(margin="6px 0 0 0"))],
    layout=widgets.Layout(display="none", width="100%", margin="8px 0"),
)

prompt_box = widgets.Text(
    placeholder="Message your Databricks agent (press Enter to send)...",
    continuous_update=True,
    layout=widgets.Layout(flex="1 1 auto", width="auto"),
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    if hasattr(prompt_box, "on_submit"):
        prompt_box.on_submit(_on_send)

thinking_dd = widgets.Dropdown(
    options=[
        ("Think: Off", "none"),
        ("Think: Low", "low"),
        ("Think: High", "high"),
        ("Think: XHigh", "xhigh"),
    ],
    value=ACTIVE_THINKING_LEVEL if ACTIVE_THINKING_LEVEL in THINKING_CONFIGS else "none",
    layout=widgets.Layout(width="125px"),
)
thinking_dd.observe(_on_thinking_change, names="value")

autonomy_dd = widgets.Dropdown(
    options=[
        ("Mode: Auto", "autonomous"),
        ("Mode: Strict", "strict"),
    ],
    value=AUTONOMY_MODE,
    layout=widgets.Layout(width="125px"),
)
autonomy_dd.observe(_on_autonomy_change, names="value")

send_btn = widgets.Button(description="Send", button_style="primary", icon="paper-plane", layout=widgets.Layout(width="88px"))
lessons_btn = widgets.Button(description="Lessons", button_style="info", icon="book", layout=widgets.Layout(width="92px"))
reset_btn = widgets.Button(description="New Chat", button_style="warning", icon="refresh", layout=widgets.Layout(width="98px"))

send_btn.on_click(_on_send)
lessons_btn.on_click(_on_show_lessons)
reset_btn.on_click(_on_reset)

input_bar = widgets.HBox(
    [prompt_box, thinking_dd, autonomy_dd, send_btn, lessons_btn, reset_btn],
    layout=widgets.Layout(width="100%", align_items="center", gap="6px", margin="8px 0 0 0"),
)

msg_widgets.append(_make_welcome_widget())
_sync_viewport()

display(
    widgets.VBox(
        [style_injector, scroll_viewport, approval_box, input_bar],
        layout=widgets.Layout(width="100%", max_width="1040px"),
    )
)
