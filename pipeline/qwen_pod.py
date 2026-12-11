"""One GPU pod on RunPod serving Qwen3-14B with vLLM, for the full-transcript references
(pipeline/qwen_reference.py). Managed through RunPod's REST API v2 (api.runpod.io/v2).

Written to docs.runpod.io/api-reference-v2 as read on 17 Nov 2026. Create: POST /v2/pods with name, image,
gpu {id, count}, cloud, disk, ports (no default in v2), env (object) and cmd (array, appended to the image's
ENTRYPOINT, which is `vllm serve` for vllm/vllm-openai). Lifecycle: POST /v2/pods/{id}/action {"action": "stop" |
"start"}; DELETE /v2/pods/{id} terminates. Status: PROVISIONING, STARTING, RUNNING, EXITED, ERROR, TERMINATED.
One GPU type per pod, so the fallback list is tried in our own code.

The RunPod API key is read from the RUNPOD_API_KEY environment variable and sent as a Bearer token; it is never
written to disk or printed. The vLLM endpoint key is generated locally (data/runpod/vllm_api_key, mode 600),
passed only in the pod's env, and redacted whenever pod details are printed. A pod costs money while it runs:
start the watchdog right after `create`, and terminate the pod when the reads are done.

Run:
  python -m pipeline.qwen_pod create            # creates the pod, prints its id and endpoint host
  python -m pipeline.qwen_pod status
  python -m pipeline.qwen_pod wait              # until /health answers through the RunPod proxy
  python -m pipeline.qwen_pod watchdog --cap-hours 2 --idle-min 15 --boot-min 30
  python -m pipeline.qwen_pod stop | start | terminate
"""

import argparse
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone

import requests

from pipeline.seconvo.paths import RUNPOD

API = "https://api.runpod.io/v2"
MODEL = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
SERVED_NAME = "qwen3-14b"
IMAGE = "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"
PORT = 8000
GPU_CHOICES = ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX A6000", "NVIDIA A40"]
POD_NAME = "vllm-labeller"

STATE = RUNPOD / "pod.json"
KEY_FILE = RUNPOD / "vllm_api_key"
ACTIVITY = RUNPOD / "last_activity"
WATCHDOG_LOG = RUNPOD / "watchdog.log"


def vllm_args(max_model_len=16384):
    return ["--model", MODEL, "--revision", REVISION, "--tokenizer-revision", REVISION,
            "--served-model-name", SERVED_NAME, "--max-model-len", str(max_model_len), "--seed", "0",
            "--generation-config", "vllm", "--enable-prompt-tokens-details",
            "--host", "0.0.0.0", "--port", str(PORT)]


def pod_spec(gpu_id: str, api_key: str) -> dict:
    return {"name": POD_NAME, "cloud": "SECURE", "gpu": {"id": gpu_id, "count": 1}, "image": IMAGE,
            "disk": 80, "ports": [f"{PORT}/http"], "env": {"VLLM_API_KEY": api_key}, "cmd": vllm_args()}


def endpoint_url(pod_id: str) -> str:
    return f"https://{pod_id}-{PORT}.proxy.runpod.net"


def redact(obj):
    """Copy of a pod record with every env value hidden."""
    if isinstance(obj, dict):
        return {k: ({kk: "<redacted>" for kk in v} if k == "env" and isinstance(v, dict) else redact(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    return obj


def api_key() -> str:
    """The vLLM endpoint key, generated once (256 random bits) and kept in data/runpod/."""
    RUNPOD.mkdir(parents=True, exist_ok=True)
    if not KEY_FILE.exists():
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    return KEY_FILE.read_text().strip()


def runpod_headers() -> dict:
    """The Authorization header for api.runpod.io, from RUNPOD_API_KEY (empty if unset)."""
    key = os.environ.get("RUNPOD_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def call(method: str, path: str, body=None, session=None, tries=4):
    s = session or requests
    for attempt in range(tries):
        try:
            r = s.request(method, API + path, json=body, headers=runpod_headers(), timeout=60)
        except requests.RequestException as e:
            err = type(e).__name__
        else:
            if r.status_code < 500 and r.status_code != 429:
                if r.status_code >= 400:
                    raise RuntimeError(f"{method} {path}: HTTP {r.status_code} {r.text[:400]}")
                return r.json() if r.content else {}
            err = f"HTTP {r.status_code}"
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"{method} {path}: gave up ({err})")


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st: dict):
    RUNPOD.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def get_pod(pod_id):
    return call("GET", f"/pods/{pod_id}")


def create(gpus=GPU_CHOICES):
    st = load_state()
    if st.get("pod_id") and st.get("status") not in ("TERMINATED",):
        raise SystemExit(f"a pod is already recorded ({st['pod_id']}); stop/terminate it or remove {STATE}")
    key = api_key()
    errors = {}
    for gpu in gpus:
        try:
            pod = call("POST", "/pods", pod_spec(gpu, key), tries=1)
        except RuntimeError as e:
            errors[gpu] = str(e)[:300]
            print(f"  {gpu}: not created ({str(e)[:160]})", flush=True)
            continue
        st = {"pod_id": pod["id"], "gpu": gpu, "cost_per_hr": pod.get("cost"), "created_at": time.time(),
              "created_iso": datetime.now(timezone.utc).isoformat(), "endpoint": endpoint_url(pod["id"]),
              "host": f"{pod['id']}-{PORT}.proxy.runpod.net", "status": pod.get("status"),
              "image": IMAGE, "model": MODEL, "revision": REVISION, "create_errors": errors,
              "sessions": [{"started": time.time()}]}
        save_state(st)
        print(json.dumps(redact({k: st[k] for k in ("pod_id", "gpu", "cost_per_hr", "status", "host")}), indent=1))
        return st
    raise SystemExit(f"no pod created: {errors}")


def action(act: str):
    st = load_state()
    if act == "terminate":
        call("DELETE", f"/pods/{st['pod_id']}")
    else:
        call("POST", f"/pods/{st['pod_id']}/action", {"action": act})
    now = time.time()
    sess = st.setdefault("sessions", [])
    if act in ("stop", "terminate") and sess and "stopped" not in sess[-1]:
        sess[-1]["stopped"] = now
    if act == "start":
        sess.append({"started": now})
    st["status"] = {"stop": "EXITED", "terminate": "TERMINATED", "start": "STARTING"}[act]
    save_state(st)
    return st


def billed_hours(st: dict, now=None) -> float:
    """Wall-clock hours from each start (or create) to its stop: an upper bound on billed compute."""
    now = now or time.time()
    return sum((s.get("stopped", now) - s["started"]) / 3600 for s in st.get("sessions", []))


def healthy(endpoint: str) -> bool:
    try:
        return requests.get(endpoint + "/health", timeout=15).status_code == 200
    except requests.RequestException:
        return False


def wait_healthy(timeout_min=40, every=20):
    st = load_state()
    t0 = time.time()
    while time.time() - t0 < timeout_min * 60:
        pod = get_pod(st["pod_id"])
        if pod.get("status") in ("ERROR", "TERMINATED", "EXITED"):
            raise SystemExit(f"pod status {pod.get('status')}")
        if healthy(st["endpoint"]):
            print(f"  endpoint healthy after {(time.time() - t0) / 60:.1f} min", flush=True)
            return True
        time.sleep(every)
    raise SystemExit("endpoint not healthy in time")


def log(msg):
    line = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}"
    RUNPOD.mkdir(parents=True, exist_ok=True)
    with WATCHDOG_LOG.open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def pod_gone(err: Exception) -> bool:
    """A 404 from the pod endpoint: the pod has been terminated, so there is nothing left to watch."""
    return "HTTP 404" in str(err)


def watchdog_decision(now, created_at, cap_hours, idle_min, boot_min, first_healthy, last_activity):
    """Why to stop the pod now, or None. Pure, for tests."""
    if now - created_at > cap_hours * 3600:
        return f"hard cap of {cap_hours} h reached"
    if first_healthy is None:
        if now - created_at > boot_min * 60:
            return f"endpoint not healthy {boot_min} min after start"
        return None
    last = max(first_healthy, last_activity or 0)
    if now - last > idle_min * 60:
        return f"idle for {idle_min} min"
    return None


def watchdog(cap_hours, idle_min, boot_min, every=60):
    st = load_state()
    started = st["sessions"][-1]["started"]
    first_healthy = None
    log(f"watchdog on pod {st['pod_id']}: cap {cap_hours} h, idle {idle_min} min, boot {boot_min} min")
    while True:
        try:
            status = get_pod(st["pod_id"]).get("status")
        except RuntimeError as e:
            if pod_gone(e):
                log("pod not found (terminated); watchdog exits")
                return
            log(f"status check failed: {e}")
            status = None
        if status in ("EXITED", "TERMINATED", "ERROR"):
            log(f"pod is {status}; watchdog exits")
            return
        if first_healthy is None and healthy(st["endpoint"]):
            first_healthy = time.time()
            log("endpoint healthy")
        last = ACTIVITY.stat().st_mtime if ACTIVITY.exists() else None
        why = watchdog_decision(time.time(), started, cap_hours, idle_min, boot_min, first_healthy, last)
        if why:
            log(f"stopping pod: {why}")
            action("stop")
            log("stop sent; watchdog exits")
            return
        time.sleep(every)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["create", "status", "wait", "watchdog", "stop", "start", "terminate", "list"])
    p.add_argument("--cap-hours", type=float, default=2.0)
    p.add_argument("--idle-min", type=float, default=15)
    p.add_argument("--boot-min", type=float, default=30)
    a = p.parse_args(argv)
    if a.cmd == "create":
        create()
    elif a.cmd == "list":
        pods = call("GET", "/pods").get("pods", [])
        print(json.dumps([redact({k: x.get(k) for k in ("id", "name", "status", "cost")}) for x in pods], indent=1))
    elif a.cmd == "status":
        st = load_state()
        pod = get_pod(st["pod_id"])
        st["status"] = pod.get("status")
        save_state(st)
        keep = ("id", "status", "cost", "dataCenterId", "cudaVersion", "gpu", "runtime", "image")
        print(json.dumps(redact({k: pod.get(k) for k in keep}), indent=1))
        print(f"  wall-clock hours so far: {billed_hours(st):.3f} (≈ ${billed_hours(st) * (pod.get('cost') or 0):.2f})")
    elif a.cmd == "wait":
        wait_healthy()
    elif a.cmd == "watchdog":
        watchdog(a.cap_hours, a.idle_min, a.boot_min)
    else:
        st = action(a.cmd)
        print(f"  {a.cmd} sent; wall-clock hours so far {billed_hours(st):.3f}")


if __name__ == "__main__":
    sys.exit(main())
