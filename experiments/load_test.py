"""Benchmark the local Age Portrait HTTP API with repeatable request waves."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from ipaddress import ip_address
from pathlib import Path
from threading import Barrier
from time import monotonic, sleep
from urllib.parse import quote, urlsplit
from uuid import uuid4


AGES = [15, 25, 35, 45, 55, 65]
STAGES = ("queue_seconds", "inference_seconds", "packaging_queue_seconds", "packaging_seconds")
MAX_RESPONSE_BYTES = 64 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class ProtocolError(ValueError):
    """A successful HTTP response did not follow the task API contract."""


def local_connection(base_url):
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or parts.path not in {"", "/"} or any(
        (parts.username, parts.password, parts.query, parts.fragment)
    ):
        raise ValueError("base URL must be a loopback HTTP(S) origin, such as http://127.0.0.1:8765")
    host = parts.hostname
    if host != "localhost" and (not host or not ip_address(host).is_loopback):
        raise ValueError("the load test is limited to the local machine")
    connection_type = HTTPConnection if parts.scheme == "http" else HTTPSConnection
    return partial(connection_type, host, parts.port)


def multipart_image(path):
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(path.suffix.lower())
    if mime is None:
        raise ValueError("the sample must be a JPG or PNG file")
    with path.open("rb") as source:
        content = source.read(MAX_IMAGE_BYTES + 1)
    if not 0 < len(content) <= MAX_IMAGE_BYTES:
        raise ValueError("the sample must be nonempty and at most 10 MiB")
    boundary = f"portrait-benchmark-{uuid4().hex}"
    filename = "sample.png" if mime == "image/png" else "sample.jpg"
    prefix = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("ascii")
    suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
    return prefix + content + suffix, {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def request(connection, method, path, deadline, *, body=None, headers=None):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    connection.timeout = remaining
    if connection.sock is not None:
        connection.sock.settimeout(remaining)
    connection.request(method, path, body=body, headers=headers or {})
    with connection.getresponse() as response:
        status = response.status
        content = response.read(MAX_RESPONSE_BYTES + 1)
    if len(content) > MAX_RESPONSE_BYTES:
        raise ProtocolError("oversized API response")
    try:
        document = json.loads(content)
    except (UnicodeError, json.JSONDecodeError):
        return status, {}
    return status, document if isinstance(document, dict) else {}


def error_code(payload, fallback):
    error = payload.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) and code.isascii() and code.isidentifier() else fallback


def seconds(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def completed_result(payload):
    results = payload.get("results")
    if not isinstance(results, list) or [row.get("age") if isinstance(row, dict) else None for row in results] != AGES:
        raise ProtocolError("completed task did not return the six expected ages")
    timings = payload.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    return {
        "status": "completed",
        "http_status": 200,
        "timings": {stage: seconds(timings.get(stage)) for stage in STAGES},
        "service_seconds": seconds(payload.get("elapsed_seconds")),
    }


def attempt(connection, body, headers, deadline, poll_seconds):
    status, payload = request(connection, "POST", "/api/generate", deadline, body=body, headers=headers)
    if status == 429:
        return {"status": "rejected", "http_status": status, "error_code": error_code(payload, "HTTP_429")}
    if status != 202:
        return {"status": "failed", "http_status": status, "error_code": error_code(payload, f"HTTP_{status}")}
    task_id = payload.get("task_id")
    if not isinstance(task_id, str) or not 1 <= len(task_id) <= 128:
        raise ProtocolError("missing or invalid task identifier")

    task_url = f"/api/tasks/{quote(task_id, safe='')}"
    while True:
        status, payload = request(connection, "GET", task_url, deadline)
        if status != 200:
            return {"status": "failed", "http_status": status, "error_code": error_code(payload, f"HTTP_{status}")}
        state = payload.get("status")
        if state == "completed":
            return completed_result(payload)
        if state == "failed":
            return {"status": "failed", "http_status": status, "error_code": error_code(payload, "TASK_FAILED")}
        if state not in ("queued", "processing"):
            raise ProtocolError("unexpected task state")
        sleep(max(0, min(poll_seconds, deadline - monotonic())))


def timed_attempt(make_connection, body, headers, timeout, poll_seconds, gate=None):
    if gate is not None:
        gate.wait()
    start = monotonic()
    connection = make_connection(timeout=timeout)
    try:
        result = attempt(connection, body, headers, start + timeout, poll_seconds)
    except TimeoutError:
        result = {"status": "timeout", "error_code": "TIMEOUT"}
    except ProtocolError:
        result = {"status": "failed", "error_code": "INVALID_RESPONSE"}
    except (OSError, HTTPException):
        result = {"status": "failed", "error_code": "CONNECTION_ERROR"}
    finally:
        connection.close()
    return {**result, "latency_seconds": monotonic() - start}


def percentiles(values):
    if not values:
        return None
    values = sorted(values)

    def interpolate(percentile):
        index = (len(values) - 1) * percentile
        left, right = math.floor(index), math.ceil(index)
        return values[left] + (values[right] - values[left]) * (index - left)

    return {"count": len(values), "p50": interpolate(0.50), "p95": interpolate(0.95)}


def summarize(concurrency, records, durations):
    completed = [entry for entry in records if entry["status"] == "completed"]
    rejected = sum(entry["status"] == "rejected" for entry in records)
    active_seconds = sum(durations)
    return {
        "concurrency": concurrency,
        "rounds_completed": len(durations),
        "attempted": len(records),
        "completed": len(completed),
        "rejected_429": rejected,
        "rejected_429_rate": rejected / len(records),
        "failed": sum(entry["status"] == "failed" for entry in records),
        "timed_out": sum(entry["status"] == "timeout" for entry in records),
        "elapsed_seconds": active_seconds,
        "throughput_per_second": len(completed) / active_seconds,
        "end_to_end_seconds": percentiles([entry["latency_seconds"] for entry in completed]),
        "stage_seconds": {
            stage: percentiles([entry["timings"][stage] for entry in completed if entry["timings"][stage] is not None])
            for stage in STAGES
        },
    }


def run_level(send, concurrency, rounds):
    records = []
    durations = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for round_number in range(1, rounds + 1):
            gate = Barrier(concurrency + 1)
            futures = [pool.submit(send, gate) for _ in range(concurrency)]
            started = monotonic()
            gate.wait()
            wave = [
                {"round": round_number, "request": index, **future.result()}
                for index, future in enumerate(futures, 1)
            ]
            durations.append(monotonic() - started)
            records.extend(wave)
            if any(entry["status"] == "timeout" or entry.get("error_code") == "CONNECTION_ERROR" for entry in wave):
                # A transport failure can leave an accepted task in flight.
                return summarize(concurrency, records, durations), records, True
    return summarize(concurrency, records, durations), records, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="local service origin")
    parser.add_argument("--image", type=Path, required=True, help="authorized local JPG or PNG")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="local", help="configuration label included in the report")
    parser.add_argument("--concurrency", "--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--rounds", type=int, default=6, help="waves per concurrency level")
    parser.add_argument("--warmup", type=int, default=2, help="serial requests excluded from statistics")
    parser.add_argument("--poll-interval", type=float, default=0.1, help="seconds between task status checks")
    parser.add_argument("--timeout", type=float, default=30.0, help="deadline in seconds per upload plus polling")
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        parser.error("rounds must be positive and warmup must be nonnegative")
    if any(not 1 <= value <= 32 for value in args.concurrency) or len(set(args.concurrency)) != len(args.concurrency):
        parser.error("concurrency levels must be distinct integers between 1 and 32")
    if not (0.01 <= args.poll_interval <= 5 and args.poll_interval < args.timeout < math.inf):
        parser.error("poll-interval must be between 0.01 and 5 seconds and shorter than the finite timeout")
    try:
        make_connection = local_connection(args.base_url)
        body, headers = multipart_image(args.image)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    send = partial(timed_attempt, make_connection, body, headers, args.timeout, args.poll_interval)
    for _ in range(args.warmup):
        record = send()
        if record["status"] != "completed":
            parser.exit(1, f"Warmup failed: {record['error_code']}\n")

    report = {
        "label": args.label,
        "method": {
            "strategy": "simultaneous upload waves; the next wave waits for the current one",
            "end_to_end": "from HTTP upload start to the first completed status response, excluding result downloads",
            "throughput": "completed tasks divided by cumulative wave wall time",
            "percentiles": "linear interpolation between sorted completed samples",
            "concurrency": args.concurrency,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "poll_interval_seconds": args.poll_interval,
            "attempt_timeout_seconds": args.timeout,
        },
        "summary": {},
        "requests": {},
        "aborted": False,
    }
    for concurrency in args.concurrency:
        summary, records, aborted = run_level(send, concurrency, args.rounds)
        report["summary"][str(concurrency)] = summary
        report["requests"][str(concurrency)] = records
        print(
            f"{concurrency} concurrent: {summary['completed']}/{summary['attempted']} complete, "
            f"{summary['rejected_429']} rejected, {summary['throughput_per_second']:.2f} tasks/s",
            flush=True,
        )
        if aborted:
            report["aborted"] = True
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if report["aborted"]:
        parser.exit(1, "A transport failure stopped subsequent waves. Partial measurements were written.\n")


if __name__ == "__main__":
    main()
