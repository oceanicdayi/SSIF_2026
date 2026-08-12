#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing Python dependencies. Create the miniconda environment from "
        "environment.miniconda.yml, then rerun this script."
    ) from exc


REPO_URL = "https://github.com/oceanicdayi/SSIF_V3.git"
REPO_REF = "a775fd87442057188fbee3769d9cd68882081aeb"
DEFAULT_WINDOWS = [10, 15, 20, 25, 30, 35, 40]
DEFAULT_SEED = 20260803
DEFAULT_LABEL_HORIZON = 120
DEFAULT_MIN_VALID = 0.80
DEFAULT_MIN_PRECISION = 0.90
DEFAULT_BATCH_SIZE = 16
DEFAULT_EVAL_BATCH_SIZE = 64
DEFAULT_WORKERS = 4
DEFAULT_FULL_EPOCHS = 30
EXPECTED_TRAIN_COUNT = 672
EXPECTED_VALIDATION_COUNT = 147
EXPECTED_STAGED_COUNT = EXPECTED_TRAIN_COUNT + EXPECTED_VALIDATION_COUNT
PREPARED_VERSION = "preassigned_v20260812"
SUBPROCESS_LOG_TAIL_LINES = 80
REQUIRED_WINDOW_ARTIFACTS = ("best.pt", "history.json", "metrics.json")
QUICK_WINDOW = 10

EPOCH_PATTERN = re.compile(
    r"\[EW(\d+)\] epoch\s+(\d+)/(\d+)\s+"
    r"loss=(\S+) val_AP=(\S+) thr=(\S+) "
    r"P=(\S+) POD=(\S+) F1=(\S+)"
)
EARLY_STOP_PATTERN = re.compile(r"\[EW(\d+)\] early stopping at epoch (\d+)")
START_PATTERN = re.compile(r"\[EW(\d+)\] start training")
FINISHED_PATTERN = re.compile(
    r"\[EW(\d+)\] finished best_epoch=(\S+) thr=(\S+) test_F1=(\S+)"
)


def now_local_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def now_utc_text() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def seconds_text(seconds: float) -> str:
    total = int(max(0, seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def print_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    if not rows:
        print("(no rows)")
        return
    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            widths[col] = max(widths[col], len(str(row.get(col, ""))))
    header = " | ".join(f"{col:{widths[col]}}" for col in columns)
    sep = "-+-".join("-" * widths[col] for col in columns)
    print(header)
    print(sep)
    for row in rows:
        print(" | ".join(f"{str(row.get(col, '')):{widths[col]}}" for col in columns))


def list_top_level_json(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix == ".json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def magnitude_bin_0p5(mag: Any) -> str:
    if mag is None or not (isinstance(mag, (int, float)) and math.isfinite(mag)):
        return "unknown"
    lo = math.floor(float(mag) * 2.0) / 2.0
    hi = lo + 0.5
    return f"{lo:.1f}-{hi:.1f}"


def largest_remainder_three_way(
    n: int,
    ratios: Tuple[float, float, float] = (0.50, 0.25, 0.25),
    roles: Tuple[str, str, str] = ("validation", "calibration", "test"),
) -> Dict[str, int]:
    exact = [n * r for r in ratios]
    floors = [int(math.floor(x)) for x in exact]
    left = n - sum(floors)
    order = sorted(range(len(roles)), key=lambda i: (-(exact[i] - floors[i]), i))
    counts = floors[:]
    for j in range(left):
        counts[order[j]] += 1
    return {roles[i]: counts[i] for i in range(len(roles))}


def allocate_validation_pool(
    event_items: Sequence[Tuple[str, Any]],
    seed: int,
) -> Tuple[Dict[str, List[str]], Dict[str, int], Dict[str, Dict[str, int]]]:
    roles = ("validation", "calibration", "test")
    ratios = (0.50, 0.25, 0.25)
    ratio_map = dict(zip(roles, ratios))
    rng = random.Random(seed)

    by_bin: Dict[str, List[str]] = defaultdict(list)
    for event_id, magnitude in event_items:
        by_bin[magnitude_bin_0p5(magnitude)].append(event_id)
    for bucket in list(by_bin):
        ids = sorted(set(by_bin[bucket]))
        rng.shuffle(ids)
        by_bin[bucket] = ids

    total = sum(len(values) for values in by_bin.values())
    global_target = largest_remainder_three_way(total, ratios, roles)
    bins = sorted(by_bin.keys())
    quota = {bucket: {role: 0 for role in roles} for bucket in bins}

    for bucket in bins:
        count = len(by_bin[bucket])
        raw = [count * ratio_map[role] for role in roles]
        floors = [int(math.floor(x)) for x in raw]
        for index, role in enumerate(roles):
            quota[bucket][role] = floors[index]
        remainder = count - sum(floors)
        order = sorted(range(3), key=lambda i: (-(raw[i] - floors[i]), i))
        for index in range(remainder):
            quota[bucket][roles[order[index]]] += 1

    def bounds(bucket: str, role: str) -> Tuple[int, int]:
        ideal = len(by_bin[bucket]) * ratio_map[role]
        return int(math.floor(ideal)), int(math.ceil(ideal))

    current = {role: sum(quota[bucket][role] for bucket in bins) for role in roles}
    for _ in range(10000):
        if all(current[role] == global_target[role] for role in roles):
            break
        over = [role for role in roles if current[role] > global_target[role]]
        under = [role for role in roles if current[role] < global_target[role]]
        moved = False
        for role_over in over:
            for role_under in under:
                for bucket in bins:
                    low_over, _ = bounds(bucket, role_over)
                    _, high_under = bounds(bucket, role_under)
                    if quota[bucket][role_over] > low_over and quota[bucket][role_under] < high_under:
                        quota[bucket][role_over] -= 1
                        quota[bucket][role_under] += 1
                        current[role_over] -= 1
                        current[role_under] += 1
                        moved = True
                        break
                if moved:
                    break
            if moved:
                break
        if not moved:
            for role_over in over:
                for role_under in under:
                    for bucket in bins:
                        if quota[bucket][role_over] > 0:
                            quota[bucket][role_over] -= 1
                            quota[bucket][role_under] += 1
                            current[role_over] -= 1
                            current[role_under] += 1
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break
        if not moved:
            raise RuntimeError(
                f"cannot reconcile bin quotas with global targets: {current} vs {global_target}"
            )
    else:
        raise RuntimeError("quota adjustment did not converge")

    output = {role: [] for role in roles}
    for bucket in bins:
        ids = by_bin[bucket]
        idx = 0
        for role in roles:
            take = quota[bucket][role]
            output[role].extend(ids[idx : idx + take])
            idx += take
        if idx != len(ids):
            raise RuntimeError(f"bin {bucket} assignment incomplete")
    return {role: sorted(output[role]) for role in roles}, global_target, quota


def membership_sha256(splits: Mapping[str, Sequence[str]]) -> str:
    payload = {key: list(splits[key]) for key in ("train", "validation", "calibration", "test")}
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


class LocalTrainingRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.project_root = Path(args.project_root).resolve()
        self.dataset_root = Path(args.dataset_root).resolve()
        self.train_data = self.dataset_root / "training"
        self.validation_data = self.dataset_root / "validation"
        self.workspace_root = Path(args.workspace_root).resolve()
        self.repo_root = Path(args.repo_root).resolve()
        self.staged_archive = self.workspace_root / "staged_archive"
        self.prepared_dir = self.workspace_root / "prepared" / PREPARED_VERSION
        self.quick_diag_dir = self.prepared_dir / "quick_diagnostic"
        self.split_manifest = self.prepared_dir / "split_manifest.json"
        self.quick_split_manifest = self.quick_diag_dir / "split_manifest.json"
        self.quick_model_dir = self.workspace_root / "models" / "quick_EW10_preassigned"
        self.full_model_dir = self.workspace_root / "models" / f"ssif_v3_seed_{args.seed}"
        self.report_dir = self.workspace_root / "reports" / f"training_seed_{args.seed}"
        self.pipeline_state_path = self.report_dir / "local_pipeline_state.json"
        self.progress_path = self.report_dir / "full_training_progress.json"
        self.live_log_path = self.report_dir / "full_training_live.log"
        self.pipeline_log_path = self.report_dir / "pipeline.log"
        self.environment_path = self.report_dir / "environment.json"
        self.summary_csv_path = self.report_dir / "model_performance_by_window.csv"
        self.latest_subprocess_lines: deque[str] = deque(maxlen=SUBPROCESS_LOG_TAIL_LINES)
        self.progress_lock = threading.Lock()
        self.current_stage = "not_started"
        self.formal_overall_started_at: Optional[float] = None
        self.window_started_at: Dict[int, float] = {}
        self.full_progress = self._new_progress_rows()
        self.train_files: List[Path] = []
        self.validation_files: List[Path] = []
        self.train_inventory: List[Dict[str, Any]] = []
        self.validation_inventory: List[Dict[str, Any]] = []
        self.all_inventory: List[Dict[str, Any]] = []
        self.source_role_by_basename: Dict[str, str] = {}
        self.train_inventory_sha256 = ""
        self.validation_inventory_sha256 = ""
        self.combined_inventory_sha256 = ""
        self.manifest: Optional[Dict[str, Any]] = None

        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_root.mkdir(parents=True, exist_ok=True)

        if self.pipeline_state_path.is_file():
            self.pipeline_state = load_json(self.pipeline_state_path)
        else:
            self.pipeline_state = {
                "created_at": now_local_text(),
                "project_root": str(self.project_root),
                "dataset_root": str(self.dataset_root),
                "workspace_root": str(self.workspace_root),
                "repo_root": str(self.repo_root),
                "steps": {},
            }
            save_json(self.pipeline_state_path, self.pipeline_state)

    def log(self, message: str) -> None:
        line = f"[{now_local_text()}] {message}"
        print(line, flush=True)
        self.pipeline_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.pipeline_log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def update_step(self, name: str, status: str, **details: Any) -> None:
        with self.progress_lock:
            self.pipeline_state["updated_at"] = now_local_text()
            self.pipeline_state.setdefault("steps", {})[name] = {
                "status": status,
                "updated_at": now_local_text(),
                **details,
            }
            save_json(self.pipeline_state_path, self.pipeline_state)

    def run_checked(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[Path] = None,
        capture: bool = False,
        env: Optional[Mapping[str, str]] = None,
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            list(command),
            cwd=str(cwd) if cwd else None,
            text=True,
            capture_output=capture,
            env=dict(env) if env else None,
            check=False,
        )
        if capture:
            if result.stdout:
                print(result.stdout, end="")
            if result.stderr:
                print(result.stderr, end="", file=sys.stderr)
        if result.returncode:
            raise RuntimeError(f"exit {result.returncode}: {' '.join(map(str, command))}")
        return result

    def stream_command(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[Path] = None,
        log_path: Path,
        line_handler: Optional[Callable[[str], None]] = None,
        begin_label: Optional[str] = None,
        env_extra: Optional[Mapping[str, str]] = None,
    ) -> None:
        process_env = os.environ.copy()
        process_env["PYTHONUNBUFFERED"] = "1"
        if env_extra:
            process_env.update(env_extra)
        self.log("Running: " + " ".join(map(str, command)))
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=process_env,
        )
        try:
            with log_path.open("a", encoding="utf-8") as live_log:
                if begin_label:
                    live_log.write(f"\n===== BEGIN {begin_label} =====\n")
                    live_log.flush()
                assert process.stdout is not None
                for line in process.stdout:
                    text = line.rstrip("\n")
                    self.latest_subprocess_lines.append(text)
                    print(line, end="", flush=True)
                    live_log.write(line)
                    live_log.flush()
                    if line_handler is not None:
                        line_handler(text)
                if begin_label:
                    live_log.write(f"===== END {begin_label} =====\n")
                    live_log.flush()
            returncode = process.wait()
            if returncode:
                raise RuntimeError(
                    f"subprocess failed with exit code={returncode}: {' '.join(map(str, command))}"
                )
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
            raise

    def ensure_inputs(self) -> None:
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.dataset_root}")
        if not self.train_data.is_dir():
            raise FileNotFoundError(f"Training folder not found: {self.train_data}")
        if not self.validation_data.is_dir():
            raise FileNotFoundError(f"Validation folder not found: {self.validation_data}")

        self.train_files = list_top_level_json(self.train_data)
        self.validation_files = list_top_level_json(self.validation_data)
        if len(self.train_files) != EXPECTED_TRAIN_COUNT:
            raise RuntimeError(
                f"training JSON count mismatch: got {len(self.train_files)}, "
                f"expected {EXPECTED_TRAIN_COUNT}"
            )
        if len(self.validation_files) != EXPECTED_VALIDATION_COUNT:
            raise RuntimeError(
                f"validation JSON count mismatch: got {len(self.validation_files)}, "
                f"expected {EXPECTED_VALIDATION_COUNT}"
            )

        self.log(
            f"Dataset ready: training={len(self.train_files)}, "
            f"validation={len(self.validation_files)}"
        )
        self.update_step(
            "inputs",
            "done",
            training_count=len(self.train_files),
            validation_count=len(self.validation_files),
        )

    def sync_repo(self) -> None:
        self.repo_root.parent.mkdir(parents=True, exist_ok=True)
        if (self.repo_root / ".git").is_dir():
            self.run_checked(["git", "-C", str(self.repo_root), "fetch", "--prune", "origin"])
            self.run_checked(["git", "-C", str(self.repo_root), "checkout", "--detach", self.args.repo_ref])
            self.run_checked(["git", "-C", str(self.repo_root), "reset", "--hard", self.args.repo_ref])
            self.run_checked(["git", "-C", str(self.repo_root), "clean", "-fd"])
        else:
            if self.repo_root.exists():
                shutil.rmtree(self.repo_root)
            self.run_checked(["git", "clone", self.args.repo_url, str(self.repo_root)])
            self.run_checked(["git", "-C", str(self.repo_root), "checkout", "--detach", self.args.repo_ref])

        repo_sha = self.run_checked(
            ["git", "-C", str(self.repo_root), "rev-parse", "HEAD"],
            capture=True,
        ).stdout.strip()
        self.log(f"Using upstream repo commit: {repo_sha}")
        self.update_step(
            "repo_sync",
            "done",
            repo_root=str(self.repo_root),
            repo_url=self.args.repo_url,
            repo_ref=self.args.repo_ref,
            repo_sha=repo_sha,
        )

    def load_upstream_modules(self) -> None:
        repo_path = str(self.repo_root)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        import prepare_ssif_dataset as prep  # type: ignore
        import ssif_core as core  # type: ignore

        self.load_station_records = core.load_station_records
        self.validate_event_split = core.validate_event_split
        self.common_cohort_keys = prep.common_cohort_keys
        self._fingerprint = prep._fingerprint
        self._read_event_metadata = prep._read_event_metadata
        self._event_audits = prep._event_audits
        self.validate_split = prep.validate_split
        self._write_csv = prep._write_csv
        self.update_step("upstream_imports", "done", repo_root=str(self.repo_root))

    def collect_environment(self) -> None:
        gpu_info: List[str] = []
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                gpu_info = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        except FileNotFoundError:
            gpu_info = []

        environment = {
            "created_at_utc": now_utc_text(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "torch_device_count": int(torch.cuda.device_count()),
            "torch_primary_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "nvidia_smi": gpu_info,
            "project_root": str(self.project_root),
            "dataset_root": str(self.dataset_root),
            "workspace_root": str(self.workspace_root),
        }
        save_json(self.environment_path, environment)
        self.log("Environment recorded at " + str(self.environment_path))
        self.update_step("environment", "done", environment_path=str(self.environment_path))

    def build_inventory_rows(self, files: Iterable[Path], source_role: str) -> List[Dict[str, Any]]:
        rows = []
        for file_path in files:
            rows.append(
                {
                    "source_role": source_role,
                    "basename": file_path.name,
                    "source_path": str(file_path.resolve()),
                    "sha256": sha256_file(file_path),
                    "nbytes": file_path.stat().st_size,
                }
            )
        return rows

    def inventory_hash(self, rows: Sequence[Mapping[str, Any]]) -> str:
        payload = [
            {key: row[key] for key in ("source_role", "basename", "sha256", "nbytes")}
            for row in sorted(rows, key=lambda item: (item["source_role"], item["basename"]))
        ]
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def stage_archive(self) -> None:
        self.train_inventory = self.build_inventory_rows(self.train_files, "training")
        self.validation_inventory = self.build_inventory_rows(self.validation_files, "validation")
        self.all_inventory = self.train_inventory + self.validation_inventory
        basenames = [row["basename"] for row in self.all_inventory]
        if len(basenames) != len(set(basenames)):
            raise RuntimeError("Duplicate basenames detected across training/validation")

        self.train_inventory_sha256 = self.inventory_hash(self.train_inventory)
        self.validation_inventory_sha256 = self.inventory_hash(self.validation_inventory)
        self.combined_inventory_sha256 = self.inventory_hash(self.all_inventory)

        if self.staged_archive.exists():
            shutil.rmtree(self.staged_archive)
        self.staged_archive.mkdir(parents=True, exist_ok=True)

        for row in self.all_inventory:
            target = self.staged_archive / row["basename"]
            source = Path(row["source_path"])
            target.symlink_to(source)
            resolved = target.resolve()
            if resolved != source.resolve():
                raise RuntimeError(f"symlink escape: {target} -> {resolved}")

        staged_files = list_top_level_json(self.staged_archive)
        if len(staged_files) != EXPECTED_STAGED_COUNT:
            raise RuntimeError(
                f"Staged archive count mismatch: got {len(staged_files)}, "
                f"expected {EXPECTED_STAGED_COUNT}"
            )
        if not all(path.is_symlink() for path in staged_files):
            raise RuntimeError("Staged archive contains non-symlink files")

        inventory_dir = self.prepared_dir / "source_inventory"
        inventory_dir.mkdir(parents=True, exist_ok=True)
        save_json(inventory_dir / "training_inventory.json", self.train_inventory)
        save_json(inventory_dir / "validation_inventory.json", self.validation_inventory)
        save_json(
            inventory_dir / "inventory_hashes.json",
            {
                "dataset_root": str(self.dataset_root),
                "training_inventory_sha256": self.train_inventory_sha256,
                "validation_inventory_sha256": self.validation_inventory_sha256,
                "combined_inventory_sha256": self.combined_inventory_sha256,
                "expected_counts": {
                    "training": EXPECTED_TRAIN_COUNT,
                    "validation": EXPECTED_VALIDATION_COUNT,
                    "staged": EXPECTED_STAGED_COUNT,
                },
            },
        )
        self.source_role_by_basename = {
            row["basename"]: row["source_role"] for row in self.all_inventory
        }
        self.log(
            f"Staged archive ready: {self.staged_archive} "
            f"({len(staged_files)} files, sha={self.combined_inventory_sha256})"
        )
        self.update_step(
            "stage_archive",
            "done",
            staged_archive=str(self.staged_archive),
            combined_inventory_sha256=self.combined_inventory_sha256,
            staged_count=len(staged_files),
        )

    def validate_archive(self) -> None:
        if self.args.skip_data_validation:
            self.update_step("archive_validation", "skipped")
            return

        records, archive_stats = self.load_station_records(
            self.staged_archive,
            min_full_valid_fraction=self.args.min_valid,
            min_series_length=max(self.args.windows),
            label_horizon=self.args.label_horizon,
            require_label_horizon=True,
        )
        train_records, train_stats = self.load_station_records(
            self.train_data,
            min_full_valid_fraction=self.args.min_valid,
            min_series_length=max(self.args.windows),
            label_horizon=self.args.label_horizon,
            require_label_horizon=True,
        )
        val_records, val_stats = self.load_station_records(
            self.validation_data,
            min_full_valid_fraction=self.args.min_valid,
            min_series_length=max(self.args.windows),
            label_horizon=self.args.label_horizon,
            require_label_horizon=True,
        )
        report = {
            "status": "ok",
            "loader": "ssif_core.load_station_records",
            "staged_archive": str(self.staged_archive.resolve()),
            "n_json_files_staged": EXPECTED_STAGED_COUNT,
            "stats_staged": archive_stats,
            "stats_training_source": train_stats,
            "stats_validation_source": val_stats,
        }
        save_json(self.report_dir / "archive_validation.json", report)
        del records, train_records, val_records
        self.log("Archive validation passed")
        self.update_step(
            "archive_validation",
            "done",
            report_path=str(self.report_dir / "archive_validation.json"),
        )

    def formal_policy_dict(self) -> Dict[str, Any]:
        return {
            "policy": "preassigned_training_plus_stratified_validation_pool",
            "seed": self.args.seed,
            "validation_pool_ratios": {"validation": 0.50, "calibration": 0.25, "test": 0.25},
            "magnitude_bins": "0.5",
            "train_source": "training",
            "non_train_source": "validation",
            "combined_inventory_sha256": self.combined_inventory_sha256,
            "windows": self.args.windows,
            "label_horizon": self.args.label_horizon,
            "min_label_valid_fraction": self.args.min_valid,
            "min_window_valid_fraction": self.args.min_valid,
        }

    def build_formal_manifest(self) -> Dict[str, Any]:
        metadata, event_sources, file_audit = self._read_event_metadata(self.staged_archive)
        duplicate_ids = {event_id: files for event_id, files in event_sources.items() if len(files) > 1}
        if duplicate_ids:
            raise RuntimeError(f"duplicate event IDs in staged archive: {len(duplicate_ids)}")

        records, load_stats = self.load_station_records(
            self.staged_archive,
            min_full_valid_fraction=self.args.min_valid,
            min_series_length=max(self.args.windows),
            label_horizon=self.args.label_horizon,
            require_label_horizon=True,
        )
        common_keys = self.common_cohort_keys(records, self.args.windows, self.args.min_valid)
        events = self._event_audits(records, metadata, common_keys)
        events = [event for event in events if event.n_common_records > 0]
        allowed = {event.event_id for event in events}
        records = [record for record in records if record.event_id in allowed]
        common_keys = {key for key in common_keys if key.split("\t", 1)[0] in allowed}

        source_by_event_id = {}
        for event in events:
            base = Path(event.source_file).name
            role = self.source_role_by_basename.get(base)
            if role is None:
                raise RuntimeError(
                    f"event {event.event_id} source file not found in inventory: {event.source_file}"
                )
            source_by_event_id[event.event_id] = role

        train_events = [event for event in events if source_by_event_id[event.event_id] == "training"]
        val_pool_events = [event for event in events if source_by_event_id[event.event_id] == "validation"]
        eligible_basenames = {Path(event.source_file).name for event in events}
        excluded = [row for row in self.all_inventory if row["basename"] not in eligible_basenames]

        val_items = [(event.event_id, event.magnitude) for event in val_pool_events]
        val_roles, global_target, bin_quota = allocate_validation_pool(val_items, seed=self.args.seed)
        splits = {
            "train": sorted(event.event_id for event in train_events),
            "validation": val_roles["validation"],
            "calibration": val_roles["calibration"],
            "test": val_roles["test"],
        }

        config = {
            "format_version": 3,
            "windows": list(self.args.windows),
            "label_horizon": self.args.label_horizon,
            "min_label_valid_fraction": self.args.min_valid,
            "min_window_valid_fraction": self.args.min_valid,
            "cohort": "common_EW10_to_EW40",
            "split_policy": self.formal_policy_dict(),
            "split_seed": self.args.seed,
        }
        fingerprint = self._fingerprint(events, records, config)
        validation = self.validate_split(splits, [event.event_id for event in events])
        if not validation["valid"]:
            raise RuntimeError(f"formal split validation failed: {validation}")

        cohort_records = [
            record for record in records if f"{record.event_id}\t{record.station_id}" in common_keys
        ]
        split_check = self.validate_event_split(
            splits,
            cohort_records,
            required_groups=("train", "validation", "calibration", "test"),
            require_complete_coverage=True,
        )
        if not split_check["valid"]:
            raise RuntimeError(f"formal split does not cover common cohort: {split_check}")

        split_membership_sha = membership_sha256(splits)
        manifest = {
            **config,
            "data_root": str(self.staged_archive.resolve()),
            "data_fingerprint_sha256": fingerprint,
            "split_membership_sha256": split_membership_sha,
            "splits": splits,
            "validation": validation,
            "n_events": len(events),
            "n_station_records": len(records),
            "n_common_cohort_records": len(common_keys),
            "source_counts": {
                "training_files": EXPECTED_TRAIN_COUNT,
                "validation_files": EXPECTED_VALIDATION_COUNT,
                "eligible_train_events": len(splits["train"]),
                "eligible_validation_pool_events": len(val_pool_events),
                "excluded_source_files": len(excluded),
            },
            "role_counts": {key: len(value) for key, value in splits.items()},
            "validation_pool_global_targets": global_target,
            "training_inventory_sha256": self.train_inventory_sha256,
            "validation_inventory_sha256": self.validation_inventory_sha256,
            "combined_inventory_sha256": self.combined_inventory_sha256,
        }

        self.prepared_dir.mkdir(parents=True, exist_ok=True)
        save_json(self.prepared_dir / "split_manifest.json", manifest)
        save_json(
            self.prepared_dir / "split_distribution.json",
            {
                "role_counts": manifest["role_counts"],
                "validation_pool_global_targets": global_target,
                "bin_quota": {bucket: quota for bucket, quota in bin_quota.items()},
            },
        )
        save_json(
            self.prepared_dir / "audit_summary.json",
            {
                "n_duplicate_event_ids": 0,
                "duplicate_event_ids": {},
                "loader": load_stats,
                "n_events_used": len(events),
                "n_records_used": len(records),
                "n_common_cohort_records": len(common_keys),
                "excluded_source_files": excluded,
                "data_fingerprint_sha256": fingerprint,
                "split_membership_sha256": split_membership_sha,
                "policy": self.formal_policy_dict(),
            },
        )

        split_rows = []
        by_id = {event.event_id: event for event in events}
        for name in ("train", "validation", "calibration", "test"):
            for event_id in splits[name]:
                row = asdict(by_id[event_id])
                row["split"] = name
                row["source_role"] = source_by_event_id[event_id]
                row["magnitude_bin_0p5"] = magnitude_bin_0p5(by_id[event_id].magnitude)
                split_rows.append(row)
        self._write_csv(
            self.prepared_dir / "event_split.csv",
            split_rows,
            [
                "split",
                "source_role",
                "magnitude_bin_0p5",
                "event_id",
                "source_file",
                "origin_time",
                "magnitude",
                "n_station_records",
                "n_common_records",
                "has_event_positive",
                "max_final_class",
            ],
        )
        self._write_csv(
            self.prepared_dir / "file_audit.csv",
            file_audit,
            ["source_file", "status", "error", "event_id", "origin_time", "n_raw_stations"],
        )
        return manifest

    def existing_formal_is_compatible(self, manifest: Mapping[str, Any]) -> bool:
        policy = manifest.get("split_policy") or {}
        try:
            same_root = Path(str(manifest.get("data_root", ""))).resolve() == self.staged_archive.resolve()
        except Exception:
            same_root = str(manifest.get("data_root", "")) == str(self.staged_archive.resolve())
        return (
            same_root
            and list(manifest.get("windows", [])) == list(self.args.windows)
            and int(manifest.get("label_horizon", -1)) == self.args.label_horizon
            and policy.get("policy") == "preassigned_training_plus_stratified_validation_pool"
            and int(policy.get("seed", -1)) == self.args.seed
            and policy.get("combined_inventory_sha256") == self.combined_inventory_sha256
            and manifest.get("combined_inventory_sha256") == self.combined_inventory_sha256
        )

    def ensure_formal_manifest(self) -> None:
        if self.args.rebuild_split:
            raise RuntimeError(
                "rebuild_split is disabled to protect the frozen formal split. "
                f"Change PREPARED_VERSION if policy or data changes (current {PREPARED_VERSION})."
            )

        if self.split_manifest.is_file():
            manifest = load_json(self.split_manifest)
            if not self.existing_formal_is_compatible(manifest):
                raise RuntimeError(
                    "Existing split_manifest.json does not match current inventory/policy. "
                    f"Use a new prepared version instead of overwriting {self.split_manifest}."
                )
            self.log(f"Loaded frozen formal split: {self.split_manifest}")
        else:
            manifest = self.build_formal_manifest()
            self.log(f"Created formal split: {self.split_manifest}")

        if not manifest["validation"]["valid"]:
            raise RuntimeError("Formal split manifest is marked invalid")

        self.manifest = manifest
        self.update_step(
            "formal_manifest",
            "done",
            split_manifest=str(self.split_manifest),
            data_fingerprint_sha256=manifest["data_fingerprint_sha256"],
            split_membership_sha256=manifest.get("split_membership_sha256"),
            role_counts=manifest.get("role_counts"),
        )

    def ensure_quick_split(self) -> None:
        if not self.quick_split_manifest.is_file():
            self.quick_diag_dir.mkdir(parents=True, exist_ok=True)
            self.run_checked(
                [
                    sys.executable,
                    "prepare_ssif_dataset.py",
                    "audit-split",
                    "--data-dir",
                    str(self.train_data),
                    "--output-dir",
                    str(self.quick_diag_dir),
                    "--windows",
                    *map(str, self.args.windows),
                    "--label-horizon",
                    str(self.args.label_horizon),
                    "--min-label-valid-fraction",
                    str(self.args.min_valid),
                    "--min-window-valid-fraction",
                    str(self.args.min_valid),
                    "--train-ratio",
                    "0.70",
                    "--validation-ratio",
                    "0.10",
                    "--calibration-ratio",
                    "0.10",
                    "--test-ratio",
                    "0.10",
                    "--split-candidates",
                    "5000",
                    "--seed",
                    str(self.args.seed),
                ],
                cwd=self.repo_root,
            )
        quick_manifest = load_json(self.quick_split_manifest)
        if not quick_manifest["validation"]["valid"]:
            raise RuntimeError("Quick diagnostic split manifest is invalid")
        if self.manifest is None:
            raise RuntimeError("Formal manifest must be ready before quick split validation")
        formal_non_train = (
            set(self.manifest["splits"]["validation"])
            | set(self.manifest["splits"]["calibration"])
            | set(self.manifest["splits"]["test"])
        )
        quick_all = set().union(*(set(values) for values in quick_manifest["splits"].values()))
        if quick_all & formal_non_train:
            raise RuntimeError("Quick diagnostic split leaked formal validation-pool events")
        self.log(f"Quick diagnostic split ready: {self.quick_split_manifest}")
        self.update_step(
            "quick_split",
            "done",
            quick_split_manifest=str(self.quick_split_manifest),
        )

    def train_command(
        self,
        output_dir: Path,
        windows: Sequence[int],
        epochs: int,
        *,
        data_dir: Path,
        split_manifest: Path,
    ) -> List[str]:
        command = [
            sys.executable,
            "train_ssif_v3.py",
            "train-all",
            "--data-dir",
            str(data_dir),
            "--split-manifest",
            str(split_manifest),
            "--output-dir",
            str(output_dir),
            "--windows",
            *map(str, windows),
            "--label-horizon",
            str(self.args.label_horizon),
            "--cohort",
            "common",
            "--epochs",
            str(epochs),
            "--batch-size",
            str(self.args.batch_size),
            "--eval-batch-size",
            str(self.args.eval_batch_size),
            "--lr",
            "3e-4",
            "--weight-decay",
            "1e-2",
            "--warmup-ratio",
            "0.10",
            "--min-precision",
            str(self.args.min_precision),
            "--hidden-size",
            "192",
            "--num-layers",
            "4",
            "--num-heads",
            "4",
            "--ff-mult",
            "2",
            "--dropout",
            "0.1",
            "--conv1",
            "96",
            "--conv2",
            "192",
            "--loss-cls",
            "0.45",
            "--loss-alert",
            "0.35",
            "--loss-ordinal",
            "0.15",
            "--loss-consistency",
            "0.05",
            "--seed",
            str(self.args.seed),
            "--window-seed-mode",
            "same",
            "--patience",
            "6",
            "--workers",
            str(self.args.workers),
            "--parallel-windows",
            str(self.args.parallel_windows),
            "--device",
            self.args.device,
        ]
        if torch.cuda.is_available() and self.args.amp:
            command.append("--amp")
        return command

    def inspect_window_completion(
        self,
        model_root: Path,
        window: int,
        *,
        manifest_fingerprint: Optional[str],
        require_fingerprint: bool,
    ) -> Dict[str, Any]:
        label = f"EW{int(window):02d}"
        run_dir = model_root / label
        info: Dict[str, Any] = {
            "window": label,
            "run_dir": str(run_dir),
            "complete": False,
            "action": "train",
            "reason": "",
            "best_epoch": None,
            "threshold": None,
            "test_f1": None,
            "fingerprint_ok": None,
            "missing": [],
        }
        if not run_dir.is_dir():
            info["reason"] = "run directory is missing"
            info["missing"] = list(REQUIRED_WINDOW_ARTIFACTS)
            return info

        missing = [name for name in REQUIRED_WINDOW_ARTIFACTS if not (run_dir / name).is_file()]
        info["missing"] = missing
        if missing:
            info["reason"] = "missing artifacts: " + ", ".join(missing)
            return info

        try:
            history = load_json(run_dir / "history.json")
            metrics = load_json(run_dir / "metrics.json")
            payload = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        except Exception as exc:
            info["reason"] = f"unreadable artifact: {type(exc).__name__}: {exc}"
            return info

        if not isinstance(history, list) or not history:
            info["reason"] = "history.json is empty or invalid"
            return info
        for key in ("validation", "calibration", "test"):
            if key not in metrics or not isinstance(metrics[key], dict):
                info["reason"] = f"metrics.json missing {key}"
                return info

        checkpoint_window = payload.get("window")
        if checkpoint_window is not None and int(checkpoint_window) != int(window):
            info["reason"] = f"best.pt window={checkpoint_window} does not match target {window}"
            return info

        metadata = payload.get("training_metadata") or {}
        info["best_epoch"] = metadata.get("best_epoch")
        info["threshold"] = payload.get("alert_probability_threshold")
        try:
            info["test_f1"] = metrics["test"]["alert"]["f1"]
        except Exception:
            info["test_f1"] = None

        fingerprint_checkpoint = metadata.get("data_fingerprint_sha256")
        if manifest_fingerprint and fingerprint_checkpoint:
            info["fingerprint_ok"] = fingerprint_checkpoint == manifest_fingerprint
            if require_fingerprint and not info["fingerprint_ok"]:
                info["reason"] = "checkpoint fingerprint does not match current split manifest"
                return info
        elif manifest_fingerprint and require_fingerprint:
            info["fingerprint_ok"] = None
            info["reason"] = "checkpoint is missing formal fingerprint metadata"
            return info

        info["complete"] = True
        info["action"] = "skip"
        info["reason"] = "completed artifacts are reusable"
        return info

    def inspect_quick_completion(self) -> Dict[str, Any]:
        return self.inspect_window_completion(
            self.quick_model_dir,
            QUICK_WINDOW,
            manifest_fingerprint=None,
            require_fingerprint=False,
        )

    def inspect_formal_completion(self, window: int) -> Dict[str, Any]:
        if self.manifest is None:
            raise RuntimeError("Formal manifest not loaded")
        return self.inspect_window_completion(
            self.full_model_dir,
            window,
            manifest_fingerprint=self.manifest.get("data_fingerprint_sha256"),
            require_fingerprint=True,
        )

    def run_quick_training(self) -> None:
        if self.args.skip_quick:
            self.log("Skipping quick diagnostic because --skip-quick was set")
            self.update_step("quick_training", "skipped")
            return

        status = self.inspect_quick_completion()
        if status["complete"]:
            self.log("Quick EW10 checkpoint already exists; skipping quick training")
            self.update_step(
                "quick_training",
                "done",
                result="skipped_existing",
                run_dir=status["run_dir"],
            )
            return

        if self.quick_model_dir.exists() and any(self.quick_model_dir.iterdir()):
            shutil.rmtree(self.quick_model_dir)
        command = self.train_command(
            self.quick_model_dir,
            [QUICK_WINDOW],
            1,
            data_dir=self.train_data,
            split_manifest=self.quick_split_manifest,
        )
        self.stream_command(
            command,
            cwd=self.repo_root,
            log_path=self.report_dir / "quick_training.log",
            begin_label="QUICK_EW10",
        )
        final_status = self.inspect_quick_completion()
        if not final_status["complete"]:
            raise RuntimeError(f"Quick training ended with incomplete artifacts: {final_status['reason']}")
        self.log("Quick EW10 diagnostic training complete")
        self.update_step(
            "quick_training",
            "done",
            result="trained",
            run_dir=final_status["run_dir"],
        )

    def _new_progress_rows(self) -> Dict[int, Dict[str, Any]]:
        return {
            window: {
                "window": f"EW{window:02d}",
                "status": "waiting",
                "epoch": 0,
                "max_epoch": self.args.full_epochs,
                "progress": "0%",
                "loss": None,
                "val_AP": None,
                "threshold": None,
                "precision": None,
                "POD": None,
                "F1": None,
                "elapsed": "00:00:00",
            }
            for window in self.args.windows
        }

    def progress_rows(self) -> List[Dict[str, Any]]:
        return [self.full_progress[window] for window in self.args.windows]

    def save_formal_progress(self, overall_status: str, message: str) -> None:
        with self.progress_lock:
            payload = {
                "updated_at": now_local_text(),
                "overall_status": overall_status,
                "message": message,
                "current_stage": self.current_stage,
                "training_mode": "local_terminal_runner",
                "skip_completed_windows": True,
                "force_retrain_windows": sorted(int(value) for value in self.args.force_retrain_windows),
                "parallel_ew_jobs": int(self.args.parallel_windows),
                "last_log_lines": list(self.latest_subprocess_lines),
                "model_dir": str(self.full_model_dir),
                "live_log": str(self.live_log_path),
                "windows": self.progress_rows(),
            }
            save_json(self.progress_path, payload)

    def print_progress_table(self) -> None:
        rows = []
        for row in self.progress_rows():
            rows.append(
                {
                    "window": row["window"],
                    "status": row["status"],
                    "epoch": row["epoch"],
                    "max_epoch": row["max_epoch"],
                    "progress": row["progress"],
                    "loss": "" if row["loss"] is None else f"{row['loss']:.4f}",
                    "val_AP": "" if row["val_AP"] is None else f"{row['val_AP']:.4f}",
                    "threshold": "" if row["threshold"] is None else f"{row['threshold']:.3f}",
                    "P": "" if row["precision"] is None else f"{row['precision']:.3f}",
                    "POD": "" if row["POD"] is None else f"{row['POD']:.3f}",
                    "F1": "" if row["F1"] is None else f"{row['F1']:.3f}",
                    "elapsed": row["elapsed"],
                }
            )
        print_table(
            rows,
            ["window", "status", "epoch", "max_epoch", "progress", "loss", "val_AP", "threshold", "P", "POD", "F1", "elapsed"],
        )

    def formal_completion_rows(self) -> List[Dict[str, Any]]:
        return [self.inspect_formal_completion(window) for window in self.args.windows]

    def prepare_formal_training(self) -> None:
        if self.manifest is None:
            raise RuntimeError("Formal manifest must be ready before training")
        if not self.staged_archive.is_dir():
            raise RuntimeError(f"Staged archive does not exist: {self.staged_archive}")
        if not self.split_manifest.is_file():
            raise RuntimeError(f"Frozen split manifest does not exist: {self.split_manifest}")

        self.formal_overall_started_at = time.time()
        self.current_stage = "formal_training_prepared"
        self.full_progress = self._new_progress_rows()

        status_rows = self.formal_completion_rows()
        completed: List[str] = []
        pending: List[str] = []
        force_set = {int(value) for value in self.args.force_retrain_windows}
        for row in status_rows:
            window = int(row["window"].replace("EW", ""))
            if row["complete"] and window not in force_set:
                self.full_progress[window]["status"] = "completed_skip"
                self.full_progress[window]["progress"] = "100%"
                self.full_progress[window]["threshold"] = row["threshold"]
                self.full_progress[window]["F1"] = row["test_f1"]
                completed.append(row["window"])
            else:
                self.full_progress[window]["status"] = "queued"
                pending.append(row["window"])

        self.save_formal_progress(
            "prepared",
            f"completed={completed}; pending={pending}; force={sorted(force_set)}",
        )
        self.log(f"Formal training prepared. Completed={completed or ['none']} Pending={pending or ['none']}")
        self.print_progress_table()
        self.update_step(
            "formal_prepare",
            "done",
            completed=completed,
            pending=pending,
            progress_path=str(self.progress_path),
        )

    def handle_training_line(self, line: str) -> None:
        start_match = START_PATTERN.search(line)
        if start_match:
            window = int(start_match.group(1))
            self.window_started_at.setdefault(window, time.time())
            self.full_progress[window]["status"] = "training"
            self.current_stage = f"EW{window:02d}_training"
            self.save_formal_progress("running", f"EW{window:02d} start")
            self.print_progress_table()
            return

        epoch_match = EPOCH_PATTERN.search(line)
        if epoch_match:
            window = int(epoch_match.group(1))
            epoch = int(epoch_match.group(2))
            max_epoch = int(epoch_match.group(3))
            self.current_stage = f"EW{window:02d}_epoch_{epoch}"
            self.window_started_at.setdefault(window, time.time())
            self.full_progress[window].update(
                {
                    "status": "training",
                    "epoch": epoch,
                    "max_epoch": max_epoch,
                    "progress": f"{epoch / max_epoch:.0%}",
                    "loss": float(epoch_match.group(4)),
                    "val_AP": float(epoch_match.group(5)),
                    "threshold": float(epoch_match.group(6)),
                    "precision": float(epoch_match.group(7)),
                    "POD": float(epoch_match.group(8)),
                    "F1": float(epoch_match.group(9)),
                    "elapsed": seconds_text(time.time() - self.window_started_at[window]),
                }
            )
            self.save_formal_progress("running", f"EW{window:02d} epoch {epoch}/{max_epoch}")
            self.print_progress_table()
            return

        early_stop_match = EARLY_STOP_PATTERN.search(line)
        if early_stop_match:
            window = int(early_stop_match.group(1))
            self.full_progress[window]["status"] = "early_stop_eval"
            self.save_formal_progress(
                "running",
                f"EW{window:02d} early stop at epoch {early_stop_match.group(2)}",
            )
            self.print_progress_table()
            return

        finished_match = FINISHED_PATTERN.search(line)
        if finished_match:
            window = int(finished_match.group(1))
            self.full_progress[window]["status"] = "completed"
            self.full_progress[window]["progress"] = "100%"
            self.full_progress[window]["threshold"] = float(finished_match.group(3))
            self.full_progress[window]["F1"] = float(finished_match.group(4))
            if window in self.window_started_at:
                self.full_progress[window]["elapsed"] = seconds_text(
                    time.time() - self.window_started_at[window]
                )
            self.save_formal_progress("running", f"EW{window:02d} finished")
            self.print_progress_table()

    def run_formal_window(self, window: int, gpu_id: Optional[int] = None) -> Dict[str, Any]:
        if self.manifest is None:
            raise RuntimeError("Formal manifest must be loaded")
        force = int(window) in {int(value) for value in self.args.force_retrain_windows}
        status = self.inspect_formal_completion(window)
        self.log(f"Preflight {status['window']}: {status['reason']}")

        if status["complete"] and not force:
            self.full_progress[window]["status"] = "completed_skip"
            self.full_progress[window]["progress"] = "100%"
            self.full_progress[window]["threshold"] = status["threshold"]
            self.full_progress[window]["F1"] = status["test_f1"]
            self.current_stage = f"EW{window:02d}_skipped"
            self.save_formal_progress("running", f"EW{window:02d} already complete; skipped")
            self.print_progress_table()
            return {"window": window, "status": "skipped_existing", "inspection": status}

        label = f"EW{int(window):02d}"
        if force and (self.full_model_dir / label).exists():
            shutil.rmtree(self.full_model_dir / label)

        self.full_progress[window]["status"] = "training"
        self.full_progress[window]["max_epoch"] = self.args.full_epochs
        self.window_started_at[window] = time.time()
        self.current_stage = f"{label}_training"
        self.save_formal_progress("running", f"{label} starting")
        self.print_progress_table()

        command = self.train_command(
            self.full_model_dir,
            [window],
            self.args.full_epochs,
            data_dir=self.staged_archive,
            split_manifest=self.split_manifest,
        )
        if "--parallel-windows" in command:
            index = command.index("--parallel-windows")
            command[index + 1] = "1"
        env_extra = None
        if gpu_id is not None:
            env_extra = {"CUDA_VISIBLE_DEVICES": str(gpu_id)}
            self.log(f"{label} assigned to GPU {gpu_id}")

        try:
            self.stream_command(
                command,
                cwd=self.repo_root,
                log_path=self.live_log_path,
                line_handler=self.handle_training_line,
                begin_label=label,
                env_extra=env_extra,
            )
            post = self.inspect_formal_completion(window)
            if not post["complete"]:
                raise RuntimeError(f"{label} ended with incomplete artifacts: {post['reason']}")
            self.full_progress[window]["status"] = "completed"
            self.full_progress[window]["progress"] = "100%"
            self.full_progress[window]["threshold"] = post["threshold"]
            self.full_progress[window]["F1"] = post["test_f1"]
            self.current_stage = f"{label}_completed"
            self.save_formal_progress("running", f"{label} completed")
            self.print_progress_table()
            return {"window": window, "status": "trained", "inspection": post}
        except BaseException as exc:
            self.full_progress[window]["status"] = (
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            )
            self.current_stage = f"{label}_failed"
            self.save_formal_progress(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                f"{type(exc).__name__}: {exc}",
            )
            self.print_progress_table()
            raise

    def finalize_formal_training(self) -> None:
        if self.manifest is None:
            raise RuntimeError("Formal manifest must be loaded")

        status_rows = self.formal_completion_rows()
        missing: List[str] = []
        summary: List[Dict[str, Any]] = []
        for row in status_rows:
            window = int(row["window"].replace("EW", ""))
            if not row["complete"]:
                missing.append(row["window"])
                self.full_progress[window]["status"] = "incomplete"
                continue
            run_dir = self.full_model_dir / row["window"]
            metrics = load_json(run_dir / "metrics.json")
            payload = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            metadata = payload.get("training_metadata") or {}
            summary.append(
                {
                    "window": window,
                    "best_epoch": metadata.get("best_epoch"),
                    "threshold": payload.get("alert_probability_threshold"),
                    "validation": metrics.get("validation"),
                    "calibration": metrics.get("calibration"),
                    "test": metrics.get("test"),
                }
            )
            self.full_progress[window]["status"] = "completed"
            self.full_progress[window]["progress"] = "100%"

        self.print_progress_table()
        if missing:
            message = "Incomplete formal windows: " + ", ".join(missing)
            self.save_formal_progress("failed", message)
            raise RuntimeError(message)

        summary.sort(key=lambda item: item["window"])
        save_json(self.full_model_dir / "summary.json", summary)
        csv_lines = [
            "window,best_epoch,threshold,precision,pod,f1,fpr,test_n",
        ]
        rows = []
        for item in summary:
            alert = item["test"]["alert"]
            csv_lines.append(
                ",".join(
                    [
                        f"EW{int(item['window']):02d}",
                        str(item["best_epoch"]),
                        str(item["threshold"]),
                        str(alert["precision"]),
                        str(alert["pod"]),
                        str(alert["f1"]),
                        str(alert["fpr"]),
                        str(item["test"]["n_samples"]),
                    ]
                )
            )
            rows.append(
                {
                    "window": f"EW{int(item['window']):02d}",
                    "best_epoch": item["best_epoch"],
                    "threshold": f"{item['threshold']:.3f}",
                    "precision": f"{alert['precision']:.3f}",
                    "POD": f"{alert['pod']:.3f}",
                    "F1": f"{alert['f1']:.3f}",
                    "FPR": f"{alert['fpr']:.3f}",
                    "test_n": item["test"]["n_samples"],
                }
            )
        self.summary_csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        print_table(rows, ["window", "best_epoch", "threshold", "precision", "POD", "F1", "FPR", "test_n"])

        total_elapsed = seconds_text(time.time() - (self.formal_overall_started_at or time.time()))
        self.current_stage = "completed"
        message = f"Formal EW10-EW40 training complete; total elapsed {total_elapsed}."
        self.save_formal_progress("completed", message)
        self.update_step(
            "formal_training",
            "done",
            summary_path=str(self.full_model_dir / "summary.json"),
            csv_path=str(self.summary_csv_path),
            live_log=str(self.live_log_path),
            progress_path=str(self.progress_path),
        )
        self.log(message)

    def write_run_inventory(self) -> None:
        if self.manifest is None:
            raise RuntimeError("Formal manifest must be loaded")
        inventory = {
            "created_at_utc": now_utc_text(),
            "project_root": str(self.project_root),
            "dataset_root": str(self.dataset_root.resolve()),
            "train_data": str(self.train_data.resolve()),
            "validation_data": str(self.validation_data.resolve()),
            "staged_archive": str(self.staged_archive.resolve()),
            "training_inventory_sha256": self.train_inventory_sha256,
            "validation_inventory_sha256": self.validation_inventory_sha256,
            "combined_inventory_sha256": self.combined_inventory_sha256,
            "data_fingerprint_sha256": self.manifest["data_fingerprint_sha256"],
            "split_membership_sha256": self.manifest.get("split_membership_sha256"),
            "split_manifest": str(self.split_manifest),
            "quick_split_manifest": str(self.quick_split_manifest),
            "prepared_version": PREPARED_VERSION,
            "split_policy": self.manifest.get("split_policy"),
            "role_counts": {key: len(value) for key, value in self.manifest["splits"].items()},
            "source_counts": self.manifest.get("source_counts"),
            "quick_model_dir": str(self.quick_model_dir),
            "full_model_dir": str(self.full_model_dir),
            "windows": list(self.args.windows),
            "seed": self.args.seed,
            "label_horizon": self.args.label_horizon,
            "min_valid_fraction": self.args.min_valid,
            "min_precision": self.args.min_precision,
            "flags": {
                "quick": not self.args.skip_quick,
                "formal": not self.args.skip_formal,
            },
        }
        save_json(self.report_dir / "run_inventory.json", inventory)
        self.update_step(
            "run_inventory",
            "done",
            inventory_path=str(self.report_dir / "run_inventory.json"),
        )

    def show_status(self) -> None:
        print("Project root:", self.project_root)
        print("Dataset root:", self.dataset_root)
        print("Workspace root:", self.workspace_root)
        print("Repo root:", self.repo_root)
        print("Pipeline state:", self.pipeline_state_path)
        print("Formal progress:", self.progress_path)
        if self.pipeline_state_path.is_file():
            state = load_json(self.pipeline_state_path)
            steps = state.get("steps", {})
            rows = [{"step": key, "status": value.get("status"), "updated_at": value.get("updated_at")} for key, value in steps.items()]
            print_table(rows, ["step", "status", "updated_at"])
        if self.progress_path.is_file():
            payload = load_json(self.progress_path)
            print("\nCurrent stage:", payload.get("current_stage"))
            print("Overall status:", payload.get("overall_status"))
            print("Message:", payload.get("message"))
            print_table(payload.get("windows", []), ["window", "status", "epoch", "max_epoch", "progress", "F1", "elapsed"])

    def run(self) -> None:
        if self.args.status_only:
            self.show_status()
            return

        self.ensure_inputs()
        self.sync_repo()
        self.load_upstream_modules()
        self.collect_environment()
        self.stage_archive()
        self.validate_archive()
        self.ensure_formal_manifest()
        self.ensure_quick_split()
        self.run_quick_training()
        if self.args.skip_formal:
            self.log("Skipping formal training because --skip-formal was set")
            self.update_step("formal_training", "skipped")
        else:
            self.prepare_formal_training()
            if self.args.gpu_ids and self.args.parallel_windows > 1:
                gpu_ids = list(self.args.gpu_ids[: self.args.parallel_windows])
                pending_windows = [
                    int(window)
                    for window in self.args.windows
                    if not self.inspect_formal_completion(int(window))["complete"]
                    or int(window) in set(self.args.force_retrain_windows)
                ]
                self.log(
                    f"Parallel formal training: windows={pending_windows}, "
                    f"GPUs={gpu_ids}"
                )
                with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
                    futures = {
                        executor.submit(
                            self.run_formal_window,
                            window,
                            gpu_ids[index % len(gpu_ids)],
                        ): window
                        for index, window in enumerate(pending_windows)
                    }
                    for future in as_completed(futures):
                        future.result()
            else:
                for window in self.args.windows:
                    self.run_formal_window(int(window))
            self.finalize_formal_training()
        self.write_run_inventory()


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Run the SSIF_V3 local training pipeline with resumable, per-window progress "
            "tracking and skip-on-rerun behavior."
        )
    )
    parser.add_argument("--project-root", default=str(project_root))
    parser.add_argument("--dataset-root", default=str(project_root / "Data_formodel"))
    parser.add_argument("--workspace-root", default=str(project_root / "local_workspace"))
    parser.add_argument("--repo-root", default=str(project_root / "_vendor" / "SSIF_V3_repo"))
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--repo-ref", default=REPO_REF)
    parser.add_argument("--windows", nargs="+", type=int, default=list(DEFAULT_WINDOWS))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--label-horizon", type=int, default=DEFAULT_LABEL_HORIZON)
    parser.add_argument("--min-valid", type=float, default=DEFAULT_MIN_VALID)
    parser.add_argument("--min-precision", type=float, default=DEFAULT_MIN_PRECISION)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--parallel-windows", type=int, default=1)
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        type=int,
        default=[],
        help="Run independent EW windows concurrently on these GPU IDs.",
    )
    parser.add_argument("--full-epochs", type=int, default=DEFAULT_FULL_EPOCHS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--skip-data-validation", action="store_true")
    parser.add_argument("--skip-quick", action="store_true")
    parser.add_argument("--skip-formal", action="store_true")
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--rebuild-split", action="store_true")
    parser.add_argument("--force-retrain-windows", nargs="*", type=int, default=[])
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.windows = list(sorted(set(args.windows)))
    if any(window < 10 for window in args.windows):
        raise SystemExit("EW05 has been removed; all requested windows must be >= 10.")
    runner = LocalTrainingRunner(args)
    runner.run()


if __name__ == "__main__":
    main()
