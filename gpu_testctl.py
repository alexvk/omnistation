#!/usr/bin/env python3
"""
gpu-testctl: GPU test orchestration with nvidia-smi telemetry and a terminal UI.

The utility intentionally uses only the Python standard library. It relies on
`nvidia-smi` for telemetry and launches user-provided GPU workloads so it can
work with gpu-burn, DCGM diagnostics, PyTorch jobs, CUDA samples, or local
validation binaries without baking in one test framework.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import json
import os
import pathlib
import platform
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def format_timestamp(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).strftime(ISO_FORMAT)


def parse_float(value: str) -> Optional[float]:
    value = value.strip()
    if not value or value.upper() in {"N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_int(value: str) -> Optional[int]:
    number = parse_float(value)
    if number is None:
        return None
    return int(number)


def parse_str(value: str) -> str:
    value = value.strip()
    if value.upper() in {"N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"}:
        return ""
    return value


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    query: str
    key: str
    label: str
    parser: Callable[[str], Any]


FIELD_SPECS: Tuple[FieldSpec, ...] = (
    FieldSpec("index", "index", "GPU", parse_int),
    FieldSpec("uuid", "uuid", "UUID", parse_str),
    FieldSpec("name", "name", "Name", parse_str),
    FieldSpec("temperature.gpu", "temp_c", "Temp C", parse_float),
    FieldSpec("utilization.gpu", "util_gpu_pct", "GPU %", parse_float),
    FieldSpec("utilization.memory", "util_mem_pct", "Mem %", parse_float),
    FieldSpec("memory.used", "memory_used_mib", "Mem Used MiB", parse_float),
    FieldSpec("memory.total", "memory_total_mib", "Mem Total MiB", parse_float),
    FieldSpec("power.draw", "power_draw_w", "Power W", parse_float),
    FieldSpec("power.limit", "power_limit_w", "Power Limit W", parse_float),
    FieldSpec("fan.speed", "fan_speed_pct", "Fan %", parse_float),
    FieldSpec("clocks.sm", "clock_sm_mhz", "SM MHz", parse_float),
    FieldSpec("clocks.mem", "clock_mem_mhz", "Mem MHz", parse_float),
    FieldSpec(
        "ecc.errors.uncorrected.volatile.total",
        "ecc_volatile_uncorrected",
        "Volatile UECC",
        parse_int,
    ),
)


@dataclasses.dataclass
class GpuSample:
    collected_at: str
    index: int
    uuid: str
    name: str
    temp_c: Optional[float]
    util_gpu_pct: Optional[float]
    util_mem_pct: Optional[float]
    memory_used_mib: Optional[float]
    memory_total_mib: Optional[float]
    power_draw_w: Optional[float]
    power_limit_w: Optional[float]
    fan_speed_pct: Optional[float]
    clock_sm_mhz: Optional[float]
    clock_mem_mhz: Optional[float]
    ecc_volatile_uncorrected: Optional[int]

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def memory_used_pct(self) -> Optional[float]:
        if not self.memory_total_mib:
            return None
        if self.memory_used_mib is None:
            return None
        return 100.0 * self.memory_used_mib / self.memory_total_mib

    @property
    def power_limit_pct(self) -> Optional[float]:
        if not self.power_limit_w:
            return None
        if self.power_draw_w is None:
            return None
        return 100.0 * self.power_draw_w / self.power_limit_w


@dataclasses.dataclass
class Thresholds:
    max_temp_c: float = 85.0
    max_power_limit_pct: float = 105.0
    max_ecc_errors: int = 0
    min_util_pct: Optional[float] = None
    warmup_seconds: float = 30.0


@dataclasses.dataclass
class Finding:
    level: str
    gpu: int
    metric: str
    value: Any
    limit: Any
    message: str
    collected_at: str

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_sample(
    sample: GpuSample,
    thresholds: Thresholds,
    elapsed_seconds: float = 0.0,
    require_utilization: bool = False,
) -> List[Finding]:
    findings: List[Finding] = []

    if sample.temp_c is not None and sample.temp_c > thresholds.max_temp_c:
        findings.append(
            Finding(
                level="FAIL",
                gpu=sample.index,
                metric="temperature.gpu",
                value=sample.temp_c,
                limit=thresholds.max_temp_c,
                message=f"GPU {sample.index} temperature {sample.temp_c:.1f} C exceeds {thresholds.max_temp_c:.1f} C",
                collected_at=sample.collected_at,
            )
        )

    power_pct = sample.power_limit_pct
    if power_pct is not None and power_pct > thresholds.max_power_limit_pct:
        findings.append(
            Finding(
                level="FAIL",
                gpu=sample.index,
                metric="power.draw",
                value=round(power_pct, 2),
                limit=thresholds.max_power_limit_pct,
                message=f"GPU {sample.index} power draw is {power_pct:.1f}% of limit",
                collected_at=sample.collected_at,
            )
        )

    ecc = sample.ecc_volatile_uncorrected
    if ecc is not None and ecc > thresholds.max_ecc_errors:
        findings.append(
            Finding(
                level="FAIL",
                gpu=sample.index,
                metric="ecc.errors.uncorrected.volatile.total",
                value=ecc,
                limit=thresholds.max_ecc_errors,
                message=f"GPU {sample.index} has {ecc} volatile uncorrected ECC error(s)",
                collected_at=sample.collected_at,
            )
        )

    if (
        require_utilization
        and thresholds.min_util_pct is not None
        and elapsed_seconds >= thresholds.warmup_seconds
        and sample.util_gpu_pct is not None
        and sample.util_gpu_pct < thresholds.min_util_pct
    ):
        findings.append(
            Finding(
                level="FAIL",
                gpu=sample.index,
                metric="utilization.gpu",
                value=sample.util_gpu_pct,
                limit=thresholds.min_util_pct,
                message=f"GPU {sample.index} utilization {sample.util_gpu_pct:.1f}% is below {thresholds.min_util_pct:.1f}%",
                collected_at=sample.collected_at,
            )
        )

    return findings


def find_nvidia_smi(explicit_path: Optional[str] = None) -> str:
    if explicit_path:
        return explicit_path

    found = shutil.which("nvidia-smi")
    if found:
        return found

    if platform.system().lower() == "windows":
        default_path = pathlib.Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
        if default_path.exists():
            return str(default_path)

    raise RuntimeError("nvidia-smi was not found on PATH. Use --nvidia-smi to point to it.")


def parse_samples(raw_csv: str, collected_at: Optional[dt.datetime] = None) -> List[GpuSample]:
    collected_at = collected_at or utc_now()
    collected = format_timestamp(collected_at)
    rows: List[GpuSample] = []

    for raw_row in csv.reader(line for line in raw_csv.splitlines() if line.strip()):
        if len(raw_row) != len(FIELD_SPECS):
            raise RuntimeError(
                f"nvidia-smi returned {len(raw_row)} column(s), expected {len(FIELD_SPECS)}: {raw_row!r}"
            )

        parsed: Dict[str, Any] = {}
        for spec, raw_value in zip(FIELD_SPECS, raw_row):
            parsed[spec.key] = spec.parser(raw_value)

        if parsed["index"] is None:
            raise RuntimeError(f"nvidia-smi returned a row without a GPU index: {raw_row!r}")

        rows.append(GpuSample(collected_at=collected, **parsed))

    return rows


class GpuTelemetryCollector:
    def __init__(self, nvidia_smi: Optional[str] = None) -> None:
        self.nvidia_smi = find_nvidia_smi(nvidia_smi)

    def sample(self) -> List[GpuSample]:
        query = ",".join(spec.query for spec in FIELD_SPECS)
        command = [
            self.nvidia_smi,
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"nvidia-smi query failed: {details}")
        return parse_samples(completed.stdout)


def parse_gpu_selection(selection: str, available: Iterable[int]) -> List[int]:
    available_set = set(available)
    if selection.lower() == "all":
        return sorted(available_set)

    selected: List[int] = []
    for part in selection.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            if end < start:
                raise ValueError(f"Invalid GPU range {part!r}")
            selected.extend(range(start, end + 1))
        else:
            selected.append(int(part))

    unknown = sorted(set(selected) - available_set)
    if unknown:
        raise ValueError(f"GPU selection includes unavailable index(es): {unknown}")

    return sorted(dict.fromkeys(selected))


def filter_samples(samples: Sequence[GpuSample], selected: Sequence[int]) -> List[GpuSample]:
    selected_set = set(selected)
    return [sample for sample in samples if sample.index in selected_set]


def compact(value: Any, suffix: str = "", width: int = 0) -> str:
    if value is None:
        rendered = "-"
    elif isinstance(value, float):
        rendered = f"{value:.1f}{suffix}"
    else:
        rendered = f"{value}{suffix}"
    if width:
        return rendered.rjust(width)
    return rendered


def status_for_findings(findings: Sequence[Finding]) -> str:
    if any(f.level == "FAIL" for f in findings):
        return "FAIL"
    if any(f.level == "WARN" for f in findings):
        return "WARN"
    return "OK"


def render_table(
    samples: Sequence[GpuSample],
    findings_by_gpu: Dict[int, Sequence[Finding]],
    processes: Sequence["ManagedProcess"] = (),
) -> str:
    lines = []
    lines.append("gpu-testctl telemetry dashboard")
    lines.append(f"Updated: {format_timestamp(utc_now())}    Press q to stop, Ctrl+C to abort")
    lines.append("")
    lines.append(
        "GPU  Status  Temp   Util   Mem Used        Power        Fan   SM MHz  Mem MHz  Name"
    )
    lines.append("-" * 98)
    for sample in sorted(samples, key=lambda item: item.index):
        findings = findings_by_gpu.get(sample.index, ())
        status = status_for_findings(findings)
        mem = "-"
        if sample.memory_used_mib is not None and sample.memory_total_mib is not None:
            mem = f"{sample.memory_used_mib:.0f}/{sample.memory_total_mib:.0f} MiB"
        power = "-"
        if sample.power_draw_w is not None and sample.power_limit_w is not None:
            power = f"{sample.power_draw_w:.1f}/{sample.power_limit_w:.1f} W"

        lines.append(
            f"{sample.index:>3}  {status:<6}  "
            f"{compact(sample.temp_c, 'C', 5)}  "
            f"{compact(sample.util_gpu_pct, '%', 6)}  "
            f"{mem:>15}  "
            f"{power:>13}  "
            f"{compact(sample.fan_speed_pct, '%', 5)}  "
            f"{compact(sample.clock_sm_mhz, '', 6)}  "
            f"{compact(sample.clock_mem_mhz, '', 7)}  "
            f"{sample.name[:28]}"
        )

    active_findings = [finding for findings in findings_by_gpu.values() for finding in findings]
    if active_findings:
        lines.append("")
        lines.append("Current findings:")
        for finding in active_findings[:8]:
            lines.append(f"  [{finding.level}] {finding.message}")
        if len(active_findings) > 8:
            lines.append(f"  ... {len(active_findings) - 8} more")

    if processes:
        lines.append("")
        lines.append("Workloads:")
        for proc in processes:
            gpu_label = "all" if proc.gpu_index is None else str(proc.gpu_index)
            lines.append(
                f"  gpu={gpu_label:<3} pid={proc.pid_display:<7} state={proc.state:<10} rc={proc.returncode_display:<5} {proc.command}"
            )

    return "\n".join(lines)


class TerminalDashboard:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.stdout.isatty()
        self._old_termios: Any = None

    def __enter__(self) -> "TerminalDashboard":
        if self.enabled:
            sys.stdout.write("\033[?25l")
            sys.stdout.flush()
            self._enable_keypress()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.enabled:
            self._disable_keypress()
            sys.stdout.write("\033[?25h\033[0m\n")
            sys.stdout.flush()

    def _enable_keypress(self) -> None:
        if os.name == "nt" or not sys.stdin.isatty():
            return
        try:
            import termios
            import tty

            self._old_termios = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        except Exception:
            self._old_termios = None

    def _disable_keypress(self) -> None:
        if self._old_termios is None:
            return
        try:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_termios)
        except Exception:
            pass

    def render(self, text: str) -> None:
        if not self.enabled:
            return
        sys.stdout.write("\033[2J\033[H" + text)
        sys.stdout.flush()

    def should_stop(self) -> bool:
        if not self.enabled or not sys.stdin.isatty():
            return False
        try:
            if os.name == "nt":
                import msvcrt

                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    return key.lower() == "q"
                return False

            import select

            ready, _, _ = select.select([sys.stdin], [], [], 0)
            if ready:
                return sys.stdin.read(1).lower() == "q"
        except Exception:
            return False
        return False


class TelemetryWriter:
    def __init__(self, report_dir: pathlib.Path) -> None:
        self.report_dir = report_dir
        self.csv_path = report_dir / "telemetry.csv"
        self.jsonl_path = report_dir / "telemetry.jsonl"
        self._csv_file: Any = None
        self._jsonl_file: Any = None
        self._writer: Optional[csv.DictWriter] = None

    def __enter__(self) -> "TelemetryWriter":
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        fieldnames = list(GpuSample.__dataclass_fields__.keys()) + ["status", "findings"]
        self._writer = csv.DictWriter(self._csv_file, fieldnames=fieldnames)
        self._writer.writeheader()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._csv_file:
            self._csv_file.close()
        if self._jsonl_file:
            self._jsonl_file.close()

    def write(self, sample: GpuSample, findings: Sequence[Finding]) -> None:
        if self._writer is None or self._jsonl_file is None:
            raise RuntimeError("TelemetryWriter is not open")
        status = status_for_findings(findings)
        finding_messages = "; ".join(finding.message for finding in findings)
        csv_row = sample.as_dict()
        csv_row.update({"status": status, "findings": finding_messages})
        self._writer.writerow(csv_row)
        self._csv_file.flush()
        payload = sample.as_dict()
        payload["status"] = status
        payload["findings"] = [finding.as_dict() for finding in findings]
        self._jsonl_file.write(json.dumps(payload, sort_keys=True) + "\n")
        self._jsonl_file.flush()


@dataclasses.dataclass
class ManagedProcess:
    gpu_index: Optional[int]
    uuid: Optional[str]
    command: str
    process: subprocess.Popen
    stdout_path: Optional[pathlib.Path] = None
    stderr_path: Optional[pathlib.Path] = None

    @property
    def state(self) -> str:
        return "running" if self.process.poll() is None else "exited"

    @property
    def pid_display(self) -> str:
        return str(self.process.pid)

    @property
    def returncode_display(self) -> str:
        value = self.process.poll()
        return "-" if value is None else str(value)

    def terminate(self, grace_seconds: float = 5.0) -> None:
        if self.process.poll() is not None:
            return
        try:
            if os.name == "nt":
                self.process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self.process.terminate()
        except Exception:
            self.process.terminate()

        try:
            self.process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=grace_seconds)


class WorkloadManager:
    def __init__(
        self,
        report_dir: pathlib.Path,
        capture_output: bool = True,
    ) -> None:
        self.report_dir = report_dir
        self.capture_output = capture_output
        self.processes: List[ManagedProcess] = []
        self._open_files: List[Any] = []

    def start(
        self,
        command_template: Optional[str],
        selected_samples: Sequence[GpuSample],
        mode: str,
    ) -> None:
        if not command_template:
            return
        if mode == "single":
            self._start_single(command_template, selected_samples)
            return
        for sample in selected_samples:
            self._start_per_gpu(command_template, sample)

    def _start_single(self, command_template: str, samples: Sequence[GpuSample]) -> None:
        gpus = ",".join(str(sample.index) for sample in samples)
        command = command_template.format(gpus=gpus, gpu_count=len(samples))
        env = os.environ.copy()
        env["GPU_TESTCTL_GPUS"] = gpus
        env["GPU_TESTCTL_GPU_COUNT"] = str(len(samples))
        process, stdout_path, stderr_path = self._popen(command, env, "all")
        self.processes.append(
            ManagedProcess(
                gpu_index=None,
                uuid=None,
                command=command,
                process=process,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
        )

    def _start_per_gpu(self, command_template: str, sample: GpuSample) -> None:
        command = command_template.format(gpu=sample.index, uuid=sample.uuid)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(sample.index)
        env["GPU_TESTCTL_GPU"] = str(sample.index)
        env["GPU_TESTCTL_UUID"] = sample.uuid
        process, stdout_path, stderr_path = self._popen(command, env, str(sample.index))
        self.processes.append(
            ManagedProcess(
                gpu_index=sample.index,
                uuid=sample.uuid,
                command=command,
                process=process,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
        )

    def _popen(
        self,
        command: str,
        env: Dict[str, str],
        label: str,
    ) -> Tuple[subprocess.Popen, Optional[pathlib.Path], Optional[pathlib.Path]]:
        stdout_file = None
        stderr_file = None
        stdout_path = None
        stderr_path = None
        if self.capture_output:
            stdout_path = self.report_dir / f"workload-{label}.stdout.log"
            stderr_path = self.report_dir / f"workload-{label}.stderr.log"
            stdout_file = stdout_path.open("w", encoding="utf-8", errors="replace")
            stderr_file = stderr_path.open("w", encoding="utf-8", errors="replace")
            self._open_files.extend([stdout_file, stderr_file])

        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        process = subprocess.Popen(
            command,
            shell=True,
            env=env,
            stdout=stdout_file or subprocess.DEVNULL,
            stderr=stderr_file or subprocess.DEVNULL,
            creationflags=creationflags,
        )
        return process, stdout_path, stderr_path

    def all_finished(self) -> bool:
        return bool(self.processes) and all(proc.process.poll() is not None for proc in self.processes)

    def returncodes(self) -> Dict[str, Optional[int]]:
        result: Dict[str, Optional[int]] = {}
        for proc in self.processes:
            key = "all" if proc.gpu_index is None else str(proc.gpu_index)
            result[key] = proc.process.poll()
        return result

    def terminate_all(self) -> None:
        for proc in self.processes:
            proc.terminate()

    def close(self) -> None:
        for handle in self._open_files:
            try:
                handle.close()
            except Exception:
                pass


def make_report_dir(root: pathlib.Path) -> pathlib.Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return root / f"session-{stamp}"


def print_gpu_table(samples: Sequence[GpuSample]) -> None:
    print(
        "GPU  Temp   Util   Mem Used        Power        Fan   SM MHz  Mem MHz  UUID                                  Name"
    )
    print("-" * 124)
    for sample in sorted(samples, key=lambda item: item.index):
        mem = "-"
        if sample.memory_used_mib is not None and sample.memory_total_mib is not None:
            mem = f"{sample.memory_used_mib:.0f}/{sample.memory_total_mib:.0f} MiB"
        power = "-"
        if sample.power_draw_w is not None and sample.power_limit_w is not None:
            power = f"{sample.power_draw_w:.1f}/{sample.power_limit_w:.1f} W"
        print(
            f"{sample.index:>3}  "
            f"{compact(sample.temp_c, 'C', 5)}  "
            f"{compact(sample.util_gpu_pct, '%', 6)}  "
            f"{mem:>15}  "
            f"{power:>13}  "
            f"{compact(sample.fan_speed_pct, '%', 5)}  "
            f"{compact(sample.clock_sm_mhz, '', 6)}  "
            f"{compact(sample.clock_mem_mhz, '', 7)}  "
            f"{sample.uuid:<36}  "
            f"{sample.name}"
        )


def build_thresholds(args: argparse.Namespace) -> Thresholds:
    return Thresholds(
        max_temp_c=args.max_temp_c,
        max_power_limit_pct=args.max_power_limit_pct,
        max_ecc_errors=args.max_ecc_errors,
        min_util_pct=getattr(args, "min_util_pct", None),
        warmup_seconds=getattr(args, "warmup_seconds", 30.0),
    )


def command_list(args: argparse.Namespace) -> int:
    collector = GpuTelemetryCollector(args.nvidia_smi)
    samples = collector.sample()
    if args.json:
        print(json.dumps([sample.as_dict() for sample in samples], indent=2, sort_keys=True))
        return 0
    print_gpu_table(samples)
    return 0


def command_monitor(args: argparse.Namespace) -> int:
    collector = GpuTelemetryCollector(args.nvidia_smi)
    initial_samples = collector.sample()
    selected = parse_gpu_selection(args.gpus, [sample.index for sample in initial_samples])
    thresholds = build_thresholds(args)
    report_dir: Optional[pathlib.Path] = None
    writer: Optional[TelemetryWriter] = None

    if args.log_dir:
        report_dir = make_report_dir(pathlib.Path(args.log_dir))
        writer = TelemetryWriter(report_dir)

    started = time.monotonic()
    deadline = started + args.duration if args.duration else None
    all_findings: List[Finding] = []

    context = writer if writer else nullcontext()
    with context:
        with TerminalDashboard(enabled=not args.no_ui) as dashboard:
            while True:
                samples = filter_samples(collector.sample(), selected)
                elapsed = time.monotonic() - started
                findings_by_gpu: Dict[int, Sequence[Finding]] = {}
                for sample in samples:
                    findings = evaluate_sample(sample, thresholds, elapsed, require_utilization=False)
                    findings_by_gpu[sample.index] = findings
                    all_findings.extend(findings)
                    if writer:
                        writer.write(sample, findings)

                dashboard.render(render_table(samples, findings_by_gpu))
                if args.no_ui:
                    print_gpu_table(samples)

                if dashboard.should_stop():
                    return 130
                if deadline and time.monotonic() >= deadline:
                    break
                time.sleep(args.interval)

    if report_dir:
        print(f"Telemetry written to {report_dir}")
    return 1 if all_findings else 0


class nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def command_run(args: argparse.Namespace) -> int:
    collector = GpuTelemetryCollector(args.nvidia_smi)
    initial_samples = collector.sample()
    selected = parse_gpu_selection(args.gpus, [sample.index for sample in initial_samples])
    selected_initial_samples = filter_samples(initial_samples, selected)
    thresholds = build_thresholds(args)
    report_dir = make_report_dir(pathlib.Path(args.out))

    started_wall = utc_now()
    started = time.monotonic()
    deadline = started + args.duration if args.duration else None
    all_findings: List[Finding] = []
    stopped_by_user = False
    timed_out = False

    report_dir.mkdir(parents=True, exist_ok=True)
    workload = WorkloadManager(report_dir=report_dir, capture_output=not args.no_capture_output)

    try:
        workload.start(args.test_command, selected_initial_samples, args.workload_mode)
        require_utilization = args.min_util_pct is not None and bool(args.test_command)

        with TelemetryWriter(report_dir) as writer:
            with TerminalDashboard(enabled=not args.no_ui) as dashboard:
                while True:
                    samples = filter_samples(collector.sample(), selected)
                    elapsed = time.monotonic() - started
                    findings_by_gpu: Dict[int, Sequence[Finding]] = {}

                    for sample in samples:
                        findings = evaluate_sample(
                            sample,
                            thresholds,
                            elapsed_seconds=elapsed,
                            require_utilization=require_utilization,
                        )
                        findings_by_gpu[sample.index] = findings
                        all_findings.extend(findings)
                        writer.write(sample, findings)

                    dashboard.render(render_table(samples, findings_by_gpu, workload.processes))
                    if args.no_ui:
                        print(render_table(samples, findings_by_gpu, workload.processes))

                    if dashboard.should_stop():
                        stopped_by_user = True
                        break
                    if deadline and time.monotonic() >= deadline:
                        timed_out = True
                        break
                    if args.test_command and workload.all_finished():
                        break
                    time.sleep(args.interval)

    except KeyboardInterrupt:
        stopped_by_user = True
    finally:
        if timed_out or stopped_by_user:
            workload.terminate_all()
        workload.close()

    ended_wall = utc_now()
    returncodes = workload.returncodes()
    bad_returncodes = {
        key: code for key, code in returncodes.items() if code not in (None, 0)
    }
    fail_count = sum(1 for finding in all_findings if finding.level == "FAIL")
    summary = {
        "started_at": format_timestamp(started_wall),
        "ended_at": format_timestamp(ended_wall),
        "duration_seconds": round((ended_wall - started_wall).total_seconds(), 3),
        "selected_gpus": selected,
        "workload_mode": args.workload_mode,
        "test_command": args.test_command,
        "returncodes": returncodes,
        "timed_out": timed_out,
        "stopped_by_user": stopped_by_user,
        "thresholds": dataclasses.asdict(thresholds),
        "finding_count": len(all_findings),
        "failure_count": fail_count,
        "findings": [finding.as_dict() for finding in all_findings[:200]],
        "telemetry_csv": str(report_dir / "telemetry.csv"),
        "telemetry_jsonl": str(report_dir / "telemetry.jsonl"),
    }
    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Report written to {report_dir}")
    print(f"Summary: {summary_path}")
    if all_findings:
        print(f"Findings: {len(all_findings)} total, {fail_count} failing")
    if bad_returncodes:
        print(f"Workload failures: {bad_returncodes}")
    if stopped_by_user:
        return 130
    if fail_count or bad_returncodes:
        return 1
    return 0


def summarize_number(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"min": None, "max": None, "avg": None}
    return {
        "min": min(values),
        "max": max(values),
        "avg": sum(values) / len(values),
    }


def command_report(args: argparse.Namespace) -> int:
    csv_path = pathlib.Path(args.telemetry_csv)
    if not csv_path.exists():
        raise RuntimeError(f"Telemetry CSV does not exist: {csv_path}")

    by_gpu: Dict[int, Dict[str, List[float]]] = {}
    statuses: Dict[int, Dict[str, int]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            index = int(row["index"])
            by_gpu.setdefault(index, {})
            statuses.setdefault(index, {"OK": 0, "WARN": 0, "FAIL": 0})
            statuses[index][row.get("status", "OK")] = statuses[index].get(row.get("status", "OK"), 0) + 1
            for key in (
                "temp_c",
                "util_gpu_pct",
                "util_mem_pct",
                "memory_used_mib",
                "power_draw_w",
                "ecc_volatile_uncorrected",
            ):
                value = row.get(key, "")
                if value == "":
                    continue
                try:
                    by_gpu[index].setdefault(key, []).append(float(value))
                except ValueError:
                    pass

    if args.json:
        payload = {}
        for gpu, metrics in sorted(by_gpu.items()):
            payload[str(gpu)] = {
                key: summarize_number(values) for key, values in sorted(metrics.items())
            }
            payload[str(gpu)]["statuses"] = statuses[gpu]
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print("GPU  Samples  Fails  Max Temp  Avg Util  Max Power  Max UECC")
    print("-" * 64)
    for gpu, metrics in sorted(by_gpu.items()):
        samples = max((len(values) for values in metrics.values()), default=0)
        temp = summarize_number(metrics.get("temp_c", []))
        util = summarize_number(metrics.get("util_gpu_pct", []))
        power = summarize_number(metrics.get("power_draw_w", []))
        ecc = summarize_number(metrics.get("ecc_volatile_uncorrected", []))
        print(
            f"{gpu:>3}  "
            f"{samples:>7}  "
            f"{statuses[gpu].get('FAIL', 0):>5}  "
            f"{compact(temp['max'], 'C', 8)}  "
            f"{compact(util['avg'], '%', 8)}  "
            f"{compact(power['max'], 'W', 9)}  "
            f"{compact(ecc['max'], '', 8)}"
        )
    return 0


def add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-temp-c", type=float, default=85.0, help="Fail above this GPU temperature.")
    parser.add_argument(
        "--max-power-limit-pct",
        type=float,
        default=105.0,
        help="Fail if power draw exceeds this percent of the configured power limit.",
    )
    parser.add_argument(
        "--max-ecc-errors",
        type=int,
        default=0,
        help="Fail if volatile uncorrected ECC error count exceeds this value.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-testctl",
        description="Manage GPU test workloads with nvidia-smi telemetry and a live terminal dashboard.",
    )
    parser.add_argument("--nvidia-smi", help="Path to nvidia-smi if it is not on PATH.")

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    list_parser = subparsers.add_parser("list", help="Show the current GPUs and telemetry.")
    list_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    list_parser.set_defaults(func=command_list)

    monitor_parser = subparsers.add_parser("monitor", help="Show live telemetry without launching a workload.")
    monitor_parser.add_argument("--gpus", default="all", help="GPU indexes to monitor, e.g. all, 0, 0,2, 0-3.")
    monitor_parser.add_argument("--interval", type=float, default=2.0, help="Telemetry interval in seconds.")
    monitor_parser.add_argument("--duration", type=float, help="Stop after this many seconds.")
    monitor_parser.add_argument("--log-dir", help="Optional directory where telemetry logs should be written.")
    monitor_parser.add_argument("--no-ui", action="store_true", help="Print repeated tables instead of using the live UI.")
    add_threshold_args(monitor_parser)
    monitor_parser.set_defaults(func=command_monitor)

    run_parser = subparsers.add_parser("run", help="Run a GPU test session and write telemetry reports.")
    run_parser.add_argument("--gpus", default="all", help="GPU indexes to test, e.g. all, 0, 0,2, 0-3.")
    run_parser.add_argument("--duration", type=float, default=300.0, help="Maximum session duration in seconds.")
    run_parser.add_argument("--interval", type=float, default=2.0, help="Telemetry interval in seconds.")
    run_parser.add_argument(
        "--test-command",
        help=(
            "Workload command to launch. In per-gpu mode, {gpu} and {uuid} are available and "
            "CUDA_VISIBLE_DEVICES is set. In single mode, {gpus} and {gpu_count} are available."
        ),
    )
    run_parser.add_argument(
        "--workload-mode",
        choices=("per-gpu", "single"),
        default="per-gpu",
        help="Launch the test command once per GPU or once for the whole selected set.",
    )
    run_parser.add_argument("--out", default="gpu-test-reports", help="Directory for session reports.")
    run_parser.add_argument("--no-ui", action="store_true", help="Print repeated tables instead of using the live UI.")
    run_parser.add_argument(
        "--no-capture-output",
        action="store_true",
        help="Do not capture workload stdout/stderr into report files.",
    )
    run_parser.add_argument(
        "--min-util-pct",
        type=float,
        help="Fail if GPU utilization remains below this after warmup while a workload is running.",
    )
    run_parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=30.0,
        help="Delay low-utilization checks until after this many seconds.",
    )
    add_threshold_args(run_parser)
    run_parser.set_defaults(func=command_run)

    report_parser = subparsers.add_parser("report", help="Summarize a telemetry.csv file.")
    report_parser.add_argument("telemetry_csv", help="Path to telemetry.csv written by run or monitor.")
    report_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    report_parser.set_defaults(func=command_report)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
