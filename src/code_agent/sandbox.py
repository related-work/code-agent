from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("code_agent.sandbox")

BWRAP_BINARY = "bwrap"

_BWRAP_PROBED: bool | None = None


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    enabled: bool
    network: str
    memory: str
    cpu_quota: str
    max_procs: int
    extra_binds: str


def is_bwrap_available() -> bool:
    return shutil.which(BWRAP_BINARY) is not None


def _is_containerized() -> bool:
    try:
        if Path("/.dockerenv").exists():
            return True
        if Path("/run/.containerenv").exists():
            return True
        cgroup = Path("/proc/1/cgroup").read_text()
        if "/docker/" in cgroup or "/container/" in cgroup:
            return True
    except OSError:
        pass
    return False


def _probe_bwrap() -> bool:
    global _BWRAP_PROBED
    if _BWRAP_PROBED is not None:
        return _BWRAP_PROBED

    if not is_bwrap_available():
        _BWRAP_PROBED = False
        return False

    try:
        result = subprocess.run(
            [
                BWRAP_BINARY,
                "--ro-bind", "/", "/",
                "--new-session",
                "--die-with-parent",
                "--", "true",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        _BWRAP_PROBED = result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        _BWRAP_PROBED = False

    if not _BWRAP_PROBED:
        if _is_containerized():
            logger.warning(
                "sandbox: bwrap 预检失败，且检测到容器化环境。"
                "bwrap 无法在嵌套容器中创建命名空间，"
                "请在宿主机终端中运行 code-agent 以启用沙箱。"
            )
        else:
            logger.warning(
                "sandbox: bwrap 预检失败，沙箱不可用。"
                "请在终端中运行 `bwrap --ro-bind / / -- true` 验证 bwrap 是否可用。"
            )
    else:
        logger.info("sandbox: bwrap 预检通过")

    return _BWRAP_PROBED


def reset_bwrap_probe() -> None:
    global _BWRAP_PROBED
    _BWRAP_PROBED = None


def _parse_extra_binds(extra_binds: str) -> list[tuple[Path, str]]:
    result: list[tuple[Path, str]] = []
    if not extra_binds:
        return result
    for entry in extra_binds.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.rsplit(":", 1)
        if len(parts) == 2 and parts[1] in {"ro", "rw"}:
            path = Path(parts[0].strip())
            mode = parts[1]
        else:
            path = Path(entry.strip())
            mode = "ro"
        if path.exists():
            result.append((path, mode))
        else:
            logger.warning("sandbox: 额外挂载路径不存在，已跳过: %s", path)
    return result


def build_bwrap_args(
    workspace_root: Path,
    network: str = "restricted",
    extra_binds: str = "",
) -> list[str]:
    args: list[str] = [BWRAP_BINARY]

    args.extend(["--ro-bind", "/", "/"])

    resolved = str(workspace_root.resolve())
    args.extend(["--bind", resolved, resolved])

    if network == "none":
        args.append("--unshare-net")

    args.append("--new-session")
    args.append("--die-with-parent")
    args.extend(["--cap-drop", "ALL"])

    for bind_path, mode in _parse_extra_binds(extra_binds):
        if mode == "rw":
            args.extend(["--bind", str(bind_path), str(bind_path)])
        else:
            args.extend(["--ro-bind", str(bind_path), str(bind_path)])

    args.extend(["--", "bash", "-c", f"cd {resolved} && $0"])
    return args


def build_cgroup_prefix(
    memory: str = "8G",
    cpu_quota: str = "50%",
    max_procs: int = 100,
) -> list[str] | None:
    if shutil.which("systemd-run") is None:
        logger.warning("sandbox: systemd-run 不可用，跳过 cgroup 资源限制")
        return None

    try:
        result = subprocess.run(
            ["systemd-run", "--user", "--scope", "true"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            logger.warning("sandbox: systemd-run --user --scope 不可用，跳过 cgroup 资源限制")
            return None
    except (subprocess.TimeoutExpired, FileNotFoundError):
        logger.warning("sandbox: systemd-run 检测失败，跳过 cgroup 资源限制")
        return None

    return [
        "systemd-run",
        "--user",
        "--scope",
        "-p", f"CPUQuota={cpu_quota}",
        "-p", f"MemoryMax={memory}",
        "-p", f"TasksMax={max_procs}",
    ]


def run_sandboxed(
    command: str,
    workspace_root: Path,
    config: SandboxConfig,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    bwrap_args = build_bwrap_args(
        workspace_root,
        network=config.network,
        extra_binds=config.extra_binds,
    )

    full_args: list[str] = []

    cgroup_prefix = build_cgroup_prefix(
        memory=config.memory,
        cpu_quota=config.cpu_quota,
        max_procs=config.max_procs,
    )
    if cgroup_prefix is not None:
        full_args.extend(cgroup_prefix)

    full_args.extend(bwrap_args)
    full_args.append(command)

    logger.info("sandbox: 执行沙箱命令: %s", command[:120])
    logger.debug("sandbox: 完整参数: %s", " ".join(full_args[:20]))

    return subprocess.run(
        full_args,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def get_sandbox_status(config: SandboxConfig) -> dict[str, str | bool | int]:
    bwrap_ok = _probe_bwrap()
    cgroup_ok = shutil.which("systemd-run") is not None
    active = config.enabled and bwrap_ok

    return {
        "sandbox_active": active,
        "bwrap_available": bwrap_ok,
        "cgroup_available": cgroup_ok,
        "network": config.network if active else "full",
        "memory_limit": config.memory if (active and cgroup_ok) else "unlimited",
        "cpu_quota": config.cpu_quota if (active and cgroup_ok) else "unlimited",
        "max_procs": config.max_procs if (active and cgroup_ok) else "unlimited",
    }


def format_sandbox_status(config: SandboxConfig) -> str:
    status = get_sandbox_status(config)
    if not status["sandbox_active"]:
        if not config.enabled:
            return "sandbox=disabled"
        if not is_bwrap_available():
            return "sandbox=unavailable (bwrap not installed)"
        if _is_containerized():
            return "sandbox=unavailable (running inside container, bwrap cannot nest)"
        return "sandbox=unavailable (bwrap probe failed)"

    lines = ["sandbox=active"]
    lines.append(f"  network={status['network']}")
    lines.append(f"  memory={status['memory_limit']}")
    lines.append(f"  cpu_quota={status['cpu_quota']}")
    lines.append(f"  max_procs={status['max_procs']}")
    if not status["cgroup_available"]:
        lines.append("  (cgroup unavailable: no resource limits enforced)")
    return "\n".join(lines)
