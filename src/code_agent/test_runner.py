from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from langchain_core.tools import tool

logger = logging.getLogger("code_agent.test_runner")

MAX_TEST_OUTPUT_CHARS = 8_000
DEFAULT_TEST_TIMEOUT = 120

_TEST_FRAMEWORK_DETECTORS: list[tuple[str, str, list[str]]] = [
    (
        "pytest",
        "pyproject.toml",
        ["pytest", "-x", "--tb=short", "--no-header", "-q"],
    ),
    (
        "pytest",
        "setup.cfg",
        ["pytest", "-x", "--tb=short", "--no-header", "-q"],
    ),
    (
        "pytest",
        "pytest.ini",
        ["pytest", "-x", "--tb=short", "--no-header", "-q"],
    ),
    (
        "jest",
        "package.json",
        ["npx", "jest", "--no-color", "--verbose"],
    ),
    (
        "go test",
        "go.mod",
        ["go", "test", "./..."],
    ),
    (
        "cargo test",
        "Cargo.toml",
        ["cargo", "test", "--quiet"],
    ),
]


def _run_test_command(
    cmd: list[str],
    cwd: Path,
    timeout: int = DEFAULT_TEST_TIMEOUT,
) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"测试执行超时 ({timeout}s)"
    except FileNotFoundError:
        return -1, "", f"测试命令不可用: {' '.join(cmd)}"


def detect_test_framework(workspace_root: Path) -> tuple[str | None, list[str] | None]:
    """检测项目使用的测试框架。

    Returns
    -------
    tuple[str | None, list[str] | None]
        (框架名称, 默认命令参数)，未检测到时返回 (None, None)。
    """
    for name, config_file, default_args in _TEST_FRAMEWORK_DETECTORS:
        if (workspace_root / config_file).exists():
            return name, default_args

    makefile = workspace_root / "Makefile"
    if makefile.exists():
        try:
            content = makefile.read_text()
            if "test:" in content:
                return "make", ["make", "test"]
        except OSError:
            pass

    return None, None


def find_related_tests(
    edited_paths: list[str],
    workspace_root: Path,
) -> list[str]:
    """根据编辑的文件路径推断相关的测试文件。

    规则:
    - src/foo.py → tests/test_foo.py, tests/foo_test.py
    - lib/foo.js  → __tests__/foo.test.js, foo.test.js
    - pkg/foo.go → pkg/foo_test.go
    """
    related: list[str] = []
    for path in edited_paths:
        p = Path(path)
        stem = p.stem
        parent = p.parent

        if path.endswith(".py"):
            candidates = [
                parent / "tests" / f"test_{stem}.py",
                Path("tests") / parent / f"test_{stem}.py",
                parent / f"test_{stem}.py",
                parent / f"{stem}_test.py",
            ]
        elif path.endswith((".js", ".ts")) and not path.endswith(".d.ts"):
            candidates = [
                parent / "__tests__" / f"{stem}.test{''.join(p.suffixes)}",
                parent / f"{stem}.test{''.join(p.suffixes)}",
            ]
        elif path.endswith(".go"):
            candidates = [
                parent / f"{stem}_test.go",
            ]
        else:
            continue

        for candidate in candidates:
            resolved = (workspace_root / candidate).resolve()
            if resolved.is_file():
                related.append(str(candidate))

    seen: set[str] = set()
    unique: list[str] = []
    for r in related:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique


def create_test_tools(workspace_root: Path) -> list:
    """创建测试相关工具。如果未检测到测试框架则返回空列表。"""
    framework_name, default_args = detect_test_framework(workspace_root)
    if framework_name is None:
        return []

    workspace_root = workspace_root.resolve()

    @tool
    def run_tests(paths: list[str] | None = None) -> str:
        """运行项目测试。

        参数:
        - paths: 可选，指定要运行的测试文件路径列表。不传则运行全部测试。
        """
        cmd = list(default_args) if default_args else []
        if paths:
            cmd.extend(paths)

        code, stdout, stderr = _run_test_command(cmd, workspace_root)
        parts: list[str] = [f"测试框架: {framework_name}", f"exit_code={code}"]
        if stdout:
            if len(stdout) > MAX_TEST_OUTPUT_CHARS:
                stdout = stdout[:MAX_TEST_OUTPUT_CHARS] + f"\n... [输出截断，共 {len(stdout)} 字符]"
            parts.append(f"stdout:\n{stdout}")
        if stderr:
            if len(stderr) > MAX_TEST_OUTPUT_CHARS:
                stderr = stderr[:MAX_TEST_OUTPUT_CHARS] + f"\n... [输出截断，共 {len(stderr)} 字符]"
            parts.append(f"stderr:\n{stderr}")
        return "\n".join(parts)

    return [run_tests]


def get_test_context(workspace_root: Path) -> str | None:
    """获取测试框架上下文，用于系统提示。"""
    framework_name, _ = detect_test_framework(workspace_root)
    if framework_name is None:
        return None
    return f"测试框架: {framework_name}，使用 run_tests 工具运行测试。修改代码后应运行相关测试验证。"