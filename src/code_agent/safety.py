from __future__ import annotations

import re


DANGEROUS_PATTERNS: list[tuple[str, str]] = [
    # --- 删除类 ---
    (
        r"\brm\b\s+.*(-[a-zA-Z]*[rR][a-zA-Z]*[fF]|-[a-zA-Z]*[fF][a-zA-Z]*[rR])",
        "递归强制删除 (rm -rf)",
    ),
    (
        r"\brm\b\s+(-[a-zA-Z]*[rR]|--recursive)",
        "递归删除 (rm -r)",
    ),
    (
        r"\bfind\b\s+.*-delete",
        "批量删除文件 (find -delete)",
    ),
    (
        r"\bfind\b\s+.*-exec\s+rm\b",
        "批量删除文件 (find -exec rm)",
    ),
    # --- 权限类 ---
    (
        r"\bsudo\b",
        "提权操作 (sudo)",
    ),
    (
        r"\bchmod\b\s+.*777",
        "设置过于宽松的权限 (chmod 777)",
    ),
    (
        r"\bchown\b\s+-R\s+",
        "递归修改文件所有者 (chown -R)",
    ),
    # --- 文件系统类 ---
    (
        r"\bmkfs\.",
        "创建文件系统 (mkfs)",
    ),
    (
        r"\bmkswap\b",
        "创建交换分区",
    ),
    (
        r"\bfsck\b",
        "文件系统检查/修复 (fsck)",
    ),
    # --- 系统控制类 ---
    (
        r"\b(shutdown|reboot|halt|poweroff)\b",
        "系统关机/重启",
    ),
    # --- 进程类 ---
    (
        r"\b(kill\s+-9|pkill|killall)\b",
        "强制终止进程",
    ),
    # --- 远程代码执行 ---
    (
        r"(curl|wget)\s+.*\|\s*(sh|bash|python|perl|ruby)",
        "远程下载并执行代码",
    ),
    # --- Fork 炸弹 ---
    (
        r":\s*\(\s*\)\s*\{",
        "Fork 炸弹模式",
    ),
    # --- 防火墙类 ---
    (
        r"\biptables\s+.*-[AI]",
        "修改防火墙规则 (iptables)",
    ),
    # --- 磁盘覆写 ---
    (
        r"dd\s+if=.*of=/dev/",
        "写入磁盘设备 (dd to /dev)",
    ),
    (
        r">\s*/dev/sd[a-z]",
        "覆写磁盘设备",
    ),
    # --- Git 强制推送主分支 ---
    (
        r"git\s+push\s+.*(-f|--force)\b(?!.*\b(feature|fix|dev|chore|refactor|test)\b).*(main|master)",
        "强制推送至主分支 (git push --force main/master)",
    ),
    # --- Docker 清理 ---
    (
        r"docker\s+(system\s+prune|rm\s+-f\b|container\s+prune|image\s+prune|volume\s+prune)",
        "Docker 资源强制清理",
    ),
]


CONFIRM_PATTERNS: list[tuple[str, str]] = [
    # --- 文件/目录删除 ---
    (r"\brm\b", "文件删除 (rm)"),
    (r"\brmdir\b", "目录删除 (rmdir)"),
    (r"\bshred\b", "文件粉碎 (shred)"),
    # --- Git 推送类 ---
    (r"git\s+push\b", "推送代码 (git push)"),
    (r"git\s+reset\s+--hard", "强制重置 (git reset --hard)"),
    # --- 权限修改 ---
    (r"\bchmod\b", "修改文件权限 (chmod)"),
    (r"\bchown\b", "修改文件所有者 (chown)"),
    # --- 输出重定向覆写 ---
    (r">>?\s*/[^\s]", "输出重定向，可能覆写文件"),
]


def check_command(command: str) -> str | None:
    """检查命令是否触发危险模式，返回拦截原因或 None（安全）。"""
    if not command or not command.strip():
        return None

    for pattern, reason in DANGEROUS_PATTERNS:
        if re.search(pattern, command):
            return reason

    return None


def check_for_confirmation(command: str) -> str | None:
    """检查命令是否需要用户确认，返回警告原因或 None（可直接执行）。"""
    if not command or not command.strip():
        return None

    for pattern, reason in DANGEROUS_PATTERNS:
        if re.search(pattern, command):
            return f"!! 高危操作: {reason} (将被安全策略硬拦截)"

    for pattern, reason in CONFIRM_PATTERNS:
        if re.search(pattern, command):
            return reason

    return None
