from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import tool as lc_tool

from code_agent.config import GLOBAL_CONFIG_DIR


@dataclass(frozen=True, slots=True)
class SkillMeta:
    """第一层：元数据，启动时加载，极低 token 成本（~100 token/skill）。

    只包含 skill 的身份信息和路由标签，不包含指令主体。
    用于 system prompt 中的 skill 列表展示和意图匹配。
    """

    name: str
    description: str
    tags: tuple[str, ...] = ()
    intent_patterns: tuple[str, ...] = ()
    boundaries: str = ""
    readonly: bool = False
    verify_command: str | None = None
    source_path: Path | None = None
    resource_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class Skill(SkillMeta):
    """第二层：完整 Skill，激活时才加载 body。

    继承 SkillMeta 的全部元数据，增加 prompt_fragment（指令主体）。
    仅在 activate_skill 时从磁盘读取 body 并构建此对象。
    """

    prompt_fragment: str = ""


BUILTIN_SKILL_METAS: dict[str, SkillMeta] = {
    "python-edit": SkillMeta(
        name="python-edit",
        description="适合 Python 文件修改，强调先读上下文、最小改动、再验证。",
        tags=("python", "edit", "refactor"),
        intent_patterns=("修改.*\\.py", "重构.*python", "fix.*python", "edit.*python"),
        boundaries="仅适用于 .py 文件编辑，不适用于项目初始化或部署",
        verify_command="python -m py_compile {paths}",
    ),
    "repo-review": SkillMeta(
        name="repo-review",
        description="适合仓库结构梳理和代码审查，强调入口、模块边界和风险点。",
        tags=("review", "readonly", "audit"),
        intent_patterns=("审查.*仓库", "review.*repo", "代码审查", "梳理.*结构"),
        boundaries="只读审查，禁止修改任何文件",
        readonly=True,
    ),
}

BUILTIN_SKILL_BODIES: dict[str, str] = {
    "python-edit": (
        "# Python Edit Skill\n\n"
        "When editing Python files:\n\n"
        "1. **Read first** — Use `read_file` to inspect the target function or module before making changes.\n"
        "2. **Smallest change** — Prefer `replace_in_file` for targeted edits over `write_file` for full rewrites.\n"
        "3. **Preserve style** — Follow existing naming, indentation, and import conventions.\n"
        "4. **Verify after edit** — The system will automatically verify modified files; incorporate the results.\n\n"
        "## Restrictions\n\n"
        "- Do not write to a file without reading it first.\n"
        "- Do not modify code unrelated to the task.\n"
        "- Do not introduce new third-party dependencies without asking."
    ),
    "repo-review": (
        "# Repo Review Skill\n\n"
        "When reviewing a repository:\n\n"
        "1. **Entry points** — Identify main entry points (main.py, cli.py, etc.).\n"
        "2. **Module boundaries** — Map out how modules depend on each other.\n"
        "3. **Risks** — Flag potential bugs, missing error handling, and security concerns.\n"
        "4. **Missing verification** — Note absent tests, type hints, or input validation.\n"
        "5. **Next steps** — Provide concrete, prioritized recommendations.\n\n"
        "## Restrictions\n\n"
        "- This is a read-only review. Do NOT modify any files.\n"
        "- Do NOT execute any commands that change the repository state."
    ),
}


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """从 Markdown 文本中提取 YAML frontmatter 和正文。"""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", text, re.DOTALL)
    if not match:
        return {}, text

    import yaml

    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, text

    if not isinstance(meta, dict):
        return {}, text

    return meta, match.group(2).strip()


def _parse_frontmatter_only(text: str) -> tuple[dict, int]:
    """只解析 frontmatter，返回元数据和 body 起始偏移量。

    不读取 body 内容，用于启动时低成本扫描。
    """
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if not match:
        return {}, 0

    import yaml

    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, 0

    if not isinstance(meta, dict):
        return {}, 0

    body_start = match.end()
    return meta, body_start


def _meta_from_frontmatter(meta: dict, name_fallback: str, source_path: Path | None = None, resource_dir: Path | None = None) -> SkillMeta:
    """从 frontmatter 字典构建 SkillMeta。"""
    name = meta.get("name") or name_fallback
    description = meta.get("description", "")
    tags = tuple(meta.get("tags", []))
    intent_patterns = tuple(meta.get("intent_patterns", []))
    boundaries = meta.get("boundaries", "")
    verify_command = meta.get("verify_command")
    readonly = bool(meta.get("readonly", False))

    return SkillMeta(
        name=name,
        description=description,
        tags=tags,
        intent_patterns=intent_patterns,
        boundaries=boundaries,
        readonly=readonly,
        verify_command=verify_command,
        source_path=source_path,
        resource_dir=resource_dir,
    )


def load_skill_meta_from_markdown(path: Path) -> SkillMeta:
    """从 Markdown 文件只加载元数据（第一层），不读取 body。"""
    text = path.read_text(encoding="utf-8")
    meta, _body_start = _parse_frontmatter_only(text)
    name_fallback = path.stem
    resource_dir = _find_resource_dir(path)
    return _meta_from_frontmatter(meta, name_fallback, source_path=path, resource_dir=resource_dir)


def load_skill_from_markdown(path: Path) -> Skill:
    """从 Markdown 文件加载完整 Skill（第一层 + 第二层）。

    向后兼容：扁平 .md 文件一次性读取全部内容。
    """
    text = path.read_text(encoding="utf-8")
    meta, prompt_fragment = _parse_frontmatter(text)
    name_fallback = path.stem
    resource_dir = _find_resource_dir(path)
    skill_meta = _meta_from_frontmatter(meta, name_fallback, source_path=path, resource_dir=resource_dir)

    return Skill(
        name=skill_meta.name,
        description=skill_meta.description,
        tags=skill_meta.tags,
        intent_patterns=skill_meta.intent_patterns,
        boundaries=skill_meta.boundaries,
        readonly=skill_meta.readonly,
        verify_command=skill_meta.verify_command,
        source_path=skill_meta.source_path,
        resource_dir=skill_meta.resource_dir,
        prompt_fragment=prompt_fragment,
    )


def _find_resource_dir(skill_path: Path) -> Path | None:
    """查找 skill 关联的 resources 目录。

    目录型 skill: skill-name/SKILL.md → skill-name/resources/
    扁平型 skill: skill-name.md → 同级 skill-name/ 目录（如果存在）
    """
    if skill_path.name == "SKILL.md" and skill_path.parent.is_dir():
        rdir = skill_path.parent / "resources"
        return rdir if rdir.is_dir() else None

    sibling_dir = skill_path.with_suffix("")
    if sibling_dir.is_dir():
        rdir = sibling_dir / "resources"
        return rdir if rdir.is_dir() else None

    return None


def load_skill_body(meta: SkillMeta) -> Skill:
    """从 SkillMeta 延迟加载 body，构建完整 Skill（第二层）。

    内置 skill 从 BUILTIN_SKILL_BODIES 读取；
    外部 skill 从 source_path 重新读取文件。
    """
    if meta.name in BUILTIN_SKILL_BODIES:
        body = BUILTIN_SKILL_BODIES[meta.name]
        return Skill(
            name=meta.name,
            description=meta.description,
            tags=meta.tags,
            intent_patterns=meta.intent_patterns,
            boundaries=meta.boundaries,
            readonly=meta.readonly,
            verify_command=meta.verify_command,
            source_path=meta.source_path,
            resource_dir=meta.resource_dir,
            prompt_fragment=body,
        )

    if meta.source_path is not None and meta.source_path.exists():
        text = meta.source_path.read_text(encoding="utf-8")
        _, body = _parse_frontmatter(text)
        return Skill(
            name=meta.name,
            description=meta.description,
            tags=meta.tags,
            intent_patterns=meta.intent_patterns,
            boundaries=meta.boundaries,
            readonly=meta.readonly,
            verify_command=meta.verify_command,
            source_path=meta.source_path,
            resource_dir=meta.resource_dir,
            prompt_fragment=body,
        )

    return Skill(
        name=meta.name,
        description=meta.description,
        tags=meta.tags,
        intent_patterns=meta.intent_patterns,
        boundaries=meta.boundaries,
        readonly=meta.readonly,
        verify_command=meta.verify_command,
        source_path=meta.source_path,
        resource_dir=meta.resource_dir,
        prompt_fragment="",
    )


def read_skill_resource(skill: Skill, resource_path: str) -> str | None:
    """第三层：按需读取 skill 的扩展资源文件。

    只在工具调用时按需读取，不占用启动 token。
    """
    if skill.resource_dir is None:
        return None

    target = (skill.resource_dir / resource_path).resolve()
    if not target.is_relative_to(skill.resource_dir.resolve()):
        return None

    if not target.exists() or not target.is_file():
        return None

    try:
        return target.read_text(encoding="utf-8")
    except Exception:
        return None


def load_skill_metas_from_dir(skill_dir: Path) -> dict[str, SkillMeta]:
    """从目录中扫描所有 skill，只加载元数据（第一层）。

    支持两种格式：
    - 目录型: skill-name/SKILL.md（只读 frontmatter）
    - 扁平型: skill-name.md（只读 frontmatter）
    """
    loaded: dict[str, SkillMeta] = {}
    if not skill_dir.is_dir():
        return loaded

    seen_dirs: set[str] = set()

    for sk_dir in sorted(skill_dir.iterdir()):
        if not sk_dir.is_dir():
            continue

        skill_md = sk_dir / "SKILL.md"
        if skill_md.exists():
            try:
                meta = load_skill_meta_from_markdown(skill_md)
                loaded[meta.name] = meta
                seen_dirs.add(sk_dir.name)
            except Exception:
                continue

    for md_file in sorted(skill_dir.glob("*.md")):
        if md_file.stem in seen_dirs:
            continue
        try:
            meta = load_skill_meta_from_markdown(md_file)
            loaded[meta.name] = meta
        except Exception:
            continue

    return loaded


def load_skills_from_dir(skill_dir: Path) -> dict[str, Skill]:
    """从目录中加载所有 skill（完整加载，向后兼容）。"""
    loaded: dict[str, Skill] = {}
    if not skill_dir.is_dir():
        return loaded

    seen_dirs: set[str] = set()

    for sk_dir in sorted(skill_dir.iterdir()):
        if not sk_dir.is_dir():
            continue
        skill_md = sk_dir / "SKILL.md"
        if skill_md.exists():
            try:
                skill = load_skill_from_markdown(skill_md)
                loaded[skill.name] = skill
                seen_dirs.add(sk_dir.name)
            except Exception:
                continue

    for md_file in sorted(skill_dir.glob("*.md")):
        if md_file.stem in seen_dirs:
            continue
        try:
            skill = load_skill_from_markdown(md_file)
            loaded[skill.name] = skill
        except Exception:
            continue

    return loaded


def _all_skill_dirs() -> list[Path]:
    """返回所有可能包含外部 skill 的目录，按优先级排列。"""
    return [
        Path.cwd() / ".code-agent" / "skills",
        GLOBAL_CONFIG_DIR / "skills",
    ]


def init_skill_metas() -> dict[str, SkillMeta]:
    """合并内置 skill 元数据和外部 skill 元数据，外部覆盖同名内置。"""
    merged: dict[str, SkillMeta] = dict(BUILTIN_SKILL_METAS)
    for skill_dir in _all_skill_dirs():
        external = load_skill_metas_from_dir(skill_dir)
        merged.update(external)
    return merged


def init_skills() -> dict[str, Skill]:
    """合并内置 skill 和外部 Markdown skill，外部覆盖同名内置。

    向后兼容接口，完整加载所有 skill。
    """
    merged: dict[str, Skill] = {}
    for name, meta in BUILTIN_SKILL_METAS.items():
        merged[name] = load_skill_body(meta)
    for skill_dir in _all_skill_dirs():
        external = load_skills_from_dir(skill_dir)
        merged.update(external)
    return merged


def list_skill_metas() -> list[SkillMeta]:
    """按固定顺序返回当前可用 skill 元数据。"""
    all_metas = init_skill_metas()
    return [all_metas[name] for name in sorted(all_metas)]


def list_skills() -> list[Skill]:
    """按固定顺序返回当前可用 skills（完整加载）。"""
    all_skills = init_skills()
    return [all_skills[name] for name in sorted(all_skills)]


def get_skill_meta(skill_name: str | None) -> SkillMeta | None:
    """根据名称读取 skill 元数据，未设置或不存在时返回空。"""
    if skill_name is None:
        return None
    return init_skill_metas().get(skill_name)


def get_skill(skill_name: str | None) -> Skill | None:
    """根据名称读取完整 skill，未设置或不存在时返回空。

    如果 skill 只有元数据（尚未加载 body），会自动延迟加载。
    """
    if skill_name is None:
        return None
    metas = init_skill_metas()
    meta = metas.get(skill_name)
    if meta is None:
        return None
    return load_skill_body(meta)


class SkillManager:
    """Mutable container shared between skill tools and the main loop.

    Tools write active + changed; the main loop reads them
    and rebuilds the LangGraph when changed is True.

    激活时延迟加载 body（第二层），启动时只持有元数据（第一层）。
    """

    def __init__(self, initial: str | None = None) -> None:
        self.active: str | None = initial
        self.changed: bool = False

    def activate(self, name: str) -> str:
        meta = get_skill_meta(name)
        if meta is None:
            available = ", ".join(m.name for m in list_skill_metas())
            return f"Skill 不存在: {name}。可用 skill: {available}"
        self.active = name
        self.changed = True
        return f"已激活 skill: {name} — {meta.description}"

    def deactivate(self) -> str:
        if self.active is None:
            return "当前没有激活的 skill。"
        name = self.active
        self.active = None
        self.changed = True
        return f"已停用 skill: {name}"

    def list_available(self) -> str:
        lines: list[str] = ["可用 skill:"]
        for meta in list_skill_metas():
            tag = " (active)" if meta.name == self.active else ""
            tag_str = f" [{', '.join(meta.tags)}]" if meta.tags else ""
            lines.append(f"  {meta.name}{tag}{tag_str} — {meta.description}")
        return "\n".join(lines)

    def get_active(self) -> Skill | None:
        return get_skill(self.active)

    def get_active_meta(self) -> SkillMeta | None:
        return get_skill_meta(self.active)

    def consume_changed(self) -> bool:
        was_changed = self.changed
        self.changed = False
        return was_changed


def _make_activate_skill_tool(manager: SkillManager):
    @lc_tool
    def activate_skill(name: str) -> str:
        """激活指定名称的 skill。调用前使用 list_available_skills 查看可选列表。
        当用户请求的任务匹配某个 skill 的用途时主动激活，例如 Python 编辑 → python-edit。"""
        return manager.activate(name)
    return activate_skill


def _make_deactivate_skill_tool(manager: SkillManager):
    @lc_tool
    def deactivate_skill() -> str:
        """停用当前激活的 skill，恢复到无 skill 的通用模式。
        当 task scope 变化、不再需要当前 skill 的特殊策略时调用。"""
        return manager.deactivate()
    return deactivate_skill


def _make_list_skills_tool(manager: SkillManager):
    @lc_tool
    def list_available_skills() -> str:
        """列出所有可用的 skill 名称及其用途。在首次激活 skill 前应先调用此工具了解选项。"""
        return manager.list_available()
    return list_available_skills


def make_skill_tools(manager: SkillManager) -> list:
    return [
        _make_activate_skill_tool(manager),
        _make_deactivate_skill_tool(manager),
        _make_list_skills_tool(manager),
    ]
