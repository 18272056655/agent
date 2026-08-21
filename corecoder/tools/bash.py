"""Shell command execution with safety checks (P1-6: Docker 沙箱可选).

本地模式（默认，向后兼容）：
- Output capture with truncation (head+tail preserved)
- Timeout support
- Dangerous command detection
- Working directory tracking (cd awareness)

Docker 沙箱模式（sandbox="docker" 或环境变量 CORECODER_BASH_SANDBOX=docker）：
- `docker run --rm --network none`：容器退出即删 + 彻底断网（无法外联/下载）
- 只读挂载：宿主工作目录以 readonly 方式 bind 到容器 /workspace，
  容器内命令可读但改不了宿主任何文件 —— 评估/未知代码跑在隔离环境
- 资源限制：--memory（默认 512m）与 --cpus（默认 0.5）双限，防死循环拖垮宿主
- 超时：docker kill 兜底清理残留容器（--name 唯一命名，超时即杀）
- 危险命令正则黑名单在两种模式下都生效（纵深防御，沙箱外还有一道）

切换方式：
    BashTool(sandbox="docker", image="python:3.11-slim", memory_limit="512m", cpus_limit="0.5")
    # 或环境变量（进程级全局开关，评估入口也用它）：
    #   CORECODER_BASH_SANDBOX=docker
    #   CORECODER_SANDBOX_IMAGE / CORECODER_SANDBOX_MEMORY / CORECODER_SANDBOX_CPUS
"""

import os
import re
import shutil
import subprocess
import threading
import time
from .base import Tool
from .registry import register

# Track cwd across commands (Claude Code does this too). Thread-local, so that
# when the agent executes tools in parallel two bash calls never race on one
# shared global: each worker thread carries its own cwd. See article 05.
_local = threading.local()

# patterns that could wreck the filesystem or leak secrets
_DANGEROUS_PATTERNS = [
    # recursive delete aimed at root/home (force flag optional)
    (r"\brm\s+(-\w*)?-r\w*\s+(/|~|\$HOME)", "recursive delete on home/root"),
    # recursive (-r/-R) and force (-f) flags together, in any order or spacing
    (r"\brm\b(?=(?:.*\s)?-\w*[rR])(?=(?:.*\s)?-\w*f)", "force recursive delete"),
    # the same, written with long-form flags
    (r"\brm\b.*--recursive\b.*--force\b|\brm\b.*--force\b.*--recursive\b", "force recursive delete"),
    (r"\bmkfs\b", "format filesystem"),
    (r"\bdd\s+.*of=/dev/", "raw disk write"),
    (r">\s*/dev/sd[a-z]", "overwrite block device"),
    (r"\bchmod\s+(-R\s+)?777\s+/", "chmod 777 on root"),
    (r":\(\)\s*\{.*:\|:.*\}", "fork bomb"),
    (r"\bcurl\b.*\|\s*(sudo\s+)?(ba)?sh\b", "pipe curl to shell"),
    (r"\bwget\b.*\|\s*(sudo\s+)?(ba)?sh\b", "pipe wget to shell"),
]

# Docker 沙箱默认值（P1-6）
SANDBOX_IMAGE = "python:3.11-slim"
SANDBOX_MEMORY = "512m"
SANDBOX_CPUS = "0.5"
_CONTAINER_PREFIX = "corecoder-sandbox"


@register
class BashTool(Tool):
    name = "bash"
    access = "write"  # 可执行任意命令，含文件/系统状态变更
    description = (
        "Execute a shell command. Returns stdout, stderr, and exit code. "
        "Use this for running tests, installing packages, git operations, etc. "
        "In sandbox mode the command runs inside an isolated Docker container "
        "(read-only workspace, no network, CPU/memory limits)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to run",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default 120)",
            },
        },
        "required": ["command"],
    }

    def __init__(
        self,
        sandbox: str | None = None,
        image: str | None = None,
        memory_limit: str | None = None,
        cpus_limit: str | None = None,
    ):
        # 显式参数 > 环境变量 > 本地执行（默认，向后兼容）
        self.sandbox = (sandbox or os.environ.get("CORECODER_BASH_SANDBOX") or "local").lower()
        if self.sandbox not in ("local", "docker"):
            raise ValueError(f"invalid sandbox: {self.sandbox!r} (expected 'local' or 'docker')")
        self.image = image or os.environ.get("CORECODER_SANDBOX_IMAGE", SANDBOX_IMAGE)
        self.memory_limit = memory_limit or os.environ.get("CORECODER_SANDBOX_MEMORY", SANDBOX_MEMORY)
        self.cpus_limit = cpus_limit or os.environ.get("CORECODER_SANDBOX_CPUS", SANDBOX_CPUS)

    def execute(self, command: str, timeout: int = 120) -> str:
        # safety check (纵深防御：沙箱内外都先过黑名单)
        warning = _check_dangerous(command)
        if warning:
            return f"⚠ Blocked: {warning}\nCommand: {command}\nIf intentional, modify the command to be more specific."

        # use this thread's own tracked working directory
        cwd = getattr(_local, "cwd", None) or os.getcwd()

        if self.sandbox == "docker":
            return self._execute_docker(command, timeout, cwd)
        return self._execute_local(command, timeout, cwd)

    # ---------------- 本地执行（原逻辑） ----------------

    def _execute_local(self, command: str, timeout: int, cwd: str) -> str:
        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=cwd,
            )
            # track cd commands so next command runs in the right place
            if proc.returncode == 0:
                _update_cwd(command, cwd)
            return _format_output(proc)
        except subprocess.TimeoutExpired:
            return f"Error: timed out after {timeout}s"
        except Exception as e:
            return f"Error running command: {e}"

    # ---------------- Docker 沙箱执行（P1-6） ----------------

    def _execute_docker(self, command: str, timeout: int, cwd: str) -> str:
        if shutil.which("docker") is None:
            return (
                "Error: Docker not found on this machine. Install Docker Desktop / Docker Engine, "
                "or set CORECODER_BASH_SANDBOX= to fall back to local execution."
            )
        container = f"{_CONTAINER_PREFIX}-{os.getpid()}-{threading.get_ident()}-{int(time.time() * 1000)}"
        argv = _build_docker_args(
            cwd=cwd,
            image=self.image,
            memory=self.memory_limit,
            cpus=self.cpus_limit,
            container_name=container,
        ) + [command]
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=cwd,
            )
            if proc.returncode == 0:
                _update_cwd(command, cwd)
            return _format_output(proc)
        except subprocess.TimeoutExpired:
            # 兜底清理：超时后容器可能仍在跑，按唯一名 kill 掉
            subprocess.run(["docker", "kill", container], capture_output=True)
            return f"Error: timed out after {timeout}s (sandbox container killed)"
        except Exception as e:
            return f"Error running command in sandbox: {e}"


def _build_docker_args(
    cwd: str,
    image: str,
    memory: str,
    cpus: str,
    container_name: str,
) -> list[str]:
    """构造 docker run 沙箱参数（纯函数，便于单测）。

    - --rm：容器命令结束即删除，不留残留
    - --network none：彻底断网，命令无法外联
    - --mount ...readonly：宿主 cwd 只读挂载到容器 /workspace（用 --mount 而非 -v，
      规避 Windows 盘符冒号与 -v 分隔符的歧义）
    - --memory / --cpus：资源限制，防死循环/内存爆炸拖垮宿主
    - 镜像内 /bin/bash 执行命令（python slim 基于 debian，自带 bash）
    """
    source = cwd.replace(os.sep, "/")  # Windows 反斜杠 → 正斜杠，Docker CLI 跨平台
    return [
        "docker", "run", "--rm",
        "--name", container_name,
        "--network", "none",
        "--mount", f"type=bind,source={source},target=/workspace,readonly",
        "-w", "/workspace",
        "--memory", memory,
        "--cpus", cpus,
        image,
        "/bin/bash", "-c",
    ]


def _format_output(proc: subprocess.CompletedProcess) -> str:
    """统一 stdout/stderr/exit code 拼接与长输出截断（head+tail）。"""
    out = proc.stdout
    if proc.stderr:
        out += f"\n[stderr]\n{proc.stderr}"
    if proc.returncode != 0:
        out += f"\n[exit code: {proc.returncode}]"
    if len(out) > 15_000:
        out = (
            out[:6000]
            + f"\n\n... truncated ({len(out)} chars total) ...\n\n"
            + out[-3000:]
        )
    return out.strip() or "(no output)"


def _check_dangerous(cmd: str) -> str | None:
    """Return a warning string if the command looks destructive, else None."""
    for pattern, reason in _DANGEROUS_PATTERNS:
        if re.search(pattern, cmd):
            return reason
    return None


def _update_cwd(command: str, current_cwd: str):
    """Track directory changes from cd commands, per thread."""
    # walk each cd in a && chain, resolving relative targets against the dir the
    # previous cd landed in (not the original cwd) so `cd a && cd b` ends in a/b
    running = current_cwd
    changed = False
    for part in command.split("&&"):
        part = part.strip()
        if part.startswith("cd "):
            target = part[3:].strip().strip("'\"")
            if target:
                new_dir = os.path.normpath(os.path.join(running, os.path.expanduser(target)))
                if os.path.isdir(new_dir):
                    running = new_dir
                    changed = True
    if changed:
        _local.cwd = running
