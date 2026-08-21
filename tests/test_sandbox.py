"""Docker 沙箱测试（P1-6）：

- 命令构造是纯函数，无需 Docker 即可断言（--rm / --network none / 只读挂载 / 资源限制）
- 本地模式默认不变（回归保护）
- Docker 真跑测试：本机有可用 Docker 才执行，否则自动跳过
"""

import shutil
import subprocess

import pytest

from corecoder.tools.bash import (
    _build_docker_args,
    _CONTAINER_PREFIX,
    BashTool,
)


# ---------------------------------------------------------------------------
# 命令构造（纯函数，无 Docker 依赖）
# ---------------------------------------------------------------------------

def test_build_docker_args_isolation():
    """沙箱命令必须含 --rm、--network none、只读挂载、资源限制。"""
    args = _build_docker_args(
        cwd=r"d:\repo\sub",
        image="python:3.11-slim",
        memory="512m",
        cpus="0.5",
        container_name=f"{_CONTAINER_PREFIX}-test",
    )
    s = " ".join(args)
    assert args[:2] == ["docker", "run"]
    assert "--rm" in args                                  # 退出即删
    assert args[args.index("--network") + 1] == "none"     # 彻底断网
    assert "--memory" in args and args[args.index("--memory") + 1] == "512m"
    assert "--cpus" in args and args[args.index("--cpus") + 1] == "0.5"
    # 只读挂载：source 用正斜杠（Windows 盘符兼容），target=/workspace，readonly
    mount = args[args.index("--mount") + 1]
    assert mount == "type=bind,source=d:/repo/sub,target=/workspace,readonly"
    assert args[args.index("-w") + 1] == "/workspace"
    assert "python:3.11-slim" in args
    assert args[-2:] == ["/bin/bash", "-c"]                # 命令经容器内 bash 执行


def test_bash_tool_defaults_to_local():
    """默认本地执行（无环境变量），向后兼容。"""
    assert BashTool().sandbox == "local"


def test_bash_tool_sandbox_from_env(monkeypatch):
    """进程级环境变量开关生效。"""
    monkeypatch.setenv("CORECODER_BASH_SANDBOX", "docker")
    monkeypatch.setenv("CORECODER_SANDBOX_IMAGE", "ubuntu:22.04")
    monkeypatch.setenv("CORECODER_SANDBOX_MEMORY", "256m")
    monkeypatch.setenv("CORECODER_SANDBOX_CPUS", "1")
    t = BashTool()
    assert t.sandbox == "docker"
    assert t.image == "ubuntu:22.04"
    assert t.memory_limit == "256m"
    assert t.cpus_limit == "1"


def test_bash_tool_explicit_overrides_env(monkeypatch):
    monkeypatch.setenv("CORECODER_BASH_SANDBOX", "docker")
    assert BashTool(sandbox="local").sandbox == "local"


def test_bash_tool_invalid_sandbox_raises():
    with pytest.raises(ValueError, match="sandbox"):
        BashTool(sandbox="chroot")


def test_bash_docker_without_docker_binary(monkeypatch):
    """本机没有 docker 时返回清晰错误，而不是崩溃。"""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    r = BashTool(sandbox="docker").execute("echo hi")
    assert "Docker not found" in r


def test_bash_local_regression():
    """本地模式行为不变（回归保护）。"""
    t = BashTool(sandbox="local")
    assert "hello" in t.execute("echo hello")
    assert "exit code: 42" in t.execute("exit 42")
    assert "Blocked" in t.execute("rm -rf /")


def test_bash_docker_blacklist_still_active(monkeypatch):
    """沙箱外还保留黑名单纵深防御：危险命令先被拦。"""
    monkeypatch.setenv("CORECODER_BASH_SANDBOX", "docker")
    r = BashTool().execute("rm -rf /")
    assert "Blocked" in r


# ---------------------------------------------------------------------------
# 真跑 Docker（本机可用才执行）
# ---------------------------------------------------------------------------

def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(
            ["docker", "info"], capture_output=True, timeout=10
        ).returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False


@pytest.mark.skipif(not _docker_available(), reason="本机无可用 Docker")
def test_bash_docker_readonly_mount(tmp_path, monkeypatch):
    """容器内工作目录只读：写文件必须失败（读留写裁的容器层验证）。"""
    (tmp_path / "payload.txt").write_text("secret", encoding="utf-8")
    # 容器只读挂载的是 BashTool 的 cwd，把进程 cwd 指到 tmp_path 才能让
    # payload.txt 出现在容器 /workspace 里（此前本机无 Docker 一直跳过，未暴露）
    monkeypatch.chdir(tmp_path)
    t = BashTool(sandbox="docker")
    r = t.execute("cat payload.txt")
    assert "secret" in r                        # 可读宿主文件
    r2 = t.execute("touch should_not_exist.txt && echo WROTE")
    assert "WROTE" not in r2                    # 只读挂载：写不进宿主 cwd


@pytest.mark.skipif(not _docker_available(), reason="本机无可用 Docker")
def test_bash_docker_no_network():
    """容器内无网络：curl 外网必须失败。"""
    t = BashTool(sandbox="docker")
    r = t.execute("curl -sS --max-time 5 https://example.com || echo NO_NET")
    assert "NO_NET" in r


@pytest.mark.skipif(not _docker_available(), reason="本机无可用 Docker")
def test_bash_docker_runs_real_command():
    """容器内正常执行命令（python 可用）。"""
    t = BashTool(sandbox="docker")
    r = t.execute("python --version")
    assert "Python" in r
