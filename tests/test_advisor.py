from inference_readiness_advisor.advisor import build_report
from inference_readiness_advisor.models import GPUProfile, MachineProfile


def make_machine(**overrides):
    base = {
        "os_name": "Linux",
        "os_version": "test",
        "architecture": "x86_64",
        "cpu_name": "Test CPU",
        "cpu_physical_cores": 8,
        "cpu_logical_cores": 16,
        "total_ram_gb": 32.0,
        "available_ram_gb": 26.0,
        "gpus": [],
        "is_apple_silicon": False,
    }
    base.update(overrides)
    return MachineProfile(**base)


def test_big_nvidia_machine_surfaces_vllm():
    machine = make_machine(gpus=[GPUProfile(name="RTX 4090", vendor="nvidia", vram_gb=24.0)])
    report = build_report(machine, "coding")
    assert "vLLM" in report.available_runtimes
    assert report.recommendations
    assert any(item.runtime == "vLLM" for item in report.recommendations)


def test_apple_silicon_prefers_mlx_path():
    machine = make_machine(os_name="Darwin", architecture="arm64", total_ram_gb=36.0, available_ram_gb=30.0, is_apple_silicon=True)
    report = build_report(machine, "agentic")
    assert "MLX" in report.available_runtimes
    assert any(item.runtime == "MLX" for item in report.recommendations)


def test_small_machine_gets_upgrade_advice():
    machine = make_machine(total_ram_gb=8.0, available_ram_gb=5.5, cpu_logical_cores=4)
    report = build_report(machine, "rag")
    assert report.bottlenecks
    assert report.upgrade_advice
