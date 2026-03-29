from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .advisor import build_report
from .catalog import MODEL_CATALOG, SCENARIO_DESCRIPTIONS
from .models import ScenarioProfile, TargetProfile
from .profiling import profile_machine
from .sample_profiles import SAMPLE_PROFILES

app = typer.Typer(add_completion=False, no_args_is_help=False)
console = Console()


def _machine_table(report_json: dict) -> Table:
    machine = report_json["machine"]
    table = Table(title="Machine Profile", show_header=True, header_style="bold cyan")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("OS", machine["os_name"])
    table.add_row("Architecture", machine["architecture"])
    table.add_row("CPU", machine["cpu_name"])
    table.add_row("Cores", f'{machine["cpu_physical_cores"]} physical / {machine["cpu_logical_cores"]} logical')
    table.add_row("RAM", f'{machine["total_ram_gb"]} GB total / {machine["available_ram_gb"]} GB available')
    gpu_summary = ", ".join(f'{gpu["name"]} ({gpu["vram_gb"]} GB)' for gpu in machine["gpus"]) or "No discrete GPU detected"
    table.add_row("GPU", gpu_summary)
    table.add_row("Device class", report_json["device_class"])
    table.add_row("Overall readiness", f'{report_json["overall_score"]}/100')
    table.add_row("Readiness tier", report_json["readiness_tier"])
    if report_json.get("scenario"):
        table.add_row("Scenario", report_json["scenario"])
    return table


def _recommendation_table(report_json: dict) -> Table:
    table = Table(title="Recommended Plans", show_header=True, header_style="bold green")
    table.add_column("Runtime")
    table.add_column("Model")
    table.add_column("Quant")
    table.add_column("Score")
    table.add_column("Fit")
    table.add_column("Latency")
    table.add_column("Memory")
    for item in report_json["recommendations"]:
        table.add_row(
            item["runtime"],
            item["model"],
            item["quantization"],
            str(item["readiness_score"]),
            item["fit_confidence"],
            item["latency_band"],
            f'{item["memory_requirement_gb"]} / {item["memory_budget_gb"]} GB',
        )
    return table


def _bullet_panel(title: str, items: list[str], style: str) -> Panel:
    content = "\n".join(f"- {item}" for item in items) if items else "- none"
    return Panel(content, title=title, border_style=style)


def _runtime_table(report_json: dict) -> Table:
    table = Table(title="Runtime Detection", show_header=True, header_style="bold cyan")
    table.add_column("Runtime")
    table.add_column("Status")
    table.add_column("Evidence")
    table.add_column("Install hint")
    for item in report_json["runtime_availability"]:
        table.add_row(item["runtime"], item["status"], item["evidence"], item.get("install_hint") or "-")
    return table


def _summary_panel(report_json: dict) -> Panel:
    if report_json["recommendations"]:
        top = report_json["recommendations"][0]
        content = (
            f"[bold]{top['runtime']}[/bold] with [bold]{top['model']}[/bold] at [bold]{top['quantization']}[/bold]\n"
            f"Fit confidence: [bold]{top['fit_confidence']}[/bold] | Latency: [bold]{top['latency_band']}[/bold]\n"
            f"Best for: [bold]{report_json['target']}[/bold] workloads on this machine."
        )
    else:
        content = "No stable local plan passed the current heuristics. Treat this machine as hosted-first."
    return Panel(content, title="Operator Summary", border_style="bright_blue")


def _resolve_machine(profile_name: str | None):
    if profile_name:
        return SAMPLE_PROFILES[profile_name]
    return profile_machine()


def _report_to_markdown(report_json: dict) -> str:
    lines = [
        "# Inference Readiness Report",
        "",
        f"- overall score: **{report_json['overall_score']}/100**",
        f"- readiness tier: **{report_json['readiness_tier']}**",
        f"- target: **{report_json['target']}**",
    ]
    if report_json.get("scenario"):
        lines.append(f"- scenario: **{report_json['scenario']}**")
    lines.extend(
        [
            f"- device class: **{report_json['device_class']}**",
            "",
            "## Machine",
            "",
            f"- os: {report_json['machine']['os_name']}",
            f"- architecture: {report_json['machine']['architecture']}",
            f"- cpu: {report_json['machine']['cpu_name']}",
            f"- ram: {report_json['machine']['total_ram_gb']} GB total / {report_json['machine']['available_ram_gb']} GB available",
        ]
    )
    gpu_line = ", ".join(f"{gpu['name']} ({gpu['vram_gb']} GB)" for gpu in report_json["machine"]["gpus"]) or "No discrete GPU detected"
    lines.append(f"- gpu: {gpu_line}")
    lines.extend(["", "## Runtime detection", ""])
    for item in report_json["runtime_availability"]:
        lines.append(f"- {item['runtime']}: {item['status']} ({item['evidence']})")
    lines.extend(["", "## Recommendations", ""])
    if report_json["recommendations"]:
        for item in report_json["recommendations"]:
            lines.append(
                f"- {item['runtime']} + {item['model']} @ {item['quantization']} | score {item['readiness_score']} | fit {item['fit_confidence']} | latency {item['latency_band']}"
            )
    else:
        lines.append("- No stable local plan passed the current heuristics.")
    lines.extend(["", "## Bottlenecks", ""])
    for item in report_json["bottlenecks"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Upgrade advice", ""])
    for item in report_json["upgrade_advice"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Hosted recommendation", "", f"- {report_json['hosted_recommendation']}"])
    lines.extend(["", "## Next steps", ""])
    for item in report_json["next_steps"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


@app.command()
def analyze(
    target: TargetProfile = typer.Option("balanced", help="Primary workload profile."),
    profile: str | None = typer.Option(None, help="Use a built-in sample hardware profile."),
    scenario: ScenarioProfile | None = typer.Option(None, help="Use a scenario-oriented preset."),
) -> None:
    """Analyze the current machine and print a local inference plan."""
    report = build_report(_resolve_machine(profile), target, scenario=scenario)
    report_json = report.model_dump()
    console.print(_summary_panel(report_json))
    console.print()
    console.print(_machine_table(report_json))
    console.print()
    if report_json["recommendations"]:
        console.print(_recommendation_table(report_json))
    else:
        console.print(Panel("No stable local plan passed the current heuristics.", title="Recommendations", border_style="red"))
    console.print()
    console.print(_runtime_table(report_json))
    console.print()
    console.print(_bullet_panel("Available runtimes", report_json["available_runtimes"], "cyan"))
    console.print(_bullet_panel("Bottlenecks", report_json["bottlenecks"], "yellow"))
    console.print(_bullet_panel("Upgrade advice", report_json["upgrade_advice"], "magenta"))
    console.print(_bullet_panel("Hosted recommendation", [report_json["hosted_recommendation"]], "blue"))
    console.print(_bullet_panel("Next steps", report_json["next_steps"], "green"))


@app.command()
def export(
    output: Path = typer.Option(..., "--output", "-o", help="Path to JSON report."),
    target: TargetProfile = typer.Option("balanced", help="Primary workload profile."),
    profile: str | None = typer.Option(None, help="Use a built-in sample hardware profile."),
    scenario: ScenarioProfile | None = typer.Option(None, help="Use a scenario-oriented preset."),
    format: str = typer.Option("json", help="Export format: json or markdown."),
) -> None:
    """Export a machine readiness report as JSON."""
    report = build_report(_resolve_machine(profile), target, scenario=scenario)
    report_json = report.model_dump()
    output.parent.mkdir(parents=True, exist_ok=True)
    if format == "markdown":
        output.write_text(_report_to_markdown(report_json), encoding="utf-8")
    else:
        output.write_text(json.dumps(report_json, indent=2), encoding="utf-8")
    console.print(f"Wrote report to {output}")


@app.command()
def catalog() -> None:
    """Print the bundled model catalog."""
    table = Table(title="Model Catalog", show_header=True, header_style="bold blue")
    table.add_column("Model")
    table.add_column("Params")
    table.add_column("Context")
    table.add_column("Strengths")
    for item in MODEL_CATALOG:
        table.add_row(item.display_name, f"{item.params_b}B", f"{item.context_k}k", ", ".join(item.strengths))
    console.print(table)


@app.command()
def profiles() -> None:
    """List built-in sample hardware profiles."""
    table = Table(title="Sample Profiles", show_header=True, header_style="bold yellow")
    table.add_column("Profile")
    table.add_column("OS")
    table.add_column("RAM")
    table.add_column("GPU")
    for name, machine in SAMPLE_PROFILES.items():
        gpu = ", ".join(f"{item.name} ({item.vram_gb} GB)" for item in machine.gpus) or "CPU / unified only"
        table.add_row(name, machine.os_name, f"{machine.total_ram_gb} GB", gpu)
    console.print(table)


@app.command()
def scenarios() -> None:
    """List built-in scenario presets."""
    table = Table(title="Scenario Presets", show_header=True, header_style="bold green")
    table.add_column("Scenario")
    table.add_column("Description")
    for name, description in SCENARIO_DESCRIPTIONS.items():
        table.add_row(name, description)
    console.print(table)


@app.command()
def compare(
    left: str = typer.Option(..., help="Left sample profile name."),
    right: str = typer.Option(..., help="Right sample profile name."),
    target: TargetProfile = typer.Option("balanced", help="Primary workload profile."),
    scenario: ScenarioProfile | None = typer.Option(None, help="Use a scenario-oriented preset."),
) -> None:
    """Compare two built-in sample profiles side by side."""
    left_report = build_report(SAMPLE_PROFILES[left], target, scenario=scenario).model_dump()
    right_report = build_report(SAMPLE_PROFILES[right], target, scenario=scenario).model_dump()
    title_suffix = scenario or target
    table = Table(title=f"Profile Comparison ({title_suffix})", show_header=True, header_style="bold magenta")
    table.add_column("Field")
    table.add_column(left)
    table.add_column(right)
    table.add_row("Overall score", str(left_report["overall_score"]), str(right_report["overall_score"]))
    table.add_row("Tier", left_report["readiness_tier"], right_report["readiness_tier"])
    table.add_row("Device class", left_report["device_class"], right_report["device_class"])
    table.add_row("Top plan", _top_plan_label(left_report), _top_plan_label(right_report))
    table.add_row("Main bottleneck", _first_or_none(left_report["bottlenecks"]), _first_or_none(right_report["bottlenecks"]))
    table.add_row("Hosted guidance", left_report["hosted_recommendation"], right_report["hosted_recommendation"])
    console.print(table)


def _first_or_none(items: list[str]) -> str:
    return items[0] if items else "none"


def _top_plan_label(report_json: dict) -> str:
    if not report_json["recommendations"]:
        return "hosted-first"
    top = report_json["recommendations"][0]
    return f"{top['runtime']} + {top['model']}"


@app.command()
def doctor(
    profile: str | None = typer.Option(None, help="Use a built-in sample hardware profile."),
    scenario: ScenarioProfile | None = typer.Option(None, help="Use a scenario-oriented preset."),
    target: TargetProfile = typer.Option("balanced", help="Primary workload profile."),
) -> None:
    """Run an operational readiness diagnostic."""
    report_json = build_report(_resolve_machine(profile), target, scenario=scenario).model_dump()
    checks = Table(title="Doctor Checks", show_header=True, header_style="bold red")
    checks.add_column("Check")
    checks.add_column("Verdict")
    checks.add_column("Detail")
    checks.add_row("Readiness tier", "pass" if report_json["overall_score"] >= 55 else "warn", report_json["readiness_tier"])
    checks.add_row("Recommendation coverage", "pass" if report_json["recommendations"] else "fail", _top_plan_label(report_json))
    installed = [item for item in report_json["runtime_availability"] if item["status"] == "installed"]
    checks.add_row("Installed runtime", "pass" if installed else "warn", installed[0]["runtime"] if installed else "none detected")
    checks.add_row("Hosted fallback", "pass", report_json["hosted_recommendation"])
    console.print(checks)
    console.print()
    console.print(_bullet_panel("Next steps", report_json["next_steps"], "green"))


@app.command()
def explain(
    model: str = typer.Option(..., help="Display name of the recommended model to explain."),
    profile: str | None = typer.Option(None, help="Use a built-in sample hardware profile."),
    scenario: ScenarioProfile | None = typer.Option(None, help="Use a scenario-oriented preset."),
    target: TargetProfile = typer.Option("balanced", help="Primary workload profile."),
) -> None:
    """Explain why a recommended plan was chosen."""
    report_json = build_report(_resolve_machine(profile), target, scenario=scenario).model_dump()
    match = next((item for item in report_json["recommendations"] if item["model"] == model), None)
    if not match:
        raise typer.BadParameter(f"{model} is not present in the current recommendation set.")
    console.print(Panel("\n".join(f"- {item}" for item in match["rationale"]), title=f"Why {match['model']}", border_style="bright_green"))
    console.print()
    console.print(
        Panel(
            f"Runtime: {match['runtime']}\nQuantization: {match['quantization']}\n"
            f"Score: {match['readiness_score']}\nFit: {match['fit_confidence']}\n"
            f"Memory: {match['memory_requirement_gb']} / {match['memory_budget_gb']} GB",
            title="Plan details",
            border_style="cyan",
        )
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
