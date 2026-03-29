from pathlib import Path

from typer.testing import CliRunner

from inference_readiness_advisor.cli import app

runner = CliRunner()


def test_catalog_command_lists_models():
    result = runner.invoke(app, ["catalog"])
    assert result.exit_code == 0
    assert "Model Catalog" in result.stdout
    assert "Qwen 2.5 7B Instruct" in result.stdout


def test_export_writes_json(tmp_path: Path):
    output = tmp_path / "report.json"
    result = runner.invoke(app, ["export", "--output", str(output)])
    assert result.exit_code == 0
    assert output.exists()
    assert '"overall_score"' in output.read_text(encoding="utf-8")


def test_profiles_lists_showcase_machines():
    result = runner.invoke(app, ["profiles"])
    assert result.exit_code == 0
    assert "budget-laptop" in result.stdout
    assert "workstation-4090" in result.stdout


def test_compare_outputs_side_by_side_table():
    result = runner.invoke(app, ["compare", "--left", "budget-laptop", "--right", "apple-pro", "--scenario", "coding-copilot"])
    assert result.exit_code == 0
    assert "Profile Comparison" in result.stdout
    assert "apple-pro" in result.stdout
    assert "coding-copilot" in result.stdout


def test_scenarios_lists_presets():
    result = runner.invoke(app, ["scenarios"])
    assert result.exit_code == 0
    assert "coding-copilot" in result.stdout
    assert "agent-runner" in result.stdout


def test_markdown_export_writes_report(tmp_path: Path):
    output = tmp_path / "report.md"
    result = runner.invoke(
        app,
        ["export", "--output", str(output), "--profile", "gaming-rig", "--scenario", "coding-copilot", "--format", "markdown"],
    )
    assert result.exit_code == 0
    contents = output.read_text(encoding="utf-8")
    assert "# Inference Readiness Report" in contents
    assert "## Next steps" in contents
    assert "## Hosted recommendation" in contents


def test_doctor_outputs_diagnostic_table():
    result = runner.invoke(app, ["doctor", "--profile", "budget-laptop", "--scenario", "coding-copilot"])
    assert result.exit_code == 0
    assert "Doctor Checks" in result.stdout
    assert "Hosted fallback" in result.stdout


def test_explain_outputs_plan_rationale():
    result = runner.invoke(app, ["explain", "--profile", "apple-pro", "--scenario", "agent-runner", "--model", "Qwen 2.5 14B Instruct"])
    assert result.exit_code == 0
    assert "Why Qwen 2.5 14B Instruct" in result.stdout
    assert "Plan details" in result.stdout
