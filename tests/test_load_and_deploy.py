import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOAD = ROOT / "tests" / "load"
DEPLOY = ROOT / "deploy" / "azure_deploy.sh"


# ---- k6 --------------------------------------------------------------------
def test_k6_ramps_50_500_1000_with_the_required_thresholds():
    js = (LOAD / "k6_stress_test.js").read_text()
    assert [int(t) for t in re.findall(r"target:\s*(\d+)", js)] == [50, 500, 1000, 1000, 0]
    assert "answered_duration: ['p(95)<2500']" in js and "real_errors: ['rate<0.01']" in js
    assert "expectedStatuses(200, 503)" in js  # shed responses are expected, not errors


def test_k6_and_jmeter_use_the_same_questions():
    js = (LOAD / "k6_stress_test.js").read_text()
    block = js[js.index("const QUESTIONS = ["):js.index("];", js.index("const QUESTIONS"))]
    k6_questions = set(re.findall(r"'([^']+)'", block))
    csv_questions = set((LOAD / "questions.csv").read_text().splitlines())
    assert k6_questions == csv_questions and len(csv_questions) == 10


@pytest.mark.skipif(not os.environ.get("K6_BIN"), reason="set K6_BIN to a k6 binary to validate the script")
def test_k6_accepts_the_script():
    out = subprocess.run([os.environ["K6_BIN"], "inspect", str(LOAD / "k6_stress_test.js")],
                         capture_output=True, text=True, check=True).stdout
    assert [s["target"] for s in json.loads(out)["stages"]] == [50, 500, 1000, 1000, 0]


# ---- JMeter ----------------------------------------------------------------
@pytest.fixture(scope="module")
def jmx():
    return ET.parse(LOAD / "jmeter_plan.jmx").getroot()


def test_jmeter_plan_structure(jmx):
    groups = [g.get("testname") for g in jmx.iter("ThreadGroup")]
    assert groups == ["Sustained throughput", "Endurance", "Observer (health and metrics)"]
    paths = [p.text for p in jmx.iter("stringProp") if p.get("name") == "HTTPSampler.path"]
    assert paths.count("/query") == 2 and "/metrics" in paths and "/health" in paths
    text = (LOAD / "jmeter_plan.jmx").read_text()
    for prop in ("host", "port", "sustained_threads", "endurance_seconds", "rpm", "questions"):
        assert f"__P({prop}," in text
    assert any(e.get("testname", "").startswith("Treat 503") for e in jmx.iter("JSR223PostProcessor"))
    assert len(list(jmx.iter("ConstantThroughputTimer"))) == 1


@pytest.mark.skipif(not os.environ.get("JMETER_BIN"), reason="set JMETER_BIN to run the plan against a live server")
def test_jmeter_plan_runs_against_a_live_server(tmp_path, rag):
    import socket, threading, time, uvicorn
    from healthrag.api import create_app
    from healthrag.workflow import Workflow

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(Workflow(rag)), port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True); t.start()
    while not server.started:
        time.sleep(0.05)
    try:
        subprocess.run([os.environ["JMETER_BIN"], "-n", "-t", "jmeter_plan.jmx", "-l", str(tmp_path / "r.jtl"), "-j", str(tmp_path / "jmeter.log"),
                        f"-Jport={port}", "-Jsustained_threads=3", "-Jsustained_seconds=4",
                        "-Jendurance_threads=1", "-Jendurance_seconds=4", "-Jramp_seconds=1", "-Jrpm=600"],
                       cwd=LOAD, check=True, capture_output=True)
    finally:
        server.should_exit = True; t.join(5)
    import importlib.util
    spec = importlib.util.spec_from_file_location("summarize_jtl", LOAD / "summarize_jtl.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    result = mod.summarise(str(tmp_path / "r.jtl"))
    assert result["requests"] > 0 and result["real_error_rate_pct"] == 0


def test_recorded_load_results_are_consistent():
    k6 = json.loads((LOAD / "results" / "k6_summary.json").read_text())["metrics"]
    assert k6["vus_max"]["values"]["max"] == 1000
    assert k6["real_errors"]["values"]["rate"] < 0.01
    jm = json.loads((LOAD / "results" / "jmeter_summary.json").read_text())
    assert jm["requests"] == sum(jm["response_codes"].values()) > 0


# ---- deploy ----------------------------------------------------------------
def dry_run(**env):
    base = {k: v for k, v in os.environ.items() if k not in ("REDIS_URL", "AZURE_STORAGE_CONNECTION_STRING")}
    return subprocess.run(["bash", str(DEPLOY)], env={**base, "DRY_RUN": "1", **env}, capture_output=True, text=True)


def test_deploy_script_is_valid_bash():
    assert subprocess.run(["bash", "-n", str(DEPLOY)]).returncode == 0


def test_deploy_requires_a_resource_group():
    r = dry_run(RESOURCE_GROUP="")
    assert r.returncode != 0 and "RESOURCE_GROUP" in r.stderr


def test_deploy_dry_run_lists_the_azure_steps_in_order():
    r = dry_run(RESOURCE_GROUP="rg1", APP_NAME="myapp", MAX_REPLICAS="7")
    assert r.returncode == 0, r.stderr
    cmds = [l for l in r.stdout.splitlines() if l.startswith("+ az")]
    assert [c.split()[2] + " " + c.split()[3] for c in cmds] == [
        "group create", "containerapp up", "containerapp update", "containerapp show"]
    out = r.stdout
    assert "--name myapp" in out and "--resource-group rg1" in out and "--target-port 8000" in out
    assert "--ingress external" in out and "--max-replicas 7" in out and "HEALTHRAG_MAX_IN_FLIGHT=100" in out
    assert "nothing was deployed" in out


def test_deploy_secrets_are_wired_by_reference_and_masked():
    r = dry_run(RESOURCE_GROUP="rg1", REDIS_URL="rediss://:hunter2@cache.example:6380/0",
                AZURE_STORAGE_CONNECTION_STRING="AccountKey=supersecret")
    assert r.returncode == 0, r.stderr
    assert "hunter2" not in r.stdout and "supersecret" not in r.stdout
    assert "containerapp secret set" in r.stdout
    assert "REDIS_URL=secretref:redis-url" in r.stdout and "secretref:storage-conn" in r.stdout


def test_dockerfile_basics():
    d = (ROOT / "Dockerfile").read_text()
    assert d.startswith("FROM python:3.")
    assert "EXPOSE 8000" in d and "USER app" in d and "COPY data ./data" in d
    assert '"healthrag.api:app"' in d and "HEALTHCHECK" in d
    assert "tests" in (ROOT / ".dockerignore").read_text().split()
