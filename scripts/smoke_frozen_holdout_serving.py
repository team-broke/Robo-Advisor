"""Verify the historical serving bundle through the product's actual HTTP entry points."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from scripts.integration_smoke import Client, Report, web_checks

SECTIONS = ("portfolio", "rl_performance", "shap", "risk_monitor", "anova")


def check_api(api, report, model_id, samples):
    readiness, _, _, _ = api.call("GET", "/ready")
    report.check("frozen serving readiness", readiness == 200, str(readiness))
    status, health, _, _ = api.call("GET", "/health")
    required = ("optimizer", "explainer", "backtests", "dashboard")
    report.check(
        "frozen API services loaded",
        status == 200 and all(health.get("services", {}).get(name) for name in required),
        str(health.get("reasons", {})),
    )
    status, allocation, _, _ = api.call("POST", "/optimize", {})
    report.check("frozen allocation", status == 200 and allocation.get("model_id") == model_id)
    if status != 200:
        return
    stamp = allocation["as_of"]
    weights = allocation["weights"]
    report.check(
        "historical allocation mode", allocation.get("decision_kind") == "historical_research"
    )
    report.check(
        "effective drawdown safeguard target",
        abs(weights["cash_weight"] - 1.0) < 1e-10
        and sum(item["weight"] for item in weights["asset_weights"]) < 1e-10,
        stamp,
    )

    status, explanation, _, _ = api.call(
        "POST", "/explain", {"asset": "CASH", "as_of": stamp, "top_k": 20}
    )
    if status == 200:
        reconstructed = explanation["base_value"] + sum(explanation["group_contributions"].values())
        coherent = (
            explanation["model_id"] == model_id
            and explanation["unit"] == "target_weight"
            and abs(reconstructed - weights["cash_weight"]) < 1e-8
            and abs(explanation["prediction"] - weights["cash_weight"]) < 1e-8
            and abs(explanation["group_contributions"].get("safeguard_override", 0)) > 1e-8
        )
    else:
        coherent = False
    report.check("same-model SHAP matches the effective cash target", coherent, str(status))

    scores = {}
    for strategy in ("ppo", "equal_weight", "mvo", "benchmark"):
        status, payload, _, _ = api.call("GET", f"/backtest?strategy={strategy}&window=test")
        report.check(
            f"GET /backtest {strategy}", status == 200 and len(payload.get("metrics", {})) == 12
        )
        if status == 200:
            scores[strategy] = payload["metrics"]
    if "ppo" in scores and "mvo" in scores:
        report.check("frozen holdout PPO and MVO metrics match", scores["ppo"] == scores["mvo"])

    for section in SECTIONS:
        status, payload, _, _ = api.call("GET", f"/dashboard/{section}")
        expected = None if section == "anova" else model_id
        report.check(
            f"GET /dashboard/{section}", status == 200 and payload.get("model_id") == expected
        )
        if status != 200:
            continue
        data = payload["data"]
        if section == "risk_monitor":
            report.check(
                "guard and dated research tags are available", bool(data["safeguard_events"])
            )
        if section == "anova":
            report.check(
                "all three ANOVA tests are displayed as separate evidence",
                {row["test_id"] for row in data["results"]} == {"1", "2", "3"}
                and "별개의" in data["note"],
            )

    for method, endpoint, body in (
        ("POST", "/optimize", {}),
        ("POST", "/explain", {"asset": "CASH", "as_of": stamp}),
        ("GET", "/backtest?strategy=ppo&window=test", None),
    ):
        timings = [api.call(method, endpoint, body) for _ in range(samples)]
        milliseconds = [item[3] for item in timings]
        p95 = statistics.quantiles(milliseconds, n=100, method="inclusive")[94]
        report.check(
            f"{endpoint} inference under 5 seconds",
            all(item[0] == 200 for item in timings) and max(milliseconds) < 5000,
            f"n={samples} p95={p95:.2f}ms max={max(milliseconds):.2f}ms",
        )


def check_research(api, report, query, documents):
    kinds = {}
    with documents.open(encoding="utf-8") as registered:
        for line in registered:
            if line.strip():
                item = json.loads(line)
                kinds[item["doc_id"]] = item["source"]
    started = time.monotonic()
    status, payload, _, elapsed = api.call("POST", "/research", query)
    report.check(
        "research request accepted",
        status in (200, 202) and elapsed < 5000,
        f"HTTP {status}, {elapsed:.2f}ms",
    )
    cold = status == 202
    if cold:
        job = payload["job_id"]
        while time.monotonic() - started < 30:
            status, reply, _, _ = api.call("GET", f"/research/jobs/{job}")
            if status != 200:
                payload = {}
                break
            if reply["status"] in ("completed", "failed"):
                payload = reply.get("result") or {}
                break
            time.sleep(0.2)
    duration = time.monotonic() - started
    completed = payload.get("status") == "completed"
    report.check(
        "uncached cited evidence response within five seconds",
        cold and completed and duration < 5,
        f"{duration:.2f}s · {payload.get('result_kind', 'no_result')}",
    )
    report.check(
        "uncached full research report within five seconds",
        cold and completed and duration < 5 and payload.get("result_kind") == "agent_report",
    )
    citations = {
        item["doc_id"] for claim in payload.get("claims", []) for item in claim["citations"]
    }
    sources = {kinds.get(source_id) for source_id in citations}
    report.check(
        "pinned DART and financial-news citations",
        "dart" in sources and bool(sources & {"rss", "naver_news"}) and None not in sources,
        str(sorted(source for source in sources if source is not None)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--web", default="http://localhost:3000")
    parser.add_argument("--dashboard", default="http://localhost:8501")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--research-request", type=Path)
    parser.add_argument("--research-documents", type=Path)
    parser.add_argument("--report-json", type=Path)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least two")
    if args.research_request and not args.research_documents:
        parser.error("--research-request requires --research-documents")
    model_id = json.loads(args.freeze.read_bytes())["model_sha256"]
    api = Client(args.api)
    report = Report()
    check_api(api, report, model_id, args.samples)
    web_checks(Client(args.web, origin=args.web), report)
    status, _, _, _ = Client(args.dashboard).call("GET", "/_stcore/health")
    report.check("Streamlit health", status == 200, str(status))
    if args.research_request:
        check_research(
            api, report, json.loads(args.research_request.read_bytes()), args.research_documents
        )
    if args.report_json:
        evidence = {
            "model_sha256": model_id,
            "checks": [
                {"name": name, "passed": passed, "detail": detail}
                for name, passed, detail in report.rows
            ],
        }
        args.report_json.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    raise SystemExit(0 if report.summary() else 1)


if __name__ == "__main__":
    main()
