"""CLI entry point for the FinSight Visual Task Factory pipeline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from finsight_vtf.schema import DifficultyTier, TaskFamily


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vtf",
        description="FinSight-VTF: Visual Task Factory for Dense Quantitative Dashboards",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── generate ──────────────────────────────────────────────────────────
    gen_p = sub.add_parser("generate", help="Generate dashboard images + task packages")
    gen_p.add_argument("--seeds", type=str, default="100-105")
    gen_p.add_argument("--families", type=str, default="all")
    gen_p.add_argument("--tiers", type=str, default="all")
    gen_p.add_argument("--out", type=str, default="outputs")

    # ── validate ──────────────────────────────────────────────────────────
    val_p = sub.add_parser("validate", help="Run independent validation gates & counterfactual checks")
    val_p.add_argument("--tasks-dir", type=str, required=True)
    val_p.add_argument("--counterfactuals", action="store_true", help="Also run visual counterfactual re-render checks")
    val_p.add_argument("--out", type=str, default="")

    # ── mutate-test ───────────────────────────────────────────────────────
    mut_p = sub.add_parser("mutate-test", help="Run verifier mutation testing across generated tasks")
    mut_p.add_argument("--tasks-dir", type=str, required=True)
    mut_p.add_argument("--out", type=str, default="")

    # ── evaluate ──────────────────────────────────────────────────────────
    eval_p = sub.add_parser("evaluate", help="Run evaluation (baselines / simulated / live / all-offline)")
    eval_p.add_argument("--tasks-dir", type=str, required=True)
    eval_p.add_argument("--mode", choices=["baseline", "simulated", "all-offline", "live"], default="all-offline")
    eval_p.add_argument("--models", type=str, default="all")
    eval_p.add_argument("--out", type=str, default="outputs/eval_results")

    # ── report ────────────────────────────────────────────────────────────
    rep_p = sub.add_parser("report", help="Generate evaluation charts, Markdown summary, and HTML inspector")
    rep_p.add_argument("--tasks-dir", type=str, required=True)
    rep_p.add_argument("--eval-dir", type=str, default="outputs/eval_results")
    rep_p.add_argument("--out", type=str, default="outputs/reports")

    # ── run-all ───────────────────────────────────────────────────────────
    all_p = sub.add_parser("run-all", help="Run full pipeline end-to-end: generate -> validate -> mutate-test -> evaluate -> report")
    all_p.add_argument("--seeds", type=str, default="100-102")
    all_p.add_argument("--families", type=str, default="all")
    all_p.add_argument("--tiers", type=str, default="all")
    all_p.add_argument("--out", type=str, default="outputs")
    all_p.add_argument("--mode", choices=["baseline", "simulated", "all-offline"], default="all-offline")

    args = parser.parse_args(argv)

    if args.command == "generate":
        _cmd_generate(args)
    elif args.command == "validate":
        _cmd_validate(args)
    elif args.command == "mutate-test":
        _cmd_mutate_test(args)
    elif args.command == "evaluate":
        _cmd_evaluate(args)
    elif args.command == "report":
        _cmd_report(args)
    elif args.command == "run-all":
        _cmd_run_all(args)


def _parse_seeds(seed_str: str) -> list[int]:
    if "-" in seed_str and "," not in seed_str:
        parts = seed_str.split("-")
        return list(range(int(parts[0]), int(parts[1]) + 1))
    return [int(s.strip()) for s in seed_str.split(",")]


def _parse_families(fam_str: str) -> list[TaskFamily]:
    if fam_str.strip().lower() == "all":
        return list(TaskFamily)
    return [TaskFamily(f.strip()) for f in fam_str.split(",")]


def _parse_tiers(tier_str: str) -> list[DifficultyTier]:
    if tier_str.strip().lower() == "all":
        return list(DifficultyTier)
    return [DifficultyTier(t.strip()) for t in tier_str.split(",")]


def _cmd_generate(args: argparse.Namespace) -> None:
    from finsight_vtf.generator import generate_dashboard_spec
    from finsight_vtf.renderer import render_dashboard
    from finsight_vtf.synthesizer import synthesize_tasks

    seeds = _parse_seeds(args.seeds)
    families = _parse_families(args.families)
    tiers = _parse_tiers(args.tiers)
    out_root = Path(args.out)

    all_tasks = []
    total = len(seeds) * len(families) * len(tiers)
    done = 0

    for seed in seeds:
        for family in families:
            for tier in tiers:
                done += 1
                print(f"[{done}/{total}] Generating {family.value} / {tier.value} / seed={seed} ...")

                spec = generate_dashboard_spec(seed, family, tier)
                task_dir = out_root / "tasks" / spec.dashboard_id
                task_dir.mkdir(parents=True, exist_ok=True)

                spec_path = task_dir / "dashboard_spec.json"
                spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

                img_path, layout = render_dashboard(spec, task_dir)
                layout_path = task_dir / "layout.json"
                layout_path.write_text(layout.model_dump_json(indent=2), encoding="utf-8")

                tasks = synthesize_tasks(
                    spec,
                    image_path=str(img_path),
                    layout_path=str(layout_path),
                    spec_path=str(spec_path),
                    layout=layout,
                )

                for t in tasks:
                    task_file = task_dir / f"task_{t.task_id}.json"
                    task_file.write_text(t.model_dump_json(indent=2), encoding="utf-8")
                    all_tasks.append(t)

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_tasks": len(all_tasks),
        "seeds": seeds,
        "families": [f.value for f in families],
        "tiers": [t.value for t in tiers],
        "task_ids": [t.task_id for t in all_tasks],
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nGenerated {len(all_tasks)} tasks -> {out_root}")


def _cmd_validate(args: argparse.Namespace) -> None:
    from finsight_vtf.gates import run_visual_counterfactual_check, validate_task
    from finsight_vtf.schema import DashboardSpec, LayoutRegistry, TaskRecord

    tasks_dir = Path(args.tasks_dir)
    if not tasks_dir.exists():
        print(f"Directory not found: {tasks_dir}", file=sys.stderr)
        sys.exit(1)

    total = 0
    passed = 0
    reports = []
    seen_families: set[TaskFamily] = set()
    cf_results = []

    for task_file in sorted(tasks_dir.rglob("task_*.json")):
        task = TaskRecord.model_validate_json(task_file.read_text(encoding="utf-8"))
        spec = DashboardSpec.model_validate_json((task_file.parent / "dashboard_spec.json").read_text(encoding="utf-8"))
        layout_file = task_file.parent / "layout.json"
        layout = LayoutRegistry.model_validate_json(layout_file.read_text(encoding="utf-8")) if layout_file.exists() else None

        report = validate_task(task, spec, layout)
        if args.counterfactuals and task.family not in seen_families:
            seen_families.add(task.family)
            cf_tmp = tasks_dir.parent / "_cf_tmp"
            cf_res = run_visual_counterfactual_check(spec, task, cf_tmp)
            report.gates.append(cf_res)
            report.passed = report.passed and cf_res.passed
            cf_results.append({"family": task.family.value, **cf_res.model_dump()})

        total += 1
        reports.append(report.model_dump())
        if report.passed:
            passed += 1
            print(f"  [PASS] {task.task_id}")
        else:
            print(f"  [FAIL] {task.task_id}")
            for g in report.gates:
                if not g.passed:
                    print(f"      FAIL: {g.gate_name} -- {g.details}")

    out_path = Path(args.out) if args.out else (tasks_dir.parent / "validation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "counterfactual_checks": cf_results,
        "reports": reports,
    }, indent=2), encoding="utf-8")

    print(f"\nValidation: {passed}/{total} passed (saved to {out_path})")
    if passed < total:
        sys.exit(1)


def _cmd_mutate_test(args: argparse.Namespace) -> None:
    from finsight_vtf.gates import run_verifier_mutation_suite
    from finsight_vtf.schema import TaskRecord

    tasks_dir = Path(args.tasks_dir)
    tasks = [TaskRecord.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(tasks_dir.rglob("task_*.json"))]
    if not tasks:
        print("No tasks found.", file=sys.stderr)
        sys.exit(1)

    res = run_verifier_mutation_suite(tasks)
    out_path = Path(args.out) if args.out else (tasks_dir.parent / "mutation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Mutation Testing: killed {res['killed_mutants']}/{res['total_mutants']} mutants (kill_rate={res['kill_rate']:.1%})")
    if res["survived_mutants"] > 0:
        sys.exit(1)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from finsight_vtf.evaluator import SIMULATED_PROFILES, aggregate_results, run_baseline, run_live, run_simulated
    from finsight_vtf.providers import available_live_providers
    from finsight_vtf.schema import TaskRecord

    tasks_dir = Path(args.tasks_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [TaskRecord.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(tasks_dir.rglob("task_*.json"))]
    if not tasks:
        print("No tasks found.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(tasks)} tasks from {tasks_dir}")
    all_predictions = []

    if args.mode in ("baseline", "all-offline"):
        baselines = ["oracle", "text_only", "ocr_only", "always_abstain"]
        for bl in baselines:
            print(f"  Running baseline: {bl} ...")
            for t in tasks:
                all_predictions.append(run_baseline(t, bl))

    if args.mode in ("simulated", "all-offline"):
        profiles = list(SIMULATED_PROFILES.keys()) if args.models == "all" else [m.strip() for m in args.models.split(",")]
        for profile in profiles:
            print(f"  Running simulated profile: {profile} ...")
            for t in tasks:
                all_predictions.append(run_simulated(t, profile))

    if args.mode == "live":
        avail = available_live_providers()
        if args.models == "all":
            print("Specify --models with '<provider>/<model_id>', e.g. 'openrouter/google/gemini-2.5-pro,openai/gpt-4.1'")
            print(f"Detected configured providers: {avail}")
            sys.exit(1)
        models = [m.strip() for m in args.models.split(",")]
        for m in models:
            print(f"  Running LIVE VLM: {m} ...")
            for t in tasks:
                all_predictions.append(run_live(t, m))

    preds_file = out_dir / "predictions.json"
    preds_file.write_text(json.dumps([p.model_dump() for p in all_predictions], indent=2, default=str), encoding="utf-8")

    summary = aggregate_results(all_predictions)
    summary_file = out_dir / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'='*64}")
    print(f"Evaluation Summary ({len(all_predictions)} predictions)")
    print(f"{'='*64}")
    for model_id, stats in summary.get("models", {}).items():
        print(f"  {model_id} [{stats['mode']}]: {stats['correct']}/{stats['total']} ({stats['accuracy']:.1%}, avg_score={stats['avg_score']:.3f})")
    print(f"\nResults saved to {out_dir}")


def _cmd_report(args: argparse.Namespace) -> None:
    from finsight_vtf.reporter import generate_reports

    tasks_dir = Path(args.tasks_dir)
    eval_dir = Path(args.eval_dir)
    out_reports = Path(args.out)

    root_guess = tasks_dir.parent
    artifacts = generate_reports(
        tasks_dir=tasks_dir,
        eval_summary_path=eval_dir / "summary.json",
        predictions_path=eval_dir / "predictions.json",
        validation_report_path=root_guess / "validation_report.json",
        mutation_report_path=root_guess / "mutation_report.json",
        out_reports_dir=out_reports,
    )
    for k, p in artifacts.items():
        print(f"  {k}: {p}")


def _cmd_run_all(args: argparse.Namespace) -> None:
    import shutil
    out_root = Path(args.out)
    tasks_dir = out_root / "tasks"
    eval_dir = out_root / "eval_results"
    rep_dir = out_root / "reports"

    # Clean stale outputs/tasks before fresh generation
    if tasks_dir.exists():
        shutil.rmtree(tasks_dir)

    _cmd_generate(argparse.Namespace(seeds=args.seeds, families=args.families, tiers=args.tiers, out=str(out_root)))
    _cmd_validate(argparse.Namespace(tasks_dir=str(tasks_dir), counterfactuals=True, out=str(out_root / "validation_report.json")))
    _cmd_mutate_test(argparse.Namespace(tasks_dir=str(tasks_dir), out=str(out_root / "mutation_report.json")))
    _cmd_evaluate(argparse.Namespace(tasks_dir=str(tasks_dir), mode=args.mode, models="all", out=str(eval_dir)))
    _cmd_report(argparse.Namespace(tasks_dir=str(tasks_dir), eval_dir=str(eval_dir), out=str(rep_dir)))
    cf_tmp = out_root / "_cf_tmp"
    if cf_tmp.exists():
        shutil.rmtree(cf_tmp)


if __name__ == "__main__":
    main()
