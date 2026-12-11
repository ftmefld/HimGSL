"""
Inductive HimGSL V2 — Multi-Dataset GPU Orchestrator
=====================================================
Sequentially runs Inductive HimGSL V2 across all datasets using configurations
defined in an external JSON config file (datasets_config.json).

Features:
  - Preserves exact dataset order from config, ensuring TOX21 runs strictly last.
  - Automatically loads pretrained GCNSA and HGNN checkpoints.
  - Reads dataset-specific hyperparameters (e.g. FreeSolv hd=32, SIDER depth=7).
  - Saves all hyperparameters and evaluation metrics into:
      1. <run_dir>/run_summary.json (per-run)
      2. experiments/inductive_himgsl_v2/all_himgsl_runs.json (master log)
      3. experiments/inductive_himgsl_v2/batch_summary_<timestamp>.json (batch log)
      4. experiments/inductive_himgsl_v2/himgsl_benchmark_report.md (readable Markdown table)
  - Isolated subprocess per dataset to guarantee 100% CUDA memory cleanup.

Usage Examples:
---------------
# 1. Run all datasets in config (Tox21 is last):
python experiments/inductive_himgsl_v2/run_all_datasets.py

# 2. Run specific datasets only:
python experiments/inductive_himgsl_v2/run_all_datasets.py --datasets bace clintox esol

# 3. Dry-run to preview configurations and commands without training:
python experiments/inductive_himgsl_v2/run_all_datasets.py --dry_run

# 4. Use custom config file:
python experiments/inductive_himgsl_v2/run_all_datasets.py --config my_custom_config.json
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
DEFAULT_CONFIG_PATH = os.path.join(CURRENT_DIR, "datasets_config.json")
TRAIN_SCRIPT = os.path.join(CURRENT_DIR, "train_fusion_v2.py")
MASTER_LOG_PATH = os.path.join(CURRENT_DIR, "all_himgsl_runs.json")
REPORT_MD_PATH = os.path.join(CURRENT_DIR, "himgsl_benchmark_report.md")


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_cmd_args(ds_name: str, ds_cfg: dict, out_dir: str) -> list:
    """Builds the CLI arguments list for train_fusion_v2.py."""
    cmd = [
        sys.executable, TRAIN_SCRIPT,
        "--dataset", ds_name,
        "--split_seed", str(ds_cfg.get("split_seed", 42)),
        "--train_seed", str(ds_cfg.get("train_seed", 42)),
        "--K", str(ds_cfg.get("K", 2)),
        "--batch_size", str(ds_cfg.get("batch_size", 32)),
        "--epochs_stage1", str(ds_cfg.get("epochs_stage1", 120)),
        "--epochs_stage2", str(ds_cfg.get("epochs_stage2", 40)),
        "--lr_stage1", str(ds_cfg.get("lr_stage1", 5e-4)),
        "--lr_stage2", str(ds_cfg.get("lr_stage2", 5e-6)),
        "--weight_decay", str(ds_cfg.get("weight_decay", 0.1)),
        "--gcnsa_hd", str(ds_cfg.get("gcnsa_hd", 512)),
        "--prep_mode", str(ds_cfg.get("prep_mode", "repaired")),
        "--fusion_mode", str(ds_cfg.get("fusion_mode", "legacy")),
        "--loss_fn", str(ds_cfg.get("loss_fn", "default")),
        "--es_patience_s1", str(ds_cfg.get("es_patience_s1", 20)),
        "--es_patience_s2", str(ds_cfg.get("es_patience_s2", 15)),
        "--output_dir", out_dir
    ]

    if ds_cfg.get("inter_gsl_propagation_depth") is not None:
        cmd.extend(["--inter_gsl_propagation_depth", str(ds_cfg["inter_gsl_propagation_depth"])])
    if ds_cfg.get("fusion_type") is not None:
        cmd.extend(["--fusion_type", str(ds_cfg["fusion_type"])])
    if ds_cfg.get("fusion_param_matched"):
        cmd.append("--fusion_param_matched")
    if ds_cfg.get("intra_encoder") is not None:
        cmd.extend(["--intra_encoder", str(ds_cfg["intra_encoder"])])
    if ds_cfg.get("dmpnn_readout") is not None:
        cmd.extend(["--dmpnn_readout", str(ds_cfg["dmpnn_readout"])])
    if ds_cfg.get("intra_scratch"):
        cmd.append("--intra_scratch")
    if ds_cfg.get("pretrained_intra"):
        cmd.extend(["--pretrained_intra", ds_cfg["pretrained_intra"]])
    if ds_cfg.get("hgnn_hidden") is not None:
        cmd.extend(["--hgnn_hidden", str(ds_cfg["hgnn_hidden"])])
    if ds_cfg.get("hgnn_depth") is not None:
        cmd.extend(["--hgnn_depth", str(ds_cfg["hgnn_depth"])])

    # Pretrained models
    if ds_cfg.get("pretrained_gcnsa"):
        gcnsa_path = os.path.join(PROJECT_ROOT, ds_cfg["pretrained_gcnsa"])
        cmd.extend(["--pretrained_gcnsa", gcnsa_path])
    if ds_cfg.get("pretrained_hgnn"):
        hgnn_path = os.path.join(PROJECT_ROOT, ds_cfg["pretrained_hgnn"])
        cmd.extend(["--pretrained_hgnn", hgnn_path])

    # Descriptor file (e.g. for BBBP)
    if ds_cfg.get("desc_file"):
        desc_path = os.path.join(PROJECT_ROOT, ds_cfg["desc_file"])
        if os.path.exists(desc_path):
            cmd.extend(["--desc_file", desc_path])

    return cmd


def update_markdown_report():
    """Generates an up-to-date markdown summary from all_himgsl_runs.json."""
    if not os.path.exists(MASTER_LOG_PATH):
        return

    try:
        with open(MASTER_LOG_PATH, "r", encoding="utf-8") as f:
            runs = json.load(f)
    except Exception:
        return

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Inductive HimGSL V2 — GPU Benchmark Master Results",
        f"\n**Last Updated:** {now_str}  ",
        f"**Total Completed Runs:** {len(runs)}  ",
        "\n---\n",
        "## Summary Results Table\n",
        "| Timestamp | Dataset | Task Type | Split | Seed | GCNSA HD | HGNN Hidden | Stage 1 Peak Val | Stage 2 Peak Val | Selected Val | Held-Out Test Metric | Status | Output Folder |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]

    for r in runs:
        ts = r.get("timestamp", "-")
        ds = r.get("dataset", "-").upper()
        tt = r.get("task_type", "classification")
        hparams = r.get("hyperparameters", {})
        m = r.get("metrics", {})

        sp = hparams.get("split_seed", "-")
        s = hparams.get("train_seed", "-")
        hd = hparams.get("gcnsa_hd", 512)
        hgnn_h = hparams.get("hgnn_hidden", "-")
        status = r.get("status", "COMPLETED")
        out_dir = os.path.basename(r.get("output_dir", "-"))

        if tt == "classification":
            s1_val = f"{m.get('stage1_best_val_auc', 0.0):.4f}"
            s2_val = f"{m.get('stage2_best_val_auc', 0.0):.4f}"
            sel_val = f"{m.get('final_val_auc', 0.0):.4f} (S{m.get('selected_stage', '-')})"
            test_res = f"**AUC: {m.get('final_test_auc', 0.0):.4f}** (F1: {m.get('final_test_f1', 0.0):.4f})"
        else:
            s1_val = f"{m.get('stage1_best_val_rmse', 0.0):.4f}"
            s2_val = f"{m.get('stage2_best_val_rmse', 0.0):.4f}"
            sel_val = f"{m.get('final_val_rmse', 0.0):.4f} (S{m.get('selected_stage', '-')})"
            test_res = f"**RMSE: {m.get('final_test_rmse', 0.0):.4f}** (R²: {m.get('final_test_r2', 0.0):.4f})"

        lines.append(
            f"| {ts} | **{ds}** | {tt} | {sp} | {s} | {hd} | {hgnn_h} | {s1_val} | {s2_val} | {sel_val} | {test_res} | {status} | `{out_dir}` |"
        )

    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[Master Markdown Report Updated] → {REPORT_MD_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Inductive HimGSL V2 Multi-Dataset GPU Orchestrator")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH,
                        help="Path to dataset configuration JSON file")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Subset of datasets to run (maintains config order, Tox21 stays last)")
    parser.add_argument("--exclude", nargs="+", default=[],
                        help="Datasets to exclude from execution")
    parser.add_argument("--runs_dir", type=str, default=os.path.join(CURRENT_DIR, "runs"),
                        help="Base output directory for runs")
    parser.add_argument("--intra_encoder", type=str, default=None,
                        choices=["hierarchical", "flat_dmpnn", "hierarchical_dmpnn"],
                        help="Override intra-molecular encoder variant for all datasets")
    parser.add_argument("--dmpnn_readout", type=str, default=None, choices=["attention", "mean"],
                        help="Override D-MPNN readout")
    parser.add_argument("--intra_scratch", action="store_true",
                        help="Train intra encoder from scratch")
    parser.add_argument("--fusion_type", type=str, default=None,
                        choices=["original", "bilinear_no_gate", "gate_no_bilinear"],
                        help="Override fusion ablation variant for all datasets")
    parser.add_argument("--fusion_param_matched", action="store_true",
                        help="Enable parameter matching for fusion ablations")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print execution plans and commands without running training")
    args = parser.parse_args()

    # Load Config
    cfg_data = load_config(args.config)
    configured_datasets = cfg_data.get("datasets", {})
    defined_order = cfg_data.get("order", list(configured_datasets.keys()))

    # Enforce TOX21 is at the very end
    if "tox21" in defined_order:
        defined_order = [d for d in defined_order if d != "tox21"] + ["tox21"]

    # Filter by user selection
    if args.datasets:
        selected_set = set(d.lower() for d in args.datasets)
        exec_order = [d for d in defined_order if d in selected_set and d in configured_datasets]
    else:
        exec_order = [d for d in defined_order if d in configured_datasets]

    # Exclude datasets if requested
    if args.exclude:
        exclude_set = set(d.lower() for d in args.exclude)
        exec_order = [d for d in exec_order if d not in exclude_set]

    total_tasks = len(exec_order)
    batch_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "=" * 80)
    print("INDUCTIVE HIMGSL V2 — MULTI-DATASET GPU ORCHESTRATOR")
    print(f"Config File: {args.config}")
    print(f"Total Datasets to Run: {total_tasks}")
    print(f"Execution Sequence (Tox21 is last): {exec_order}")
    print(f"Runs Base Directory: {args.runs_dir}")
    print("=" * 80 + "\n")

    if args.dry_run:
        print("[DRY-RUN MODE] Previewing scheduled commands:\n")
        for idx, ds in enumerate(exec_order, 1):
            ds_cfg = dict(configured_datasets[ds])
            if args.intra_encoder is not None:
                ds_cfg["intra_encoder"] = args.intra_encoder
            if args.dmpnn_readout is not None:
                ds_cfg["dmpnn_readout"] = args.dmpnn_readout
            if args.intra_scratch:
                ds_cfg["intra_scratch"] = True
            if args.fusion_type is not None:
                ds_cfg["fusion_type"] = args.fusion_type
            if args.fusion_param_matched:
                ds_cfg["fusion_param_matched"] = True
            intra = ds_cfg.get("intra_encoder", "hierarchical")
            intra_tag = f"_intra_{intra}" if intra != "hierarchical" else ""
            fus_type = ds_cfg.get("fusion_type", "original")
            fus_type_tag = f"_{fus_type}" if fus_type != "original" else ""
            pm_tag = "_pm" if ds_cfg.get("fusion_param_matched") else ""
            tag = f"{ds}{intra_tag}{fus_type_tag}{pm_tag}_sp{ds_cfg.get('split_seed', 42)}_s{ds_cfg.get('train_seed', 42)}_hd{ds_cfg.get('gcnsa_hd', 512)}"
            out_dir = os.path.join(args.runs_dir, tag)
            cmd = build_cmd_args(ds, ds_cfg, out_dir)
            print(f"[{idx}/{total_tasks}] {ds.upper()}:")
            print(f"  Command: {' '.join(cmd)}")
            print(f"  Output : {out_dir}\n")
        print("Dry run completed. No processes were executed.")
        return

    batch_results = []
    overall_start_time = time.time()

    for idx, ds in enumerate(exec_order, 1):
        ds_cfg = dict(configured_datasets[ds])
        if args.intra_encoder is not None:
            ds_cfg["intra_encoder"] = args.intra_encoder
        if args.dmpnn_readout is not None:
            ds_cfg["dmpnn_readout"] = args.dmpnn_readout
        if args.intra_scratch:
            ds_cfg["intra_scratch"] = True
        if args.fusion_type is not None:
            ds_cfg["fusion_type"] = args.fusion_type
        if args.fusion_param_matched:
            ds_cfg["fusion_param_matched"] = True
        sp = ds_cfg.get("split_seed", 42)
        s = ds_cfg.get("train_seed", 42)
        hd = ds_cfg.get("gcnsa_hd", 512)
        intra = ds_cfg.get("intra_encoder", "hierarchical")
        intra_tag = f"_intra_{intra}" if intra != "hierarchical" else ""
        fus_type = ds_cfg.get("fusion_type", "original")
        fus_type_tag = f"_{fus_type}" if fus_type != "original" else ""
        pm_tag = "_pm" if ds_cfg.get("fusion_param_matched") else ""
        tag = f"{ds}{intra_tag}{fus_type_tag}{pm_tag}_sp{sp}_s{s}_hd{hd}_{batch_timestamp}"
        out_dir = os.path.join(args.runs_dir, tag)

        print("\n" + "#" * 80)
        print(f"### [DATASET {idx}/{total_tasks}] STARTING: {ds.upper()} ({ds_cfg.get('task_type', 'classification').upper()})")
        print(f"### Tag: {tag}")
        print(f"### Pretrained GCNSA: {ds_cfg.get('pretrained_gcnsa', 'auto')}")
        print(f"### Pretrained HGNN : {ds_cfg.get('pretrained_hgnn', 'auto')}")
        print("#" * 80 + "\n")

        cmd = build_cmd_args(ds, ds_cfg, out_dir)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
        elapsed = time.time() - t0

        summary_file = os.path.join(out_dir, "run_summary.json")
        if proc.returncode == 0 and os.path.exists(summary_file):
            print(f"\n✓ [{idx}/{total_tasks}] {ds.upper()} completed successfully in {elapsed:.1f}s.")
            try:
                with open(summary_file, "r") as sf:
                    run_record = json.load(sf)
                batch_results.append(run_record)
            except Exception as e:
                print(f"Warning: could not read {summary_file}: {e}")
        else:
            print(f"\n✗ [{idx}/{total_tasks}] {ds.upper()} FAILED with return code {proc.returncode} after {elapsed:.1f}s.")
            failed_record = {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "dataset": ds,
                "status": f"FAILED (exit code {proc.returncode})",
                "hyperparameters": ds_cfg,
                "output_dir": out_dir,
                "metrics": {}
            }
            batch_results.append(failed_record)

        # Update Master Markdown Report incrementally
        update_markdown_report()

    overall_elapsed = time.time() - overall_start_time

    # Save Batch Summary JSON
    batch_json_path = os.path.join(CURRENT_DIR, f"batch_summary_{batch_timestamp}.json")
    with open(batch_json_path, "w", encoding="utf-8") as bf:
        json.dump({
            "batch_timestamp": batch_timestamp,
            "total_datasets": total_tasks,
            "overall_elapsed_seconds": overall_elapsed,
            "results": batch_results
        }, bf, indent=2)

    print("\n" + "=" * 80)
    print(f"ALL SCHEDULED RUNS COMPLETE in {overall_elapsed:.1f}s (~{overall_elapsed/60:.1f} min)")
    print(f"Batch JSON Summary saved → {batch_json_path}")
    print(f"Master Log JSON updated  → {MASTER_LOG_PATH}")
    print(f"Master Markdown Report   → {REPORT_MD_PATH}")
    print("=" * 80)

    # Launch display script to show the formatted results table
    show_script = os.path.join(CURRENT_DIR, "show_results.py")
    if os.path.exists(show_script):
        print("\nDisplaying latest results table:\n")
        subprocess.run([sys.executable, show_script, "--last", str(total_tasks)], cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
