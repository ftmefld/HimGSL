"""
Inductive HimGSL V2 — GPU Server Runner & Hyperparameter Manager
================================================================
This script makes it effortless to run Inductive HimGSL V2 on a GPU server.
Features:
  1. Automatic tagging per hyperparameter configuration (avoids overwriting past runs).
  2. Saves individual run_summary.json (hyperparameters + metrics) in each run directory.
  3. Appends all runs to a master log: experiments/inductive_himgsl_v2/all_himgsl_runs.json.
  4. Generates/updates a readable Markdown report (experiments/inductive_himgsl_v2/himgsl_benchmark_report.md).
  5. Supports both Single Run and multi-configuration Sweep on GPU.

Usage examples:
---------------
# 1. Single run on BACE:
python experiments/inductive_himgsl_v2/run_himgsl.py --dataset bace --split_seed 42 --seed 42

# 2. Single run on FreeSolv with custom learning rate and hidden dim:
python experiments/inductive_himgsl_v2/run_himgsl.py --dataset freesolv --split_seed 42 --seed 42 --gcnsa_hd 32 --lr_stage1 3e-5 --lr_stage2 5e-6

# 3. Run all datasets sequentially:
python experiments/inductive_himgsl_v2/run_himgsl.py --all_datasets --split_seed 42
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
TRAIN_SCRIPT = os.path.join(CURRENT_DIR, "train_fusion_v2.py")
MASTER_LOG_PATH = os.path.join(CURRENT_DIR, "all_himgsl_runs.json")
REPORT_MD_PATH = os.path.join(CURRENT_DIR, "himgsl_benchmark_report.md")

ALL_DATASETS = ["bace", "bbbp", "clintox", "sider", "esol", "freesolv", "lipop", "tox21"]


def build_tag(args_dict: dict) -> str:
    """Builds a human-readable tag based on key hyperparameters."""
    ds = args_dict.get("dataset", "unknown")
    sp = args_dict.get("split_seed", 88)
    s = args_dict.get("train_seed", 42)
    hd = args_dict.get("gcnsa_hd", 512)
    lr1 = f"{args_dict.get('lr_stage1', 5e-4):.0e}"
    lr2 = f"{args_dict.get('lr_stage2', 5e-6):.0e}"
    wd = f"{args_dict.get('weight_decay', 0.1)}"
    prep = args_dict.get("prep_mode", "repaired")
    fus = args_dict.get("fusion_mode", "legacy")
    fus_type = args_dict.get("fusion_type", "original")
    fus_type_tag = f"_{fus_type}" if fus_type != "original" else ""
    pm_tag = "_pm" if args_dict.get("fusion_param_matched") else ""
    depth = args_dict.get("inter_gsl_propagation_depth")
    depth_tag = f"_eqdepth{depth}" if depth is not None else ""
    intra = args_dict.get("intra_encoder", "hierarchical")
    intra_tag = f"_intra_{intra}" if intra != "hierarchical" else ""
    readout = args_dict.get("dmpnn_readout", "attention")
    readout_tag = f"_{readout}" if intra != "hierarchical" and readout != "attention" else ""
    scratch_tag = "_scratch" if args_dict.get("intra_scratch") else ""
    return f"{ds}{intra_tag}{readout_tag}{scratch_tag}{depth_tag}{fus_type_tag}{pm_tag}_sp{sp}_s{s}_hd{hd}_lr1_{lr1}_lr2_{lr2}_wd{wd}_{prep}_{fus}"


def update_markdown_report():
    """Generates a clean markdown table from all_himgsl_runs.json."""
    if not os.path.exists(MASTER_LOG_PATH):
        return

    try:
        with open(MASTER_LOG_PATH, "r") as f:
            runs = json.load(f)
    except Exception:
        return

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Inductive HimGSL V2 — GPU Benchmark Master Results",
        f"\n**Last Updated:** {now_str}  ",
        f"**Total Executed Runs:** {len(runs)}  ",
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
    print(f"[Master Report Updated] → {REPORT_MD_PATH}")


def execute_himgsl_run(cmd_args: list, out_dir: str) -> int:
    """Executes train_fusion_v2.py in a dedicated subprocess."""
    os.makedirs(out_dir, exist_ok=True)
    full_cmd = [sys.executable, TRAIN_SCRIPT] + cmd_args + ["--output_dir", out_dir]

    print("\n" + "=" * 75)
    print(f"RUNNING COMMAND: {' '.join(full_cmd)}")
    print(f"OUTPUT DIRECTORY: {out_dir}")
    print("=" * 75 + "\n")

    start_time = time.time()
    proc = subprocess.run(full_cmd, cwd=PROJECT_ROOT)
    elapsed = time.time() - start_time

    if proc.returncode == 0:
        print(f"\n✓ Run finished successfully in {elapsed:.1f}s.")
        update_markdown_report()
    else:
        print(f"\n✗ Run failed with exit code {proc.returncode} after {elapsed:.1f}s.")

    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description="Inductive HimGSL V2 GPU Runner & Hyperparameter Manager")
    parser.add_argument("--dataset", type=str, default="bace", choices=ALL_DATASETS,
                        help="Dataset name to train on")
    parser.add_argument("--all_datasets", action="store_true",
                        help="Sequentially run all supported datasets")
    parser.add_argument("--train_seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=None, help="Alias for train_seed")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--inter_gsl_propagation_depth", type=int, default=None, choices=[1, 2],
                        help="Propagation depth for both original and learned graph branches (1 or 2)")
    parser.add_argument("--intra_encoder", type=str, default="hierarchical",
                        choices=["hierarchical", "flat_dmpnn", "hierarchical_dmpnn"],
                        help="Intra-molecular graph encoder variant")
    parser.add_argument("--dmpnn_readout", type=str, default="attention", choices=["attention", "mean"],
                        help="Readout function for D-MPNN variants")
    parser.add_argument("--intra_scratch", action="store_true",
                        help="Train intra encoder from scratch without freezing in Stage 1")
    parser.add_argument("--pretrained_intra", type=str, default="",
                        help="Path to pretrained intra encoder checkpoint")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs_stage1", type=int, default=120)
    parser.add_argument("--epochs_stage2", type=int, default=40)
    parser.add_argument("--lr_stage1", type=float, default=5e-4)
    parser.add_argument("--lr_stage2", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--gcnsa_hd", type=int, default=512)
    parser.add_argument("--hgnn_hidden", type=int, default=None)
    parser.add_argument("--hgnn_depth", type=int, default=None)
    parser.add_argument("--prep_mode", type=str, default="repaired", choices=["legacy", "repaired"])
    parser.add_argument("--fusion_mode", type=str, default="legacy", choices=["legacy"])
    parser.add_argument("--fusion_type", type=str, default="original",
                        choices=["original", "bilinear_no_gate", "gate_no_bilinear"],
                        help="Fusion ablation variant")
    parser.add_argument("--fusion_param_matched", action="store_true",
                        help="Enable parameter matching for fusion ablations")
    parser.add_argument("--loss_fn", type=str, default="default", choices=["default", "focal", "smooth_l1", "mse"])
    parser.add_argument("--es_patience_s1", type=int, default=20)
    parser.add_argument("--es_patience_s2", type=int, default=15)
    parser.add_argument("--pretrained_gcnsa", type=str, default="")
    parser.add_argument("--pretrained_hgnn", type=str, default="")
    parser.add_argument("--desc_file", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="", help="Custom output directory")
    parser.add_argument("--runs_base", type=str, default=os.path.join(CURRENT_DIR, "runs"),
                        help="Base folder for automatic tagged runs")

    args = parser.parse_args()
    if args.seed is not None:
        args.train_seed = args.seed

    datasets_to_run = ALL_DATASETS if args.all_datasets else [args.dataset]

    for ds in datasets_to_run:
        cur_args = dict(vars(args))
        cur_args["dataset"] = ds

        # Build forward args list
        cmd_args = [
            "--dataset", ds,
            "--train_seed", str(cur_args["train_seed"]),
            "--split_seed", str(cur_args["split_seed"]),
            "--K", str(cur_args["K"]),
            "--batch_size", str(cur_args["batch_size"]),
            "--epochs_stage1", str(cur_args["epochs_stage1"]),
            "--epochs_stage2", str(cur_args["epochs_stage2"]),
            "--lr_stage1", str(cur_args["lr_stage1"]),
            "--lr_stage2", str(cur_args["lr_stage2"]),
            "--weight_decay", str(cur_args["weight_decay"]),
            "--gcnsa_hd", str(cur_args["gcnsa_hd"]),
            "--prep_mode", cur_args["prep_mode"],
            "--fusion_mode", cur_args["fusion_mode"],
            "--fusion_type", cur_args["fusion_type"],
            "--loss_fn", cur_args["loss_fn"],
            "--es_patience_s1", str(cur_args["es_patience_s1"]),
            "--es_patience_s2", str(cur_args["es_patience_s2"]),
        ]

        if cur_args.get("inter_gsl_propagation_depth") is not None:
            cmd_args.extend(["--inter_gsl_propagation_depth", str(cur_args["inter_gsl_propagation_depth"])])
        if cur_args.get("intra_encoder") is not None:
            cmd_args.extend(["--intra_encoder", str(cur_args["intra_encoder"])])
        if cur_args.get("dmpnn_readout") is not None:
            cmd_args.extend(["--dmpnn_readout", str(cur_args["dmpnn_readout"])])
        if cur_args.get("intra_scratch"):
            cmd_args.append("--intra_scratch")
        if cur_args.get("fusion_param_matched"):
            cmd_args.append("--fusion_param_matched")
        if cur_args.get("pretrained_intra"):
            cmd_args.extend(["--pretrained_intra", cur_args["pretrained_intra"]])
        if cur_args["hgnn_hidden"] is not None:
            cmd_args.extend(["--hgnn_hidden", str(cur_args["hgnn_hidden"])])
        if cur_args["hgnn_depth"] is not None:
            cmd_args.extend(["--hgnn_depth", str(cur_args["hgnn_depth"])])
        if cur_args["pretrained_gcnsa"]:
            cmd_args.extend(["--pretrained_gcnsa", cur_args["pretrained_gcnsa"]])
        if cur_args["pretrained_hgnn"]:
            cmd_args.extend(["--pretrained_hgnn", cur_args["pretrained_hgnn"]])
        if cur_args["desc_file"]:
            cmd_args.extend(["--desc_file", cur_args["desc_file"]])

        if args.output_dir:
            out_dir = args.output_dir if len(datasets_to_run) == 1 else os.path.join(args.output_dir, ds)
        else:
            tag = build_tag(cur_args)
            out_dir = os.path.join(args.runs_base, tag)

        ret = execute_himgsl_run(cmd_args, out_dir)
        if ret != 0 and len(datasets_to_run) > 1:
            print(f"Warning: Dataset {ds} exited with non-zero code {ret}. Continuing to next dataset.")

    print("\nAll requested Inductive HimGSL runs have concluded.")


if __name__ == "__main__":
    main()
