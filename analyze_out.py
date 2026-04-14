#!/usr/bin/env python3
"""
Mem0 on MemoryAgentBench -- Scoring & Analysis Script

Scoring:
  - Accurate_Retrieval / Conflict_Resolution: token-level F1 + EM (SQuAD-style)
  - Test_Time_Learning: set-level F1 on numeric IDs
  - Long_Range_Understanding: keypoint recall (if keypoints exist in metadata)
Outputs:
  - Console summary table
  - results/mem0_summary.csv
  - results/mem0_detail.csv
  - results/mem0_analysis.json
"""

import json
import re
import glob
import os
import string
import math
from collections import defaultdict, Counter
import pandas as pd

import argparse
import sys
import copy
sys.path.append(os.path.join(os.path.dirname(__file__), "MemoryAgentBench"))
from utils.eval_other_utils import post_process, parse_output

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", default="out/mem0", help="Directory containing result JSON files")
parser.add_argument("--output_dir", default="analysis", help="Directory to save analysis outputs")
parser.add_argument("--prefix", default="mem0", help="Prefix for file matching and naming (e.g. mem0, mem0g, memOS)")
args = parser.parse_args()

# ---- Path config ----
RESULTS_DIR = args.results_dir
OUTPUT_DIR  = args.output_dir
PREFIX      = args.prefix

DATASET_MAP = {
    "acc_ret":    "Accurate_Retrieval",
    "conflict":   "Conflict_Resolution",
    "ttl":        "Test_Time_Learning",
    "long_range": "Long_Range_Understanding",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---- Score one QA ----
def score_qa(ds_key, pred, refs, metadata=None, inst_id=None):
    if isinstance(refs, str):
        refs = [refs]
    
    # Generate sub_dataset name based on the dataset mapping and logic
    if ds_key == "acc_ret":
        if inst_id is not None and 2 <= inst_id <= 16:
            sub_dataset = "eventqa"
        elif inst_id is not None and 17 <= inst_id <= 21:
            sub_dataset = "ruler_niah"
        else:
            sub_dataset = "normal"
    elif ds_key == "long_range":
        if inst_id is not None and inst_id >= 100:
            sub_dataset = "longmemeval_choice_eng"
        else:
            sub_dataset = "infbench_sum"
    elif ds_key == "ttl":
        sub_dataset = "icl"
    elif ds_key == "conflict":
        sub_dataset = "conflict_normal"
    else:
        sub_dataset = "normal"
        
    dataset_config = {"sub_dataset": sub_dataset, "debug": False}
    
    # FIX: _process_choice_eng_dataset will access answer[1], so pad single-element refs
    if sub_dataset == "longmemeval_choice_eng" and len(refs) == 1:
        refs = [refs[0], refs[0]]
        
    output = {"output": pred}
    metrics = {}
    
    try:
        calc_metrics, _ = post_process(output, refs, dataset_config)
        metrics.update(calc_metrics)
    except Exception as e:
        print(f"Error evaluating {ds_key} instance {inst_id}: {e}")
        
    # Return mapped metrics that the rest of the script expects
    f1 = metrics.get('f1', 0)
    em = 1.0 if metrics.get('exact_match', False) else 0.0
    kp_recall = metrics.get('eventqa_recall', metrics.get('ruler_recall', float("nan")))
    
    # For long_range summary, there are no text metrics normally
    # if ds_key == "long_range" and inst_id is not None and inst_id < 100:
    #     f1 = float("nan")
    #     em = float("nan")
    #     kp_recall = float("nan")
        
    return {"f1": f1, "em": em, "kp_recall": kp_recall}

# ---- Load ground-truth from json ----
def load_gt(ds_key):
    name = DATASET_MAP[ds_key]
    sample_dir = os.path.join(os.path.dirname(__file__), "MemoryAgentBench", "preview_samples", name)
    records = []
    for fpath in glob.glob(os.path.join(sample_dir, "instance_*.json")):
        idx_str = os.path.basename(fpath).replace("instance_", "").replace(".json", "")
        if idx_str.isdigit():
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["_idx"] = int(idx_str)
                records.append(data)
    
    if not records:
        return pd.DataFrame()
        
    records.sort(key=lambda x: x["_idx"])
    df = pd.DataFrame(records)
    df.set_index("_idx", inplace=True)
    return df


# ---- Load result JSON files ----
def load_results():
    """
    Returns: {ds_key: {round_str: {instance_idx: [qa_dict, ...]}}}
    """
    data = defaultdict(lambda: defaultdict(dict))
    for fpath in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        fname = os.path.basename(fpath)
        m = re.match(rf"{PREFIX}_(.*?)(?:_results)?_(\d+)(?:_.+)?\.json$", fname)
        if not m:
            continue
            
        raw_key   = m.group(1).lower()
        inst_idx  = int(m.group(2))
        
        # map to standard keys
        if "acc" in raw_key: ds_key = "acc_ret"
        elif "long" in raw_key: ds_key = "long_range"
        elif "conflict" in raw_key: ds_key = "conflict"
        elif "time" in raw_key or "ttl" in raw_key: ds_key = "ttl"
        else: ds_key = raw_key

        with open(fpath, "r", encoding="utf-8") as f:
            obj = json.load(f)

        results = obj.get("results", {})
        for r_key, qa_list in results.items():
            # r_key might be "R1", "R2", "R3" -- use it directly
            data[ds_key][r_key][inst_idx] = qa_list

    return data


def check_special_cases(qa):
    err_flag = False
    insuff_flag = False
    
    if "error" in qa:
        err_flag = True
        
    ans_str = str(qa.get("answer", "")).lower()
    
    # Catch explicit LLM HTTP/OS errors embedded in answer
    if "error code: 429" in ans_str or "connection reset by peer" in ans_str.lower():
        err_flag = True
        
    if not err_flag:
        insuff_keywords = [
            "no information available", "no relevant information found", 
            "no relevant information", "insufficient evidence", "i don't know", 
            "cannot be determined from the provided evidence", "not mentioned", 
            "unknown", "the context information is insufficient", 
            "上下文信息不足", "信息不足", "无法回答"
        ]
        # Exact match or substring match for short phrases
        if any(kw in ans_str for kw in insuff_keywords):
            insuff_flag = True
            
    return err_flag, insuff_flag

# ---- Main ----
def analyze():
    result_data = load_results()
    all_records = []
    special_instances = []

    for ds_key in ["acc_ret", "long_range", "conflict", "ttl"]:
        gt_df = load_gt(ds_key)
        round_data = result_data.get(ds_key, {})

        for round_str in sorted(round_data.keys()):
            idx_map = round_data[round_str]
            for inst_idx in sorted(idx_map.keys()):
                qa_list = idx_map[inst_idx]
                if inst_idx not in gt_df.index:
                    continue
                row          = gt_df.loc[inst_idx]
                gt_answers   = list(row["answers"])
                metadata     = row["metadata"] if "metadata" in row.index else {}

                inst_errors = 0
                inst_insuff = 0
                total_qa = len(qa_list)

                for qi, qa in enumerate(qa_list):
                    refs = gt_answers[qi] if qi < len(gt_answers) else []
                    
                    err_f, ins_f = check_special_cases(qa)
                    if err_f:
                        inst_errors += 1
                        ans_val = qa.get("error", qa.get("answer", ""))
                    elif ins_f:
                        inst_insuff += 1
                        ans_val = qa.get("answer", "")
                    else:
                        ans_val = qa.get("answer", "")
                        
                    scores = score_qa(ds_key, ans_val, refs, metadata, inst_id=inst_idx)

                    all_records.append({
                        "dataset":      ds_key,
                        "round":        round_str,
                        "instance_idx": inst_idx,
                        "q_idx":        qi,
                        "question":     qa.get("question", ""),
                        "pred_answer":  str(ans_val),
                        "is_error":     err_f,
                        "is_insuff":    ins_f,
                        "steps":        qa.get("steps", 1),
                        "tokens":       qa.get("tokens", 0),
                        "latency_s":    qa.get("latency_s", float("nan")),
                        "replan":       qa.get("replan", 0),
                        "f1":           scores["f1"],
                        "em":           scores["em"],
                        "kp_recall":    scores["kp_recall"],
                    })

                if total_qa > 0:
                    abnormal_ratio = (inst_errors + inst_insuff) / total_qa
                    if abnormal_ratio > 0.3:
                        special_instances.append({
                            "dataset": ds_key,
                            "round": round_str,
                            "instance_idx": inst_idx,
                            "fail_ratio": abnormal_ratio,
                            "error_count": inst_errors,
                            "insuff_count": inst_insuff,
                            "total_qa": total_qa
                        })

    df = pd.DataFrame(all_records)
    if df.empty:
        print(f"No results found for {PREFIX} in {RESULTS_DIR}")
        return

    def fmt(v):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return "  N/A "
        return f"{v:.4f}"

    # ---- Per dataset x round summary ----
    print("=" * 100)
    print(f"{'Dataset':<20} {'Round':<6} {'N_qa':>6}  {'F1':>7}  {'EM':>7}  "
          f"{'KP_Rcl':>8}  {'Steps':>6}  {'Replan':>7}  {'Tokens':>10}  {'Lat(s)':>8}")
    print("-" * 100)

    summary_rows = []
    for (ds, rnd), g in df.groupby(["dataset", "round"]):
        n        = len(g)
        f1_m     = g["f1"].dropna().mean()        if g["f1"].notna().any()        else float("nan")
        em_m     = g["em"].dropna().mean()        if g["em"].notna().any()        else float("nan")
        kp_m     = g["kp_recall"].dropna().mean() if g["kp_recall"].notna().any() else float("nan")
        steps_m  = g["steps"].mean()
        replan_m = g["replan"].mean()
        tokens_m = g["tokens"].mean()
        lat_m    = g["latency_s"].dropna().mean() if g["latency_s"].notna().any() else float("nan")

        summary_rows.append({"dataset": ds, "round": rnd, "n_qa": n,
                              "f1": f1_m, "em": em_m, "kp_recall": kp_m,
                              "avg_steps": steps_m, "avg_replan": replan_m,
                              "avg_tokens": tokens_m, "avg_latency_s": lat_m})

        print(f"{ds:<20} {rnd:<6} {n:>6}  {fmt(f1_m):>7}  {fmt(em_m):>7}  "
              f"{fmt(kp_m):>8}  {steps_m:>6.2f}  {replan_m:>7.4f}  "
              f"{tokens_m:>10.1f}  {fmt(lat_m):>8}")

    # ---- Global (all rounds) ----
    print()
    print("[Global summary -- all rounds combined]")
    print(f"{'Dataset':<20} {'N_qa':>6}  {'F1':>7}  {'EM':>7}  "
          f"{'KP_Rcl':>8}  {'Steps':>6}  {'Replan':>7}  {'Tokens':>10}  {'Lat(s)':>8}")
    print("-" * 100)

    global_rows = []
    for ds, g in df.groupby("dataset"):
        n        = len(g)
        f1_m     = g["f1"].dropna().mean()        if g["f1"].notna().any()        else float("nan")
        em_m     = g["em"].dropna().mean()        if g["em"].notna().any()        else float("nan")
        kp_m     = g["kp_recall"].dropna().mean() if g["kp_recall"].notna().any() else float("nan")
        steps_m  = g["steps"].mean()
        replan_m = g["replan"].mean()
        tokens_m = g["tokens"].mean()
        lat_m    = g["latency_s"].dropna().mean() if g["latency_s"].notna().any() else float("nan")
        global_rows.append({"dataset": ds, "round": "ALL", "n_qa": n,
                             "f1": f1_m, "em": em_m, "kp_recall": kp_m,
                             "avg_steps": steps_m, "avg_replan": replan_m,
                             "avg_tokens": tokens_m, "avg_latency_s": lat_m})
        print(f"{ds:<20} {n:>6}  {fmt(f1_m):>7}  {fmt(em_m):>7}  "
              f"{fmt(kp_m):>8}  {steps_m:>6.2f}  {replan_m:>7.4f}  "
              f"{tokens_m:>10.1f}  {fmt(lat_m):>8}")

    # ---- Token growth across rounds ----
    print()
    print("[Token consumption across rounds]")
    print(f"{'Dataset':<20}  {'R1_avg':>12}  {'R2_avg':>12}  {'R3_avg':>12}  {'R1->R3 growth':>14}")
    print("-" * 80)
    token_rows = []
    for ds, g in df.groupby("dataset"):
        r1 = g[g["round"] == "R1"]["tokens"].mean()
        r2 = g[g["round"] == "R2"]["tokens"].mean()
        r3 = g[g["round"] == "R3"]["tokens"].mean()
        growth = (r3 / r1 - 1.0) * 100 if r1 > 0 else float("nan")
        print(f"{ds:<20}  {r1:>12.1f}  {r2:>12.1f}  {r3:>12.1f}  {growth:>13.1f}%")
        token_rows.append({"dataset": ds, "r1_avg_tokens": r1, "r2_avg_tokens": r2,
                           "r3_avg_tokens": r3, "r1_to_r3_growth_pct": growth})

    print("=" * 100)

    # ---- Save outputs ----
    all_summary = summary_rows + global_rows
    summary_df  = pd.DataFrame(all_summary)

    detail_path  = os.path.join(OUTPUT_DIR, f"{PREFIX}_detail.csv")
    summary_path = os.path.join(OUTPUT_DIR, f"{PREFIX}_summary.csv")
    json_path    = os.path.join(OUTPUT_DIR, f"{PREFIX}_analysis.json")
    special_path = os.path.join(OUTPUT_DIR, f"{PREFIX}_special_cases.csv")

    df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    if special_instances:
        pd.DataFrame(special_instances).to_csv(special_path, index=False)

    def nan_safe(v):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v

    output_json = {
        "summary_by_dataset_round": [{k: nan_safe(v) for k, v in r.items()} for r in all_summary],
        "token_growth": [{k: nan_safe(v) for k, v in r.items()} for r in token_rows],
        "special_cases_list": special_instances
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)

    print(f"\nSaved:")
    print(f"  {detail_path}   ({len(df)} records)")
    print(f"  {summary_path}")
    print(f"  {special_path}  ({len(special_instances)} abnormal instances)")
    print(f"  {json_path}")


if __name__ == "__main__":
    analyze()