#!/usr/bin/env python3
"""Read-only Server-1 V3 GuildJoin evidence bundle for GMCMC R5.46.x.

Run from Server 1 project root after process-v3.py and AE9 exports:
    python server1_guildjoin_v3_evidence.py
    python server1_guildjoin_v3_evidence.py --full-sequences
    python server1_guildjoin_v3_evidence.py --panel-archive process/2025/d2026R3.rar

No input data are modified. Outputs are small and suitable for uploading to ChatGPT.
"""
import argparse
import ast
import csv
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

FIVE = ("AchievementMake", "Levelup", "PVE", "FriendMake", "GuildJoin")
TNS_RX = re.compile(r"^\s*([\d,\s]+)\s*==>\s*([\d,\s]+)\s+#SUP:\s*(\d+)\s+#CONF:\s*([\d.eE+\-]+)", re.I)


def get_codes(script):
    tree=ast.parse(script.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="ACTION_ID" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("ACTION_ID not found in process-v3.py")


def hash_file(path):
    if not path or not path.is_file():return None
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def file_desc(path):
    if not path.exists():return {"exists":False,"path":str(path)}
    stat=path.stat()
    return {"exists":True,"path":str(path),"size":stat.st_size,"mtime":stat.st_mtime}


def read_csv_rows(path,limit=5000):
    if not path.is_file():return []
    with path.open("r",encoding="utf-8-sig",newline="") as handle:
        reader=csv.DictReader(handle)
        return [row for i,row in enumerate(reader) if i<limit]


def spmf_parse(path,codes):
    records=[]
    if not path.exists():return records
    inv={int(value):str(key) for key,value in codes.items()}
    with path.open("r",encoding="utf-8",errors="replace") as f:
        for n,line in enumerate(f,1):
            m=TNS_RX.search(line)
            if not m:continue
            ant,cons,sup,conf=m.groups()
            ant_codes=[int(v) for v in ant.replace(" ","").split(",") if v]
            con_codes=[int(v) for v in cons.replace(" ","").split(",") if v]
            records.append({"source_line":n,"antecedent_codes":ant_codes,"consequent_codes":con_codes,
                            "antecedent": ",".join(inv.get(v,f"[{v}]") for v in ant_codes),
                            "consequent":",".join(inv.get(v,f"[{v}]") for v in con_codes),
                            "support":int(sup),"confidence":float(conf)})
    return records


def scan_sequences(path,codes,maxrows):
    result={"rows":0,"guild_baseline":0,"pvp_baseline":0,"both_baseline":0,
            "misencoded_guild":0,"misencoded_pvp":0,"other_misaligned":0,"truncated":False}
    if not path.exists():return None
    csv.field_size_limit(min(2**31-1,10**9))
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        for n,row in enumerate(reader):
            if maxrows and n>=maxrows:
                result["truncated"]=True
                break
            acts=str(row.get("actions_str","")).split()
            code_tokens=str(row.get("actions_code_str","")).split()
            code_list=[int(v) for v in code_tokens if v not in ("-1","-2")]
            if len(acts)!=len(code_list):
                result["other_misaligned"]+=1
                continue
            has_g="GuildJoin" in acts
            has_p="PVP" in acts
            result["guild_baseline"]+=int(has_g)
            result["pvp_baseline"]+=int(has_p)
            result["both_baseline"]+=int(has_g and has_p)
            for act,code in zip(acts,code_list):
                if act=="GuildJoin" and code!=6:result["misencoded_guild"]+=1
                if act=="PVP" and code!=3:result["misencoded_pvp"]+=1
            result["rows"]+=1
    return result


def pca_variance_from_rule_counts(path):
    """Exact five-action PCA EVRs via streaming 5x5 covariance (no full RAM load)."""
    if not path.exists():
        return {"status":"missing", "path":str(path)}
    try:
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        return {"status":"missing_dependency", "reason":str(exc)}
    n = 0
    sums = np.zeros(5, dtype=np.float64)
    sum_squares = np.zeros((5,5),dtype=np.float64)
    try:
        for chunk in pd.read_csv(path, usecols=list(FIVE), chunksize=250000):
            x = chunk[list(FIVE)].fillna(0).to_numpy(dtype=float)
            sums += x.sum(axis=0)
            sum_squares += x.T @ x
            n += len(x)
        if n < 2:
            return {"status":"insufficient_rows", "n":n}
        mean = sums/n
        cov = sum_squares/n - np.outer(mean,mean)
        std = np.sqrt(np.maximum(np.diag(cov),0.0))
        if np.any(std <= 0):
            return {"status":"zero_variance", "n":n,"zero_columns":[FIVE[i] for i in np.where(std <= 0)[0]]}
        r = cov/np.outer(std,std)
        eig = np.linalg.eigvalsh(r)[::-1]
        eig = np.maximum(eig,0.0)
        ratios = (eig/eig.sum()).tolist()
        return {"status":"ok", "n_rows":n, "variables":list(FIVE),
                "explained_variance_ratios":ratios,
                "agentic_pc1":ratios[0],"communal_pc2":ratios[1],
                "cumulative_two":sum(ratios[:2])}
    except Exception as exc:
        return {"status":"error", "reason":f"{type(exc).__name__}: {exc}"}


def summarize_report(root,args):
    process=root/"process"/"2025"
    script=root/"process-v3.py"
    codes=get_codes(script)
    mapping_ok=(codes.get("GuildJoin")==6 and codes.get("PVP")==3 and len(set(codes.values()))==len(codes))
    seq=process/"seq_encode.csv"
    tns=process/"spmf_out"/"TNS_output.txt"
    rules=process/"rules.xlsx"
    summary=root/"output"/"2025"/"rules_summary.csv"
    loadings=process/"user_day_pca_loadings.csv"
    pca=process/"user_day_pca.csv"
    panel7=process/"d_7d.csv"
    level=process/"dwithLevel20q.csv"
    explicit=Path(args.panel_archive) if args.panel_archive else None
    archive=(root/explicit if explicit and not explicit.is_absolute() else explicit) if explicit else None
    if archive is None:
        archive=next((p for p in (root/"process/2025/d2026R3.rar",root/"process/2026/d2026R3.rar",root/"process/2025/d2026R3.zip",root/"output/2026/server2_manual_handoff/server2_root/process/2026/d2026R3.rar") if p.exists()),None)
    paths={"script":script,"seq_encode":seq,"TNS_output":tns,"rules_xlsx":rules,
           "rules_summary":summary,"user_day_pca":pca,"user_day_pca_loadings":loadings,
           "d_7d":panel7,"dwithLevel20q":level}
    if archive is not None:paths["panel_archive"]=archive
    meta={key:file_desc(val) for key,val in paths.items()}
    spmf=spmf_parse(tns,codes)
    guild=[r for r in spmf if r["consequent_codes"]==[6]]
    old_merged=[r for r in spmf if r["consequent_codes"]==[3]]
    raw_summary=read_csv_rows(summary,limit=300)
    guild_rows=[r for r in raw_summary if str(r.get("Main Action","")).strip()=="GuildJoin"]
    summary_sup=[]
    for r in guild_rows:
        try:summary_sup.append(float(r.get("Supp.","nan")))
        except Exception:pass
    # Read support of rules.xlsx only if installed: optional, not a dependency.
    parsed_rules=[]
    if rules.exists():
        try:
            from openpyxl import load_workbook
            wb=load_workbook(rules,read_only=True,data_only=True)
            ws=wb.active
            it=ws.iter_rows(values_only=True)
            headers=[str(v).casefold().strip() for v in next(it)]
            for item in it:
                d=dict(zip(headers,item))
                if str(d.get("consequent","")).strip()=="GuildJoin":
                    parsed_rules.append({"antecedent":str(d.get("antecedent")),"support":d.get("sup"),"confidence":d.get("conf")})
        except Exception as e:
            parsed_rules=[{"read_error":repr(e)}]
    scan=scan_sequences(seq,codes,0 if args.full_sequences else args.max_rows)
    time_issues=[]
    chain=["seq_encode","TNS_output","rules_xlsx","rules_summary","user_day_pca","d_7d","dwithLevel20q"]
    for parent,child in zip(chain,chain[1:]):
        x,y=meta[parent],meta[child]
        if x.get("exists") and y.get("exists") and x["mtime"]>y["mtime"]+1:
            time_issues.append(f"{child} was last modified before {parent}")
    if not guild:
        time_issues.append("TNS_output has no GuildJoin (code 6) consequent; check TNS minconf and Top-K")
    if any(r["support"]>31287 for r in guild):
        time_issues.append("GuildJoin code-6 TNS support exceeds known 31,287-sequence baseline")
    if any(v>31287 for v in summary_sup):
        time_issues.append("rules_summary has GuildJoin support larger than known baseline")
    if scan and (scan["misencoded_guild"] or scan["misencoded_pvp"] or scan["other_misaligned"]):
        time_issues.append("Actual seq_encode rows do not match GuildJoin=6 / PVP=3")
    if not mapping_ok:time_issues.append("process-v3 ACTION_ID is NOT unique or does not map GuildJoin to 6")
    ae9_meta = root/"process/2026/ae9_server1/ae9_rule_metadata_2011.csv"
    ae9_scores = root/"process/2026/ae9_server1/ae9_action_scores_2011.csv.gz"
    if tns.exists():
        for file in (ae9_meta, ae9_scores):
            if file.exists() and file.stat().st_mtime < tns.stat().st_mtime:
                time_issues.append(f"AE9 file {file.name} predates corrected TNS_output.txt; rebuild AE9")
    if archive is not None and archive.exists() and level.exists() and archive.stat().st_mtime < level.stat().st_mtime:
        time_issues.append("Server2 panel archive predates dwithLevel20q; rebuild the final 2011 panel")
    pcvariance = pca_variance_from_rule_counts(process/"user_day_rule_counts.csv") if args.compute_pca_variance else {"status":"not_requested"}
    manifest={"schema":"GMCMC_server1_guildjoin_v3_evidence_v1","generated_at_epoch":time.time(),
       "script_path":str(script),"action_id":codes,"action_mapping_ok":mapping_ok,
       "files":meta,"t_ns_rules_total":len(spmf),"tns_guild_rules":len(guild),"tns_code3_rules":len(old_merged),
       "tns_guild_top10":sorted(guild,key=lambda r:-r["support"])[:10],
       "guild_rules_xlsx_first10":parsed_rules[:10],"guild_summary":guild_rows,
       "sequence_scan":scan,"warning_flags":time_issues,
       "pca_loadings":read_csv_rows(loadings,limit=25),"pca_explained_variance":pcvariance,
       "panel_archive_sha256":hash_file(archive) if archive is not None else None,
       "ae9_metadata_sha256":hash_file(root/"process/2026/ae9_server1/ae9_rule_metadata_2011.csv"),
       "ae9_action_scores_sha256":hash_file(root/"process/2026/ae9_server1/ae9_action_scores_2011.csv.gz"),
    }
    return manifest,paths


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--full-sequences",action="store_true",help="Scan all 10.3M rows rather than the first N for encoding validity")
    ap.add_argument("--compute-pca-variance",action="store_true",help="Stream five corrected rule-score columns to compute exact explained-variance ratios")
    ap.add_argument("--max-rows",type=int,default=50000)
    ap.add_argument("--panel-archive",default=None)
    ap.add_argument("--out",default="output/2026/guildjoin_v3_evidence")
    args=ap.parse_args()
    root=Path(args.root).resolve()
    out=root/args.out
    out.mkdir(parents=True,exist_ok=True)
    manifest,inputs=summarize_report(root,args)
    (out/"guildjoin_v3_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    lines=["GMCMC SERVER 1 GUILDJOIN V3 EVIDENCE","GuildJoin=6 unique mapping: "+str(manifest["action_mapping_ok"]),
           "TNS total rules: "+str(manifest["t_ns_rules_total"]),
           "TNS rules with consequent GuildJoin (code 6): "+str(manifest["tns_guild_rules"]),
           "TNS rules with consequent PVP (code 3): "+str(manifest["tns_code3_rules"]),
           "Actual seq_encode scan: "+str(manifest["sequence_scan"]),
           "Panel archive SHA256: "+str(manifest["panel_archive_sha256"]),
           "AE9 metadata SHA256: "+str(manifest["ae9_metadata_sha256"]),
           "AE9 action scores SHA256: "+str(manifest["ae9_action_scores_sha256"]),
           "PCA explained variance: "+str(manifest["pca_explained_variance"]),
           "", "GuildJoin highest-support rules (corrected TNS input):"]
    for r in manifest["tns_guild_top10"]:
        lines.append(f"{r['antecedent']} ==> GuildJoin: support={r['support']}; confidence={r['confidence']:.6g}")
    lines += ["", "GuildJoin rows used by paper rules_summary.csv:"]
    for r in manifest["guild_summary"][:10]:
        lines.append(f"{r.get('No.')} {r.get('Antecedent')} ==> {r.get('Consequent')}: {r.get('Supp.')} / {r.get('Conf.')}")
    lines += ["", "PCA loadings (if output exists):"]
    for row in read_csv_rows(inputs["user_day_pca_loadings"],limit=20):
        lines.append(str(row))
    lines += ["", "Potential stale/missing concerns:"]
    lines += ["- "+v for v in manifest["warning_flags"]] or ["none detected"]
    text="\n".join(lines)+"\n"
    (out/"GUILDJOIN_V3_EVIDENCE.txt").write_text(text,encoding="utf-8")
    staged=out/"GUILDJOIN_V3_EVIDENCE.zip"
    with ZipFile(staged,"w",compression=ZIP_DEFLATED) as z:
        for f in (out/"GUILDJOIN_V3_EVIDENCE.txt",out/"guildjoin_v3_manifest.json"):
            z.write(f,arcname=f.name)
        for key in ("rules_summary","user_day_pca_loadings","TNS_output"):
            if inputs[key].exists():z.write(inputs[key],arcname=inputs[key].name)
    print(text)
    print("Evidence ZIP for upload:",staged)
    print("Copy manifest to Server 2: process/2026/guildjoin_v3_manifest.json")


if __name__=="__main__":
    main()
