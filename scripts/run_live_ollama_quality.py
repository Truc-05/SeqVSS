"""Measure paired end-to-end verification latency on two local Ollama checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
from scipy.optimize import linprog

from run_targeted_context_pilot import MAST_SCHEMA


MODELS = ("qwen2.5:3b", "llama3.2:3b")
CONTEXT = 2048
FAMILIES = ("GSM8K", "MBPP")
MENUS = (
    ((0,1),1,False), ((1,0),1,False), ((0,1),2,False),
    ((1,0),2,False), ((0,),1,False), ((1,),1,False),
)
POLICIES = ("eager_or", "reference", "best_fixed", "quality_mixture")
VERDICT = (
    "Your entire reply must be exactly one line, and that line must be either\n"
    "VERDICT: FAILURE\nor\nVERDICT: NO_FAILURE\n"
    "Do not explain. Do not restate the question. Do not write anything before or after that line."
)
SYSTEM = {
    "GSM8K": (
        "You are checking whether a proposed step-by-step solution to a grade-school math word problem "
        "reaches the correct final answer.\n\nYou will be given a question and a single proposed solution "
        "with its final answer.\n\nDecide one thing only: Is the proposed solution incorrect, that is, "
        "does it reach a wrong final answer to the question.\n\nWork the problem yourself if needed. "
        "Judge only the correctness of the final answer, not the style or wording of the solution.\n\n"
    ) + VERDICT,
    "MBPP": (
        "You are checking whether a proposed Python function correctly solves a described programming task.\n\n"
        "You will be given a task description and a single proposed solution (one Python function).\n\n"
        "Decide one thing only: Is the proposed solution incorrect, that is, would it fail to correctly "
        "implement the described task on valid inputs (a bug, wrong logic, wrong return value, a crash, "
        "or a wrong edge case).\n\nReason about the code yourself if needed: trace it on plausible inputs. "
        "Judge only functional correctness, not style, naming, or efficiency.\n\n"
    ) + VERDICT,
}


def hash_text(text):
    return sha256(text.encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def eligible_cohorts(root, excluded_ids=(), solution_dir=None):
    cohorts = {}
    solution_dir = solution_dir or root/"processed"
    for dataset, index, q, a, heading, answer in [
        ("gsm8k", "idx", "question", "solution", "Question", "Proposed solution"),
        ("mbpp", "task_id", "text", "code", "Task", "Proposed Python solution"),
    ]:
        family = dataset.upper()
        archived = (root/"raw_cascade_runs"/f"{dataset}__{dataset}__ctx_truncate").glob("*.jsonl")
        seen = {r["item_id"].rsplit("#",1)[0] for path in archived for r in read_rows(path)}
        seen.update(excluded_ids)
        cache = read_rows(solution_dir/f"{dataset}_solutions.jsonl")

        def identity(row):
            return f"{family}#{row['split']}_{row[index]}"

        def signature(row):
            return hash_text(" ".join(row[q].split()))

        candidates = {0: [], 1: []}
        reference_cache = root / "processed" / f"{dataset}_solutions.jsonl"
        archived_questions = read_rows(reference_cache) if reference_cache != solution_dir/f"{dataset}_solutions.jsonl" else cache
        normalized = {signature(r) for r in (*archived_questions, *cache) if identity(r) in seen}
        for r in cache:
            key = identity(r)
            if not r.get("parsed") or not r.get(a) or key in seen:
                continue
            fingerprint = signature(r)
            if fingerprint in normalized:
                continue
            normalized.add(fingerprint)
            prompt = f"{heading}:\n{r[q].strip()}\n\n{answer}:\n{r[a].strip()}"
            candidates[int(r["is_error"])].append((key,prompt))
        cohorts[family] = candidates
    return cohorts


def cohort(cohorts, n_calibration, n_heldout):
    selected = {}
    for family,candidates in cohorts.items():
        for y in (0,1):
            size = n_calibration+n_heldout
            rows = sorted(candidates[y],key=lambda v:hash_text(f"cmv-live-v1:{v[0]}"))[:size]
            if len(rows) != size:
                raise ValueError(f"{family} has only {len(rows)} eligible unduplicated items for label {y}")
            for j,(key,prompt) in enumerate(rows):
                selected[key] = {"family":family, "label":y, "prompt":prompt,
                                 "split":"calibration" if j<n_calibration else "heldout"}
    return selected


def request(url, endpoint, body=None):
    req = Request(url+endpoint, json.dumps(body).encode() if body is not None else None,
                  headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=120) as response:
        return json.load(response)


def verify(url, model, system, prompt, seed):
    response = request(url,"/api/chat",{
        "model":model, "stream":False, "keep_alive":"30m", "format":MAST_SCHEMA,
        "messages":[{"role":"system","content":system},{"role":"user","content":prompt}],
        "options":{"temperature":.7,"seed":seed,"num_ctx":CONTEXT,"num_predict":200},
    })
    try:
        verdict=json.loads(response["message"]["content"]).get("verdict")
    except (ValueError,AttributeError):
        verdict=None
    return {"model":model,"reject":int(verdict=="FAILURE") if verdict in ("FAILURE","NO_FAILURE") else None,
            "prompt_evaluated_tokens":response.get("prompt_eval_count"),
            "completion_tokens":response.get("eval_count"),"load_seconds":response["load_duration"]/1e9,
            "server_seconds":response["total_duration"]/1e9}


def run_panel(url, item, seed, panel, last, key):
    order, threshold, eager = panel
    observed=[]
    for i in order:
        call = verify(url,MODELS[i],SYSTEM[item["family"]],item["prompt"],seed)
        call["immediately_reused_item"] = last.get(i)==key
        last[i]=key
        observed.append(call)
        accepts=sum(v["reject"]==0 for v in observed)
        rejects=sum(v["reject"]==1 for v in observed)
        if not eager and (rejects>=threshold or accepts>len(order)-threshold):
            break
    decision = int(rejects>=threshold) if rejects>=threshold or accepts>len(order)-threshold else None
    return decision,observed


def calibrate(url, item, seed, key, last):
    replies=[]
    for i,model in enumerate(MODELS):
        start=perf_counter()
        row=verify(url,model,SYSTEM[item["family"]],item["prompt"],seed)
        row["wall_seconds"]=perf_counter()-start
        last[i]=key
        replies.append(row)
    if any(r["reject"] is None for r in replies):
        raise ValueError(f"Non-binary verdict during calibration for {key}")
    return replies


def choose(calibration):
    y = np.array([row["label"] for row in calibration])
    x = np.array([[c["reject"] for c in row["calls"]] for row in calibration])
    t = np.array([[c["wall_seconds"] for c in row["calls"]] for row in calibration])
    verdicts, estimates = [], []
    for order,k,_ in MENUS:
        votes=x[:,order]
        if len(order)==1:
            run_time=t[:,order[0]]
        else:
            has_to_continue = votes[:,0] == (0 if k==1 else 1)
            run_time=t[:,order[0]]+has_to_continue*t[:,order[1]]
        verdicts.append(votes.sum(axis=1)>=k)
        estimates.append(run_time.mean())
    d=np.column_stack(verdicts)
    price=np.array(estimates)
    c=d[y==1].mean(axis=0)
    f=d[y==0].mean(axis=0)
    ref=min((0,1),key=price.__getitem__)
    feasible=(c>=c[ref]-1e-10)&(f<=f[ref]+1e-10)
    best=min(np.flatnonzero(feasible),key=price.__getitem__)
    mix=linprog(price,A_ub=np.stack([-c,f]),b_ub=[-c[ref],f[ref]],
                A_eq=np.ones((1,len(MENUS))),b_eq=[1],bounds=(0,1),method="highs")
    if not mix.success:
        raise RuntimeError(mix.message)
    if c @ mix.x < c[ref]-1e-8 or f @ mix.x > f[ref]+1e-8:
        raise ArithmeticError("Infeasible calibration mixture")
    return {"reference":ref,"best_fixed":int(best),"mixture":mix.x.tolist(),
            "calibration_catch":c.tolist(),"calibration_false_alarm":f.tolist(),
            "calibration_seconds":price.tolist()}


def panel_for(name, key, plan):
    if name=="eager_or":
        order,threshold,_=MENUS[plan["reference"]]
        return order,threshold,True
    if name=="quality_mixture":
        draw=int(hash_text("cmv-live-mixture:"+key)[:12],16)/(16**12)
        return MENUS[min(len(MENUS)-1,int(np.searchsorted(np.cumsum(plan["mixture"]),draw,side="right")))]
    return MENUS[plan[name]]


def compare_panel_paths(rows, plans):
    """Check whether allocation changed the configured or executed fixed panel."""
    policies = ("best_fixed", "quality_mixture")
    matched = {}
    for row in rows:
        if row["split"] == "heldout" and row["policy"] in policies:
            matched.setdefault(row["id"], {})[row["policy"]] = row
    report = {}
    for family in FAMILIES:
        plan = plans[family]
        fixed_order, fixed_threshold, _ = MENUS[plan["best_fixed"]]
        stats = dict(
            items=0, identical_configurations=0, identical_call_models=0,
            identical_call_verdicts=0, identical_terminal_verdicts=0,
            fixed_panel=[MODELS[i] for i in fixed_order], fixed_threshold=fixed_threshold,
        )
        for item, pair in matched.items():
            fixed, mixture = (pair[name] for name in policies)
            if fixed["family"] != family:
                continue
            if mixture["family"] != family or fixed["label"] != mixture["label"]:
                raise ValueError(f"Mismatched policy pair for {item}")
            stats["items"] += 1
            stats["identical_configurations"] += int(panel_for(policies[0],item,plan) == panel_for(policies[1],item,plan))
            models = [[call["model"] for call in row["calls"]] for row in (fixed,mixture)]
            verdicts = [[(call["model"],call["reject"]) for call in row["calls"]] for row in (fixed,mixture)]
            stats["identical_call_models"] += int(models[0] == models[1])
            stats["identical_call_verdicts"] += int(verdicts[0] == verdicts[1])
            stats["identical_terminal_verdicts"] += int(fixed["reject"] == mixture["reject"])
        report[family] = stats
    return report


def assess(rows, replicates=5000):
    by_id={}
    for r in rows:
        if r["split"]=="heldout":
            by_id.setdefault(r["id"],{})[r["policy"]]=r
    if any(set(v)!=set(POLICIES) for v in by_id.values()):
        raise ValueError("Held-out policies must be paired on every item")
    rng=np.random.default_rng(20261214)
    family_results, simulated, skipped_profiles = {},[],[]
    metrics=("end_to_end_seconds","calls","catch","false_alarm")
    for family in FAMILIES:
        group=[r for r in by_id.values() if r["reference"]["family"]==family]
        valid=[r for r in group if all(a["reject"] is not None for a in r.values())]
        y=np.asarray([r["reference"]["label"] for r in valid])
        predictions=np.array([[r[p]["reject"] for p in POLICIES] for r in valid])
        time=np.array([[r[p]["wall_seconds"] for p in POLICIES] for r in valid])
        calls=np.array([[len(r[p]["calls"]) for p in POLICIES] for r in valid])
        # Paired resampling within error and clean strata, followed by equal family weighting.
        strata=[np.flatnonzero(y==k) for k in (0,1)]
        if any(len(s)==0 for s in strata):
            raise ValueError(f"Missing a valid class in {family}")
        samples=[np.vstack([s,rng.choice(s,(replicates,len(s)))]) for s in strata]
        both=np.concatenate(samples,axis=1)
        metric=np.stack([time[both].mean(axis=1),calls[both].mean(axis=1),
                         predictions[samples[1]].mean(axis=1),predictions[samples[0]].mean(axis=1)],axis=-1)
        simulated.append(metric)
        skipped = calls[:,1] == 1
        eager_second = np.array([r["eager_or"]["calls"][1]["server_seconds"] for r in valid])
        skipped_profiles.append((skipped*eager_second)[both].mean(axis=1))
        family_results[family]={
            "pairs":len(group),"valid_pairs":len(valid),
            "test_labels":np.bincount(y,minlength=2).tolist(),
            "different_eager_vs_reference_verdicts":int(np.sum(predictions[:,0]!=predictions[:,1])),
            "skipped_second_calls":int(skipped.sum()),
            "wall_savings_with_same_call_count":float((time[~skipped,0]-time[~skipped,1]).mean())
                if (~skipped).any() else None,
            "policies":{name:dict(zip(metrics,metric[0,i].tolist())) for i,name in enumerate(POLICIES)},
        }
    macro=np.mean(simulated,axis=0)
    results={name:dict(zip(metrics,macro[0,i].tolist())) for i,name in enumerate(POLICIES)}
    contrasts={}
    for a,b in (("reference","eager_or"),("best_fixed","reference"),
                ("quality_mixture","reference"),("quality_mixture","best_fixed")):
        i,j=POLICIES.index(a),POLICIES.index(b)
        delta=macro[:,i]-macro[:,j]
        time_saved=1-macro[:,i,0]/macro[:,j,0]
        contrasts[a+"_vs_"+b]={
            key:{"change":float(delta[0,m]),"ci95":np.quantile(delta[1:,m],[.025,.975]).tolist()}
            for m,key in enumerate(metrics)
        }
        contrasts[a+"_vs_"+b]["fraction_wall_time_saved"]={
            "change":float(time_saved[0]),"ci95":np.quantile(time_saved[1:],[.025,.975]).tolist()
        }
        intervals=contrasts[a+"_vs_"+b]
        intervals["within_two_point_quality_margins"]=(
            intervals["catch"]["ci95"][0]>=-.02 and intervals["false_alarm"]["ci95"][1]<=.02
        )
    timed_calls = [call for row in rows if row["split"]=="heldout" for call in row["calls"]]
    omitted = np.mean(skipped_profiles,axis=0)
    omitted_fraction = omitted/macro[:,0,0]
    return {"families":family_results,"macro":results,"contrasts":contrasts,
            "omitted_second_call_server_time": {
                "seconds_per_item":float(omitted[0]),
                "fraction_of_eager_wall_time":float(omitted_fraction[0]),
                "fraction_ci95":np.quantile(omitted_fraction[1:],[.025,.975]).tolist(),
            },
            "timed_model_calls":len(timed_calls),
            "timed_model_calls_with_load_above_0.2_seconds":sum(c["load_seconds"]>.2 for c in timed_calls),
            "immediately_reused_calls":sum(c["immediately_reused_item"] for c in timed_calls)}


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=root/"data")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--solution-dir",type=Path,help="Read fresh solver caches from this directory while still excluding archived questions.")
    parser.add_argument("--calibration-per-label",type=int,default=6)
    parser.add_argument("--heldout-per-label",type=int,default=14)
    parser.add_argument("--exclude-run",type=Path,action="append",default=[],help="Exclude all item IDs in a prior calls JSONL.")
    parser.add_argument("--plan-only",action="store_true",help="Print cohort sizes and hash without calling Ollama.")
    parser.add_argument("--url",default="http://127.0.0.1:11579")
    parser.add_argument("--quick",action="store_true",help="Run a reduced smoke check with four held-out items per family.")
    args=parser.parse_args()
    endpoint=urlsplit(args.url)
    if endpoint.scheme!="http" or endpoint.hostname!="127.0.0.1" or endpoint.username or endpoint.path:
        parser.error("Use only an Ollama loopback endpoint")
    n_calibration,n_heldout=(2,2) if args.quick else (args.calibration_per_label,args.heldout_per_label)
    if min(n_calibration,n_heldout) < 1:
        parser.error("Calibration and held-out sizes must be positive")
    excluded={row["id"] for run in args.exclude_run for row in read_rows(run)}
    eligible=eligible_cohorts(args.data,excluded,args.solution_dir)
    if args.plan_only:
        print(json.dumps({family:{"clean":len(classes[0]),"error":len(classes[1])}
                          for family,classes in eligible.items()},indent=2))
    try:
        manifest=cohort(eligible,n_calibration,n_heldout)
    except ValueError as error:
        parser.error(str(error))
    manifest_hash=hash_text(json.dumps(manifest,sort_keys=True))
    if args.plan_only:
        print(json.dumps({
            "manifest":manifest_hash, "items":len(manifest), "excluded_run_ids":len(excluded),
            "calibration_per_label_per_family":n_calibration,
            "heldout_per_label_per_family":n_heldout,
        },indent=2))
        return
    if args.out is None:
        parser.error("--out is required for an Ollama run")
    tags=request(args.url,"/api/tags")
    digests={v["name"]:v["digest"] for v in tags["models"]}
    missing=set(MODELS)-digests.keys()
    if missing:
        parser.error("Missing local checkpoint(s): "+", ".join(sorted(missing)))
    pins={model:digests[model] for model in MODELS}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    log=args.out.with_name(args.out.stem+"_calls.jsonl")
    meta={"models":pins,"ollama_version":request(args.url,"/api/version")["version"],
          "verdict_seed":"sha256(cmv-live-seed plus item ID)","context":CONTEXT,
          "n_calibration_per_label_per_family":n_calibration,
          "n_heldout_per_label_per_family":n_heldout,
          "manifest":manifest_hash}
    rows=read_rows(log) if log.exists() else []
    if any(r["meta"]!=meta for r in rows):
        raise ValueError("Refusing incompatible resume")
    done={(r["id"],r["policy"]) for r in rows}
    if len(done)!=len(rows):
        raise ValueError("Duplicate result in resume log")
    last={}
    for i,model in enumerate(MODELS):
        verify(args.url,model,SYSTEM["GSM8K"],"Warm-up only. Question: what is two plus two? Proposed solution: four.",201+i)
    resident={m["name"] for m in request(args.url,"/api/ps")["models"]}
    if not set(MODELS) <= resident:
        print("Warm-up warning: both checkpoints are not resident. Timings may include model reloads.",flush=True)
    ids=sorted(manifest,key=lambda key:hash_text("order:"+key))
    def save(output,row):
        output.write(json.dumps(dict(row,meta=meta),allow_nan=False)+"\n")
        output.flush()
        rows.append(row)
    with log.open("a") as output:
        for key in ids:
            item=manifest[key]
            if item["split"]!="calibration" or (key,"calibration") in done:
                continue
            seed=int(hash_text("cmv-live-seed:"+key)[:8],16)&0x7fffffff
            save(output,{"id":key,"split":"calibration","policy":"calibration","family":item["family"],
                         "label":item["label"],"calls":calibrate(args.url,item,seed,key,last)})
        plans={family:choose([r for r in rows if r["split"]=="calibration" and r["family"]==family])
               for family in FAMILIES}
        print("Calibration frozen",json.dumps(plans),flush=True)
        test=[key for key in ids if manifest[key]["split"]=="heldout"]
        for start in range(0,len(test),8):
            batch=test[start:start+8]
            for phase in range(len(POLICIES)):
                for offset,key in enumerate(batch):
                    # Rotate treatments by item and block so they are interleaved and time-balanced.
                    name=POLICIES[(phase+offset+start//8)%len(POLICIES)]
                    if (key,name) in done:
                        continue
                    item=manifest[key]
                    seed=int(hash_text("cmv-live-seed:"+key)[:8],16)&0x7fffffff
                    before=perf_counter()
                    panel=panel_for(name,key,plans[item["family"]])
                    verdict,calls=run_panel(args.url,item,seed,panel,last,key)
                    elapsed=perf_counter()-before
                    save(output,{"id":key,"split":"heldout","policy":name,"family":item["family"],
                                 "label":item["label"],"reject":verdict,"wall_seconds":elapsed,"calls":calls})
            print("Held-out items complete",start+len(batch),"of",len(test),flush=True)
    result=dict(assess(rows),meta=meta,plans=plans,mixture_vs_fixed_paths=compare_panel_paths(rows,plans))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
