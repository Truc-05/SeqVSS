"""Freeze and execute paired static, one-step VOI and occupancy policies on local Ollama."""

import argparse
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta

from compare_adaptive_acquisition import one_step_menu, quality_rows, replay_local
from evaluate_adaptive_verifier_panels import REJECT, HistoryProgram
from evaluate_exact_verifier_scheduling import order_result
from evaluate_quality_constrained_latency import MARGIN, NAMES, choose, fastest
from evaluate_rcmv import POOL, load
from run_live_adaptive_acquisition import MODELS, choose_action, digest, draw, module_hashes
from run_live_ollama_quality import FAMILIES, SYSTEM, cohort, eligible_cohorts, read_rows, request, verify


POLICIES = ("static", "one_step_voi", "adaptive")
POOLS = {3: ("qwen7b","llama31","mistral7b"), 6: POOL}
HORIZON = 3
N_CONFIRM = 915


def hashes():
    here=Path(__file__).resolve().parent
    return dict(module_hashes(),**{name:sha256((here/name).read_bytes()).hexdigest() for name in
                                  ("compare_adaptive_acquisition.py",Path(__file__).name)})


def static_policies(program, specs, candidates, weights, votes, seconds):
    deterministic=[]
    indices=np.flatnonzero(weights>0)
    for entry in indices:
        subset, threshold=specs[entry]
        order=min(permutations(subset),key=lambda p:order_result(votes,seconds,p,threshold)[2].mean())
        decision=np.full(len(program.states), -1)
        for i, state in enumerate(program.states):
            observed=dict(state)
            rejects=sum(observed.values())
            if not set(observed).issubset(order):
                continue
            if rejects>=threshold:
                decision[i]=REJECT
            elif len(observed)-rejects<=len(order)-threshold:
                decision[i]=next(j for j in order if j not in observed)
        deterministic.append(decision)
    np.testing.assert_allclose(replay_local(program,deterministic,votes,seconds), candidates[:,:,indices])
    return deterministic,weights[indices]


def freeze_stage(data, count):
    pool=POOLS[count]
    indices=[POOL.index(model) for model in pool]
    program=HistoryProgram(count,HORIZON)
    specs=[(s,k) for n in range(1,HORIZON+1)
           for s in combinations(range(count),n) for k in range(1,n+1)]
    anchor_reference = "mistral7b" if count==3 else "mistral_small_24b"
    reference=specs.index((tuple(sorted((pool.index("qwen7b"),pool.index(anchor_reference)))),1))
    plans={}
    for family in FAMILIES:
        y,v,t,_,folds=load(data,family)
        votes,seconds=v[:,indices],t[:,indices]
        train=np.ones(len(y),dtype=bool)
        candidates=np.stack([fastest(votes,seconds,s,k,train) for s,k in specs],axis=-1)
        selection=choose(candidates,y,train,specs,reference)
        static_weights=selection[:,NAMES.index("catch_priority_mixture")]
        fixed_weights=selection[:,NAMES.index("constrained_fixed")]
        static=candidates@static_weights
        fixed=candidates@fixed_weights
        target=(max(candidates[0,y==1,reference].mean(),fixed[0,y==1].mean()),
                candidates[0,y==0,reference].mean())
        guards=[(folds==fold,static[0],MARGIN/2) for fold in np.unique(folds)]
        adaptive=program.fit(y,votes,seconds,target,guards=guards)
        static_menu, menu_weights=static_policies(program,specs,candidates,static_weights,votes,seconds)
        menu=one_step_menu(program,y,votes,seconds,"voi")+static_menu
        out=replay_local(program,menu,votes,seconds)
        inequalities,limits=quality_rows(out[0],y,target,guards)
        mix=linprog(out[2].mean(axis=0),A_ub=inequalities,b_ub=limits,
                    A_eq=np.ones((1,len(menu))),b_eq=[1.],bounds=(0.,1.),method="highs")
        if not mix.success or np.any(inequalities@mix.x>limits+1e-7):
            raise ArithmeticError("The frozen VOI mixture missed its training targets")
        def encode(states, probabilities):
            return [{"actions":actions.tolist(),"weight":float(weight)}
                    for actions,weight in zip(states,probabilities) if weight>0]
        plans[family]=dict(adaptive=adaptive.tolist(),static=encode(static_menu,menu_weights),
                           one_step_voi=encode(menu,mix.x),
                           training_sha256=digest([y.tolist(),votes.tolist(),seconds.tolist(),folds.tolist()]))
    return dict(stage=count,pool=pool,tags=[MODELS[m] for m in pool],horizon=HORIZON,plans=plans,
                program_hashes=hashes(),fallback="Strict majority, with ties accepted",
                confirm_questions_per_cell=N_CONFIRM,margin=MARGIN,
                stage6_gate="Existing stage-3 report must pass quality and save wall time versus VOI.")


def execute(url, program, tags, plan, policy, key, item):
    start=perf_counter()
    if policy=="adaptive":
        adaptive=np.asarray(plan[policy])
        branch=None
    else:
        branches=plan[policy]
        branch=branches[choose_action([row["weight"] for row in branches],draw(key,policy,0))]["actions"]
    seed=int(sha256(("verdict:"+key).encode()).hexdigest()[:7],16)
    overhead=perf_counter()-start
    history={}
    calls=[]
    fallback=False
    for step in range(HORIZON+1):
        selected_at=perf_counter()
        state=program.state_id[tuple(sorted(history.items()))]
        if branch is None:
            indices=np.flatnonzero(program.parents==state)
            probability=adaptive[indices]
            if probability.sum()==0:
                action=REJECT if 2*sum(history.values())>step else -1
                fallback=True
            else:
                action=int(program.action_types[indices[choose_action(probability,draw(key,policy,step))]])
        else:
            action=branch[state]
        overhead+=perf_counter()-selected_at
        if action<0:
            verdict=int(action==REJECT)
            break
        response=verify(url,tags[action],SYSTEM[item["family"]],item["prompt"],seed)
        calls.append(response)
        if response["reject"] is None:
            verdict=None
            break
        history[action]=response["reject"]
    else:
        raise ArithmeticError("The frozen policy did not terminate")
    return dict(id=key,family=item["family"],label=item["label"],policy=policy,reject=verdict,calls=calls,
                wall_seconds=perf_counter()-start,decision_overhead=overhead,majority_fallback=fallback)


def summarize(records, confirm):
    by_item={}
    for row in records:
        by_item.setdefault(row["id"],{})[row["policy"]]=row
    if any(set(row)!=set(POLICIES) for row in by_item.values()):
        raise ValueError("Every question needs all three policy runs")
    metrics, paired = {}, {"static":[], "one_step_voi":[]}
    bounds={name:[] for name in paired}
    rng=np.random.default_rng(43511)
    for family in FAMILIES:
        pairs=[pair for pair in by_item.values() if pair["adaptive"]["family"]==family]
        y=np.array([pair["adaptive"]["label"] for pair in pairs])
        metrics[family]={}
        times={}
        errors={}
        for name in POLICIES:
            rows=[pair[name] for pair in pairs]
            rejects=np.array([r["reject"] if r["reject"] is not None else 1-r["label"] for r in rows])
            times[name]=np.array([r["wall_seconds"] for r in rows])
            errors[name]=rejects!=y
            metrics[family][name]=dict(catch=float(rejects[y==1].mean()),false_alarm=float(rejects[y==0].mean()),
                calls=float(np.mean([len(r["calls"]) for r in rows])),wall_seconds=float(times[name].mean()),
                p50_p95=np.quantile(times[name],[.5,.95]).tolist(),
                overhead_seconds=float(np.mean([r["decision_overhead"] for r in rows])),
                fallback_frequency=float(np.mean([r["majority_fallback"] for r in rows])),
                invalid_verdicts=sum(r["reject"] is None for r in rows))
        pools=[np.flatnonzero(y==label) for label in (0,1)]
        if any(len(s)==0 for s in pools):
            raise ValueError("Each family needs both classes")
        bootstrap=np.concatenate([rng.choice(s,(5000,len(s))) for s in pools],axis=1)
        for name in paired:
            time=np.column_stack((times["adaptive"],times[name]))
            paired[name].append(np.vstack((time.mean(axis=0),time[bootstrap].mean(axis=1))))
            for label,s in enumerate(pools):
                a=int((errors["adaptive"][s]&~errors[name][s]).sum())
                alpha=.05/(2*len(FAMILIES)) if name=="one_step_voi" else .05/(4*len(FAMILIES))
                upper=1. if a==len(s) else float(beta.ppf(1-alpha,a+1,len(s)-a))
                bounds[name].append(dict(family=family,label=label,added=a,n=len(s),upper=upper))
    contrasts={}
    for name, samples in paired.items():
        times=np.mean(samples,axis=0)
        relative=1-times[:,0]/times[:,1]
        contrasts[name]=dict(relative_saved=float(relative[0]),ci95=np.quantile(relative[1:],[.025,.975]).tolist(),
                             class_quality_bounds=bounds[name],
                             passed=bool(all(row["upper"]<=MARGIN for row in bounds[name])) if confirm else None)
    return dict(families=metrics,comparisons=contrasts)


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=root/"data")
    parser.add_argument("--stage",type=int,choices=POOLS,required=True)
    parser.add_argument("--lock",type=Path,required=True)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--url",default="http://127.0.0.1:11579")
    parser.add_argument("--solution-dir",type=Path)
    parser.add_argument("--exclude-run",type=Path,action="append",default=[])
    parser.add_argument("--stage3-report",type=Path)
    parser.add_argument("--pilot",type=int)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.freeze:
        plan=freeze_stage(args.data,args.stage)
        with args.lock.open("x") as f:
            json.dump(dict(sha256=digest(plan),plan=plan),f,indent=2,allow_nan=False)
        print(digest(plan))
        return
    locked=json.loads(args.lock.read_text())
    plan=locked["plan"]
    if digest(plan)!=locked["sha256"] or hashes()!=plan["program_hashes"] or plan["stage"]!=args.stage:
        parser.error("Stage, policy or execution code does not match the freeze")
    parsed=urlsplit(args.url)
    if parsed.scheme!="http" or parsed.hostname!="127.0.0.1" or parsed.username or parsed.path or parsed.query or parsed.fragment:
        parser.error("Only a local Ollama loopback endpoint is accepted")
    archive=root/"results/tables/ollama_live_quality_latency_calls.jsonl"
    excluded={row["id"] for path in (archive,*args.exclude_run) for row in read_rows(path)}
    eligibility=eligible_cohorts(args.data,excluded,args.solution_dir)
    n=N_CONFIRM if args.pilot is None else args.pilot
    if n<1:
        parser.error("The pilot count must be positive")
    if args.plan_only:
        print(json.dumps(dict(stage=args.stage,tags=plan["tags"],required_per_cell=n,lock=locked["sha256"],
            eligible={family:{label:len(rows) for label,rows in values.items()} for family,values in eligibility.items()}),indent=2))
        return
    if args.stage==6:
        if args.stage3_report is None:
            parser.error("Provide the completed stage-3 report")
        stage3=json.loads(args.stage3_report.read_text())
        gate=stage3["comparisons"]["one_step_voi"]
        if stage3["stage"]!=3 or not gate["passed"] or gate["ci95"][0]<=0:
            parser.error("Stage 3 has not shown both quality and a positive wall-time saving")
    if args.output is None or args.output.exists() or args.output.with_suffix(".jsonl").exists():
        parser.error("Provide a new --output path")
    manifest=cohort(eligibility,0,n)
    tags={row["name"]:row["digest"] for row in request(args.url,"/api/tags")["models"]}
    missing=set(plan["tags"])-tags.keys()
    if missing:
        parser.error("Missing study checkpoints: "+", ".join(sorted(missing)))
    runtime=dict(ollama_version=request(args.url,"/api/version"),
                 models={tag:dict(digest=tags[tag],details=request(args.url,"/api/show",{"model":tag}).get("details"))
                         for tag in plan["tags"]},before=request(args.url,"/api/ps"))
    program=HistoryProgram(len(plan["tags"]),HORIZON)
    rows=[]
    ordered=sorted(manifest,key=lambda key:sha256(("order:"+key).encode()).hexdigest())
    # Rotate all six execution orders to balance first position and immediate reuse.
    orders=tuple(permutations(POLICIES))
    with args.output.with_suffix(".jsonl").open("x",buffering=1) as out:
        for i,key in enumerate(ordered):
            item=manifest[key]
            for policy in orders[i%len(orders)]:
                record=execute(args.url,program,plan["tags"],plan["plans"][item["family"]],policy,key,item)
                out.write(json.dumps(record,allow_nan=False)+"\n")
                rows.append(record)
    runtime["after"]=request(args.url,"/api/ps")
    with args.output.open("x") as out:
        json.dump(dict(stage=args.stage,lock=locked["sha256"],manifest=digest(manifest),runtime=runtime,
                       **summarize(rows,args.pilot is None)),out,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
