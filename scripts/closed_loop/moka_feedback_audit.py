"""CPU-only prefix-aware audit, derived from the qualified four-suite audit."""
from pathlib import Path
import numpy as np
from moka_feedback_common import *
from four_suite_service import fingerprint


def json_lines(path):
    return [__import__('json').loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_rng(state, model, content):
    require(state.get('suite') == SUITE and state.get('protocol') == PROTOCOL
            and state.get('model') == model and state.get('content_sha256') == content, 'random-state identity differs')
    require(type(state.get('query_ordinal')) is int and state['query_ordinal'] >= 0, 'invalid query ordinal')
    key=state.get('rng_key')
    require(isinstance(key,list) and len(key)==2 and all(type(v) is int and 0<=v<2**32 for v in key), 'invalid native key')


def check_episode(base, episode, result, previous, contract_sha, input_transform=None):
    name, task, row = result["model"], result["task_id"], result["row"]
    prefix = PREFIX[name]
    require(result.get("R") == prefix and result.get("H") == 10, "execution prefix differs from unit")
    require(result.get("suite") == SUITE, "suite identity mismatch")
    n = result["control_steps"]
    require(type(n) is int and 0 < n <= MAX_STEPS, "suite control budget mismatch")
    content = result["content_sha256"]
    require(result["slot"] == task * 50 + row, "outcome slot mismatch")
    require(result["contract_sha256"] == contract_sha, "frozen contract mismatch")
    attempt = result["attempt"]
    require(type(attempt) is int and attempt in (0, 1), "invalid attempt ordinal")
    folder = episode / ("attempt%d" % attempt)
    require(Path(result["attempt_directory"]) == folder.relative_to(base), "attempt directory mismatch")
    require(read(folder / "outcome.json") == result, "attempt/top outcome mismatch")
    transaction = read(episode / "transaction.json")
    require(transaction.get("suite") == SUITE and transaction["model"] == name and transaction["slot"] == result["slot"]
            and transaction["contract_sha256"] == contract_sha, "transaction identity mismatch")
    require(transaction["policy_rng"] == result["policy_rng_pre"], "pre-episode native key differs from transaction")
    require(transaction["before_reset"] == result["random_context_pre"], "pre-reset random context differs")
    require(transaction["official_row_fingerprint"] == result["official_row_fingerprint"], "transaction row fingerprint mismatch")
    before = result["policy_rng_pre"]
    after = result["policy_rng_post"]
    check_rng(before, name, content)
    check_rng(after, name, content)
    if previous is None:
        require(result["slot"] == 0 and before["rng_key"] == [0, 0] and before["query_ordinal"] == 0,
                "model does not begin at native key0/query0")
    else:
        require(previous["slot"] + 1 == result["slot"], "nonserial episode sequence")
        require(previous["policy_rng_post"] == before, "native key discontinuity across episodes")
    warmup = read(folder / "warmup.json")
    require(len(warmup) == 10 and [x["step"] for x in warmup] == list(range(10)), "dummy control count/index mismatch")
    require(all(type(x["done"]) is bool and not x["done"] and np.isfinite(x["reward"]) for x in warmup),
            "dummy controls have invalid terminal/reward facts")
    require(warmup[-1]["observation_sha256"] == result["initial_observation_sha256"], "warmup-to-initial observation mismatch")
    require(transaction["start_observation_sha256"] == result["initial_observation_sha256"], "transaction-to-initial observation mismatch")
    with np.load(str(folder / "actual_transitions.npz"), allow_pickle=False) as arrays:
        actions = arrays["actions"].copy()
        rewards = arrays["rewards"].copy()
        dones = arrays["dones"].copy()
        states = arrays["states"].copy()
        links = arrays["query_and_offset"].copy()
    require(actions.shape == (n, 7) and np.isfinite(actions).all(), "actual action shape/finiteness mismatch")
    require(rewards.shape == (n,) and np.isfinite(rewards).all(), "reward shape/finiteness mismatch")
    require(dones.shape == (n,) and dones.dtype == np.bool_, "done flags invalid")
    require(states.shape == (n+1, 8) and np.isfinite(states).all(), "state timeline shape/finiteness mismatch")
    require(links.shape == (n, 2) and np.issubdtype(links.dtype, np.integer), "action-query links invalid")
    require(not dones[:-1].any() and bool(dones[-1]) == result["success"], "terminal success/done mismatch")
    require(result["success"] or n == MAX_STEPS, "unsuccessful valid episode ended before its fixed budget")
    queries = json_lines(folder / "queries.jsonl")
    transitions = json_lines(folder / "transitions.jsonl")
    require(len(queries) == result["queries"] == query_count(n, prefix), "query count differs from registered H10 execution")
    require(len(transitions) == n, "transition log count differs from actual commands")
    current = before
    for ordinal, query in enumerate(queries):
        require(query["ordinal"] == ordinal and query["start_control_step"] == ordinal*prefix,
                "query execution index mismatch")
        require(query["predicted_length"] == 10 and query["maximum_executed_prefix"] == prefix,
                "prediction/execution horizon mismatch")
        require(query["prompt"] == result["prompt"], "query instruction mismatch")
        predicted = np.asarray(query["predicted_actions"])
        require(predicted.shape == (10, 7) and np.isfinite(predicted).all(), "saved prediction invalid")
        audit = query["audit"]
        require(audit["protocol"] == PROTOCOL and audit["before"] == current, "native RNG query-chain discontinuity")
        check_rng(audit["after"], name, content)
        require(audit["after"]["query_ordinal"] == current["query_ordinal"]+1, "query did not increment ordinal once")
        require(audit["request_id"] == "%s_%s_t%02d_r%02d_q%03d" % (name, SUITE, task, row, ordinal), "request identity mismatch")
        current = audit["after"]
        start, stop = ordinal*prefix, min(n, ordinal*prefix+prefix)
        require(np.array_equal(actions[start:stop], predicted[:stop-start]), "executed action differs from actual predicted prefix")
        require(np.array_equal(links[start:stop, 0], np.full(stop-start, ordinal))
                and np.array_equal(links[start:stop, 1], np.arange(stop-start)), "executed query/offset mapping mismatch")
        require(np.array_equal(states[start], np.asarray(query["input_state"])), "saved query state/transition state mismatch")
        expected_obs = result["initial_observation_sha256"] if not start else transitions[start-1]["next_observation_sha256"]
        require(query["observation_sha256"] == expected_obs, "query observation does not match action timeline")
    require(current == after and after["query_ordinal"]-before["query_ordinal"] == len(queries), "terminal native key/query count mismatch")
    previous_observation = result["initial_observation_sha256"]
    for i, transition in enumerate(transitions):
        require(transition["control_step"] == i+1 and transition["query"] == i//prefix
                and transition["offset"] == i%prefix, "transition index mismatch")
        require(transition["before_observation_sha256"] == previous_observation, "observation chain discontinuity")
        require(np.array_equal(np.asarray(transition["actual_action"]), actions[i]), "transition/NPZ action mismatch")
        require(transition["reward"] == rewards[i] and type(transition["done"]) is bool
                and transition["done"] == bool(dones[i]), "transition/NPZ reward or done mismatch")
        require(np.isfinite(transition["sim_time"]), "nonfinite simulator time")
        if i:
            require(abs((transition["sim_time"]-transitions[i-1]["sim_time"])-0.05) <= 1e-8,
                    "actual control time interval differs from 20Hz")
        previous_observation = transition["next_observation_sha256"]
    require(previous_observation == result["terminal_observation_sha256"], "terminal observation absent from actual action chain")
    for boundary, observation_sha, state in (("initial", result["initial_observation_sha256"], states[0]),
                                             ("terminal", result["terminal_observation_sha256"], states[-1])):
        identity = read(folder / (boundary + "_identity.json"))
        require(identity["observation_sha256"] == observation_sha, "saved boundary observation identity mismatch")
        require(np.array_equal(np.asarray(identity["input_state"]), state), "saved boundary state mismatch")
        require(type(identity["environment_success"]) is bool
                and identity["environment_success"] == (result["success"] if boundary == "terminal" else False),
                "boundary complete-goal fact mismatch")
        with np.load(str(folder / (boundary + "_observation.npz")), allow_pickle=False) as raw:
            observation = {key: raw[key].copy() for key in raw.files}
        require(sorted(observation) == identity["raw_observation_keys"], "boundary observation has unsaved raw fields")
        require(fingerprint(observation) == observation_sha, "actual boundary NPZ bytes do not match observation identity")
        # Reuse the frozen deployment transform on CPU, without importing an
        # environment or performing inference, to bind saved pixels and state.
        if input_transform is None:
            from four_suite_worker import policy_input
            input_transform = policy_input
        from PIL import Image
        inputs = input_transform(observation, result["prompt"])
        require(fingerprint(inputs) == identity["input_sha256"], "saved boundary input hash differs from deployable transform")
        for key, camera in (("observation/image", "agentview"), ("observation/wrist_image", "wrist")):
            with Image.open(str(folder / (boundary + "_"+camera+".png"))) as saved_image:
                image = np.asarray(saved_image).copy()
            require(np.array_equal(image, inputs[key]), "boundary policy PNG differs from actual transformed pixels")
        with np.load(str(folder / (boundary + "_sim_audit.npz")), allow_pickle=False) as sim:
            require(all(np.isfinite(sim[key]).all() for key in sim.files), "nonfinite saved simulator audit state")
        require(identity["image_transform"] == "rotate180_resize_with_pad224", "boundary preprocessing declaration differs")
    require((folder / "agentview.mp4").is_file() and (folder / "agentview.mp4").stat().st_size > 0,
            "compressed agentview video missing")
    for query in queries:
        require(type(query.get('rpc_ms')) in (int,float) and np.isfinite(query['rpc_ms']) and query['rpc_ms'] >= 0,
                'invalid end-to-end timing')
        require(type(query.get('server_infer_ms')) in (int,float) and np.isfinite(query['server_infer_ms'])
                and query['server_infer_ms'] >= 0, 'invalid synchronized server timing')
        require(type(query.get('cold_service_query')) is bool, 'missing cold-query identity')
    require(result.get('smoothness') == smoothness(actions, states, prefix), 'smoothness differs from saved actions')
    return dict(control_steps=n, queries=len(queries), success=result["success"], attempt=attempt)



def audit_unit(model):
    folder=unit_path(model);contract=verify_unit(model);item=read(folder/'models.json')[model]
    tasks=read(folder/'tasks.json');previous=None;rows=[];issues=[]
    runs=ledger(model).rows();byid={r['id']:r for r in runs}
    for slot in range(500):
        task,row=divmod(slot,50);episode=model_folder(model)/'episodes'/('t%02d_r%02d'%(task,row));path=episode/'outcome.json'
        if not path.exists():
            issues.append(dict(slot=slot,error='missing outcome'));previous=None;continue
        try:
            result=read(path)
            require(result['model']==model and result['task_id']==task and result['row']==row, 'outcome slot identity')
            require(result['content_sha256']==item['identity']['policy_content_sha256'], 'checkpoint fingerprint')
            require(result['official_row_sha256']==tasks[task]['rows_sha256'][row], 'official initialization fingerprint')
            require(result['task']==tasks[task]['name'] and result['prompt']==tasks[task]['prompt'], 'official task identity')
            accepted=byid[result['ledger_id']]
            require(accepted['status']=='valid' and __import__('json').loads(accepted['details'])==result, 'outcome/ledger mismatch')
            row_result=check_episode(folder,episode,result,previous,digest(contract))
            require(result['task_budget_policy_steps']==MAX_STEPS, 'policy budget')
            attempt=folder/result['attempt_directory'];context=read(attempt/'reset_context.json')
            require(context['suite']==SUITE and context['model']==model, 'reset owner')
            require(sha(attempt/'reset_scene.xml')==context['context']['scene_xml_sha256'], 'actual reset scene differs')
            require(bool(read(attempt/'reset_calls.json')['calls']), 'reset calls absent')
            rows.append(dict(slot=slot,outcome_sha256=sha(path),**row_result));previous=result
        except Exception as error:
            issues.append(dict(slot=slot,error=str(error)));previous=None
    result=dict(model=model,suite=SUITE,passed=len(rows)==500 and not issues,audited_slots=len(rows),issues=issues,
                rows=rows,extra_policy_inferences=0,environment_startups=0)
    dump(folder/'artifact_audit.json',result)
    return result
