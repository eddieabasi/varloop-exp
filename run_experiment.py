"""Run TML-d24-varloop-research at 1..5 loop passes on the planted-fact dataset.

For every pass count P and example it
  1. generates the answer (greedy) and scores it (normalised substring match),
  2. does one prefill forward pass with output_hidden_states=True and saves, for pass p = 0..P,
       - the residual at the LAST prompt token (the position that starts the answer),
       - the residual at the last value-token of every planted fact (retention at the source),
  3. applies a logit lens (final norm + unembedding) to the last-token residual after each pass.

==== LOOP-COUNT CONTROL ====
The checkpoint does not store loop_num_passes. config.json has text_config.loop_config.num_passes
(default 3). Inkling2LoopTextConfig.__post_init__ copies that over loop_num_passes, so
from_pretrained(..., text_config={"loop_num_passes": P}) is overwritten back to 3.
The forward reads self.config.loop_num_passes on every call, so the weights load once and
set_loop_passes() changes P after that. generate()/forward() take no loop argument.
Other fields (Inkling2LoopTextConfig):
    loop_layer_index_start=6, loop_layer_index_end=18  -> layers 6..17 (12 layers) are looped
    n_layers_per_attn_res_block=6, loop_gate_rank=64
vLLM equivalent: --hf-overrides '{"text_config": {"loop_num_passes": P}}'; llama.cpp/cortiq: --loops P.
Each pass keeps its own KV cache: 12 + 12*P layer visits in total (48 at the default P=3).

==== ACTIVATION INDEXING ====
Docs: "output_hidden_states returns one entry per layer visit". With L layers and a loop block
[S, E) run P times: visits = L + (E-S)*(P-1) and len(hidden_states) = visits + 1 (index 0 = embeddings).
hidden_states[k] = output after k visits, so
    state after pass p (p>=1)  = hidden_states[S + (E-S)*p]
    p = 0 ("pre-loop" baseline) = hidden_states[S]
The script ASSERTS the entry count, which doubles as proof that P passes really ran.
Caveat: the model uses block attention-residuals (loop_gate mixes the previous pass's residual blocks),
so "the residual stream" is whatever the model returns per visit; --hook-check cross-checks this
against forward hooks on the 24 decoder layers.

    python run_experiment.py --data data/dataset.jsonl --out results --passes 1 2 3 4 5
"""
import argparse, gc, json, os, re, time
import numpy as np
import torch
from transformers import AutoConfig, AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
MAX_FACTS = 5


# ----------------------------------------------------------------------------- model / loop control
def text_configs(obj):
    """Every config object the forward might read loop_num_passes from."""
    found, seen = [], set()

    def add(cfg):
        if cfg is None or id(cfg) in seen:
            return
        seen.add(id(cfg))
        if hasattr(cfg, "loop_num_passes"):
            found.append(cfg)
        add(getattr(cfg, "text_config", None))

    add(obj)
    add(getattr(obj, "config", None))
    inner = getattr(getattr(obj, "model", None), "language_model", None)
    if inner is not None:
        add(getattr(inner, "config", None))
    if not found:
        raise RuntimeError("no config with loop_num_passes")
    return found


def set_loop_passes(model_or_config, P):
    """Set the pass count on a loaded model or on an AutoConfig. P is read at forward time."""
    P = int(P)
    if P < 1:
        raise ValueError(f"loop_num_passes must be >= 1, got {P}")
    cfgs = text_configs(model_or_config)
    for cfg in cfgs:
        cfg.loop_num_passes = P
        loop_config = getattr(cfg, "loop_config", None)
        if isinstance(loop_config, dict):
            loop_config["num_passes"] = P
            # __post_init__ copies num_passes back over the field. Keep them equal.
            cfg.loop_num_passes = loop_config["num_passes"]
    got = [cfg.loop_num_passes for cfg in cfgs]
    if any(v != P for v in got):
        raise RuntimeError(f"loop_num_passes override ignored: {got} != {P}")
    return P


def patch_cuda_bandwidth():
    """CUDA 13 dropped memory_clock_rate. Transformers 5.27 reads it to choose an MoE kernel.

    The choice does not change the math. bandwidth 0 makes that helper select grouped_mm.
    """
    if not torch.cuda.is_available():
        return
    props = torch.cuda.get_device_properties(0)
    if hasattr(props, "memory_clock_rate"):
        return
    import transformers.integrations.moe as moe

    def _cuda_strategy(device):
        return 0.0, False

    moe._cuda_strategy = _cuda_strategy
    moe._DEVICE_STRATEGIES["cuda"] = _cuda_strategy
    print("patched cuda bandwidth probe: memory_clock_rate is absent", flush=True)


def load_model(dtype):
    """Load the weights once. Pass count is changed afterwards with set_loop_passes.

    use_kernels=False skips the kernels-community download. That download is what
    429'd and what raised the mamba-ssm trust error on the anonymous pod.
    """
    config = AutoConfig.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, config=config, dtype=dtype, device_map="auto", use_kernels=False,
    )
    model.eval()
    return model


def preflight(passes):
    """Config-only check. Does not load weights."""
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is empty. Refusing to call Hugging Face anonymously.")
    config = AutoConfig.from_pretrained(MODEL_ID)
    default = config.text_config.loop_num_passes
    for P in passes:
        set_loop_passes(config, P)
    print(f"PREFLIGHT_OK checkpoint_default={default} passes={list(passes)}", flush=True)


def loop_geometry(model):
    tc = model.config.text_config
    return tc.num_hidden_layers if hasattr(tc, "num_hidden_layers") else 24, \
        tc.loop_layer_index_start, tc.loop_layer_index_end


def state_index(S, E, p):
    """index into hidden_states of the residual after pass p (p=0 -> just before the loop)."""
    return S + (E - S) * p


def find_final_norm(model):
    """Best-effort lookup of the final RMSNorm for the logit lens (module paths are not documented)."""
    for n, m in model.named_modules():
        last = n.split(".")[-1]
        if last in ("norm", "final_norm", "final_layernorm", "ln_f") and ".layers." not in n:
            return n, m
    return None, None


# ----------------------------------------------------------------------------- prompt / positions
def build_inputs(proc, ex, reasoning_effort, device):
    msgs = [{"role": "user", "content": [{"type": "text", "text": ex["user"]}]}]
    kw = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
    enc = proc.tokenizer(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    ids = enc["input_ids"].to(device)
    pos = []  # token index of the LAST token of each planted fact's value
    for f in ex["facts"]:
        s0 = text.find(f["sentence"])
        assert s0 >= 0, "fact sentence not found in templated prompt"
        v0 = s0 + f["sentence"].index(f["value"]); v1 = v0 + len(f["value"])
        toks = [i for i, (a, b) in enumerate(offs) if b > v0 and a < v1]
        assert toks, "value tokens not found"
        pos.append(toks[-1])
    return ids, pos


def norm_txt(s):
    return re.sub(r"[\s,]", "", s.lower())


def score(answer_text, gold, think_end):
    seg = answer_text.split(think_end)[-1] if think_end and think_end in answer_text else answer_text
    hits = [norm_txt(g) in norm_txt(seg) for g in gold]
    return dict(correct=all(hits), partial=sum(hits) / len(hits),
                correct_anywhere=all(norm_txt(g) in norm_txt(answer_text) for g in gold))


# ----------------------------------------------------------------------------- extraction
@torch.no_grad()
def extract(model, ids, fact_pos, P, S, E, L, lens, first_tok):
    out = model(input_ids=ids, use_cache=False, output_hidden_states=True, logits_to_keep=1)
    hs = out.hidden_states
    expected = 1 + L + (E - S) * (P - 1)
    assert len(hs) == expected, (f"hidden_states has {len(hs)} entries, expected {expected} for P={P}: "
                                 f"either loop_num_passes was not applied or hidden_states is not per-visit")
    last, facts, lp, rk = [], [], [], []
    for p in range(P + 1):
        h = hs[state_index(S, E, p)][0]  # (T, H)
        last.append(h[-1].float().cpu())
        facts.append(torch.stack([h[i] for i in fact_pos]).float().cpu())  # (F, H)
        if lens is not None and first_tok is not None:  # logit lens on the last-token state after pass p
            norm, head = lens
            lg = head(norm(h[-1:]) if norm is not None else h[-1:]).float()[0].log_softmax(-1)
            lp.append(lg[first_tok].item()); rk.append(int((lg > lg[first_tok]).sum().item()))
        else:
            lp.append(float("nan")); rk.append(-1)
    return torch.stack(last), torch.stack(facts), lp, rk, hs


@torch.no_grad()
def hook_check(model, ids, hs, P, S, E, L):
    """Cross-check: forward hooks on the L decoder layers must fire L + (E-S)*(P-1) times and match hs[1:]."""
    holders = [m for _, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == L]
    assert holders, "could not locate the 24-layer ModuleList"
    layers, seen = holders[0], []
    hooks = [l.register_forward_hook(lambda m, i, o: seen.append((o[0] if isinstance(o, tuple) else o).detach()))
             for l in layers]
    try:
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks: h.remove()
    n_exp = L + (E - S) * (P - 1)
    ok_n = len(seen) == n_exp
    diffs = [(seen[k - 1][0, -1].float() - hs[k][0, -1].float()).abs().max().item()
             for k in (S, S + (E - S) * P) if k - 1 < len(seen)]
    return dict(n_hook_calls=len(seen), n_expected=n_exp, count_ok=ok_n, max_abs_diff_vs_hidden_states=diffs)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--gen-n", type=int, default=None, help="generate for only the first N examples (probing uses all)")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--reasoning-effort", default="low", help="chat-template kwarg; 'low' to keep thinking short")
    ap.add_argument("--think-end", default="</think>", help="marker after which the final answer starts (ASSUMPTION)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--hook-check", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="print config + module tree for the first pass count and exit")
    ap.add_argument("--preflight", action="store_true", help="check the token and the pass-count override, then exit before loading weights")
    a = ap.parse_args()
    if a.preflight:
        preflight(a.passes)
        return
    patch_cuda_bandwidth()
    os.makedirs(a.out, exist_ok=True)
    data = [json.loads(l) for l in open(a.data)]
    dtype = getattr(torch, a.dtype)
    proc = AutoProcessor.from_pretrained(MODEL_ID)

    t_load = time.time()
    model = load_model(dtype)
    L, S, E = loop_geometry(model)
    print(f"loaded once in {time.time() - t_load:.0f}s; layers={L} loop=[{S},{E})", flush=True)
    if a.inspect:
        set_loop_passes(model, a.passes[0])
        print(model.config.text_config); [print(n) for n, _ in list(model.named_modules())[:200]]; return
    nname, norm = find_final_norm(model)
    lens = (norm, model.get_output_embeddings()) if model.get_output_embeddings() is not None else None
    print(f"logit-lens norm module: {nname}", flush=True)
    dev = next(model.parameters()).device

    for P in a.passes:
        t0 = time.time()
        set_loop_passes(model, P)
        print(f"[P={P}] pass count set", flush=True)

        N = len(data); last_all, facts_all, rows, lens_lp, lens_rk, meta = [], [], [], [], [], []
        pres = np.zeros((N, 24), np.int8); asked = np.zeros((N, 24), np.int8)
        ftype = np.full((N, MAX_FACTS), -1); fvidx = np.full((N, MAX_FACTS), -1)
        fmask = np.zeros((N, MAX_FACTS), bool); hook_report = None
        for n, ex in enumerate(data):
            ids, fpos = build_inputs(proc, ex, a.reasoning_effort, dev)
            single = len(ex["asked"]) == 1
            first_tok = proc.tokenizer(ex["gold"][0], add_special_tokens=False).input_ids[0] if single else None
            last, facts, lp, rk, hs = extract(model, ids, fpos, P, S, E, L, lens, first_tok)
            if a.hook_check and hook_report is None:
                hook_report = hook_check(model, ids, hs, P, S, E, L)
                print("hook check:", hook_report, flush=True)
                if not hook_report["count_ok"]:
                    raise RuntimeError(f"hook check failed for P={P}: {hook_report}")
            del hs
            F = len(ex["facts"])
            fp = torch.zeros(MAX_FACTS, P + 1, last.shape[-1]); fp[:F] = facts.transpose(0, 1)
            last_all.append(last.half().numpy()); facts_all.append(fp.half().numpy())
            lens_lp.append(lp); lens_rk.append(rk)
            for j, f in enumerate(ex["facts"]):
                pres[n, f["joint"]] = 1; asked[n, f["joint"]] = int(f["asked"])
                ftype[n, j] = ["code", "date", "number", "name"].index(f["type"]); fvidx[n, j] = f["vidx"]; fmask[n, j] = True
            row = dict(id=ex["id"], P=P, n_tokens=int(ids.shape[1]), multi=ex["multi"], gold=ex["gold"])
            if a.gen_n is None or n < a.gen_n:
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new, do_sample=False)
                txt = proc.tokenizer.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
                row.update(answer=txt, **score(txt, ex["gold"], a.think_end))
            rows.append(row)
            if n % 5 == 0:
                done = [r for r in rows if "correct" in r]
                print(f"[P={P}] {n + 1}/{N} tokens={ids.shape[1]} acc_so_far="
                      f"{np.mean([r['correct'] for r in done]) if done else float('nan'):.2f}", flush=True)

        np.savez_compressed(f"{a.out}/residuals_P{P}.npz", last=np.stack(last_all), facts=np.stack(facts_all),
                            fact_mask=fmask, fact_type=ftype, fact_vidx=fvidx, presence=pres, asked=asked,
                            lens_logprob=np.array(lens_lp), lens_rank=np.array(lens_rk),
                            loop_start=S, loop_end=E, n_layers=L, P=P)
        with open(f"{a.out}/answers_P{P}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        if hook_report: json.dump(hook_report, open(f"{a.out}/hook_check_P{P}.json", "w"))
        print(f"[P={P}] done in {time.time() - t0:.0f}s", flush=True)
    del model; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
