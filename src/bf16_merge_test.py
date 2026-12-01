"""Can the unrounded (BF16) 49B model plus the Hua adapter run on one 48 GB slice?

Route: load the base model in BF16 into CPU memory, merge the adapter into the weights there,
then split the merged model across the GPU slice and CPU memory and run a short test.
Each stage prints on its own so a failure shows which stage broke.
Purpose: find out whether this route works and how fast it is. Uses no data.

Usage (inside the container): python3 -u src/bf16_merge_test.py
"""
import argparse
import sys
import time
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from load_test import snapshot, load_lora_config, BASE, ADAPTER, LAYERS, report_gpu  # noqa: E402


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return round(int(line.split()[1]) / 1e6, 1)
    return -1.0


def stage(msg, t0):
    print("[%6.0f s | CPU RAM in use %5.1f GB] %s" % (time.time() - t0, rss_gb(), msg), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-gib", type=float, default=42.0, help="GPU memory the model may use (slice has about 47 GiB)")
    ap.add_argument("--cpu-gib", type=float, default=110.0, help="CPU memory the offloaded part may use")
    ap.add_argument("--new-tokens", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()

    print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0), flush=True)
    base_path, adapter_path = snapshot(BASE), snapshot(ADAPTER)
    tok = AutoTokenizer.from_pretrained(base_path)

    # Stage 1: base model in BF16 on the CPU (about 93 GiB of RAM).
    stage("stage 1: loading base model in BF16 on the CPU", t0)
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True, trust_remote_code=True)
    stage("stage 1 done: base loaded", t0)
    probe_name, probe_before = next((n, m.weight.detach().clone()) for n, m in model.named_modules()
                                    if n.endswith("q_proj") and hasattr(m, "weight"))

    # Stage 2: attach the adapter and merge it into the weights, on the CPU.
    stage("stage 2: attaching adapter and merging on the CPU", t0)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_path, config=load_lora_config(adapter_path))
    model = model.merge_and_unload()
    model.eval()
    leftover = sum(1 for n, _ in model.named_modules() if "lora" in n.lower())
    after = dict(model.named_modules())[probe_name].weight
    diff = (after.float() - probe_before.float()).abs().max().item()
    stage("stage 2 done. leftover LoRA modules: %d | %s max weight change from merge: %.5f (must be above 0 and finite)"
          % (leftover, probe_name, diff), t0)
    del probe_before

    # Stage 3: split the merged model between the GPU slice and CPU memory.
    stage("stage 3: planning the split (GPU %.0f GiB, CPU %.0f GiB)" % (args.gpu_gib, args.cpu_gib), t0)
    from accelerate import infer_auto_device_map, dispatch_model
    no_split = getattr(model, "_no_split_modules", None)
    print("no split module classes:", no_split, flush=True)
    dm = infer_auto_device_map(model, max_memory={0: "%dGiB" % int(args.gpu_gib), "cpu": "%dGiB" % int(args.cpu_gib)},
                               no_split_module_classes=no_split, dtype=torch.bfloat16)
    on_gpu = sum(1 for v in dm.values() if v in (0, "cuda:0"))
    on_cpu = sum(1 for v in dm.values() if v == "cpu")
    other = len(dm) - on_gpu - on_cpu
    print("split plan: %d blocks on GPU, %d on CPU, %d elsewhere (disk or other)" % (on_gpu, on_cpu, other), flush=True)
    if other:
        raise RuntimeError("some blocks planned for disk; raise --cpu-gib or lower --gpu-gib")
    model = dispatch_model(model, device_map=dm)
    stage("stage 3 done: dispatched", t0)
    report_gpu("after dispatch")

    # Stage 4: one forward pass with hidden states, then a short generation.
    messages = [{"role": "system", "content": "detailed thinking off"},
                {"role": "user", "content": "Write a Python function that adds two numbers."}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    n_in = inputs["input_ids"].shape[1]
    stage("stage 4: forward pass (%d prompt tokens)" % n_in, t0)
    t1 = time.time()
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    print("forward pass in", round(time.time() - t1, 1), "s | hidden state tensors:", len(out.hidden_states), flush=True)
    for layer in LAYERS:
        v = out.hidden_states[layer][0, -1].float()
        print("layer", layer, "last token norm", round(v.norm().item(), 1), "finite", bool(torch.isfinite(v).all()), flush=True)
    report_gpu("after forward")

    stage("stage 5: generating %d tokens" % args.new_tokens, t0)
    t2 = time.time()
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=args.new_tokens, do_sample=False)
    dt = time.time() - t2
    print("generated", args.new_tokens, "tokens in", round(dt, 1), "s =", round(args.new_tokens / dt, 3),
          "tokens per second (one sequence)", flush=True)
    print("OUTPUT:", repr(tok.decode(gen[0][n_in:], skip_special_tokens=True)), flush=True)
    report_gpu("after generate")
    stage("all stages finished", t0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
