"""N 路：两次 L4 运行（drive_g 的 run.json）逐条比 TTFT 与 tokens。用法：ttft.py <旧> <新>。"""
import json, sys, pathlib
a = json.loads((pathlib.Path(sys.argv[1]) / "run.json").read_text()); b = json.loads((pathlib.Path(sys.argv[2]) / "run.json").read_text())
out = [f"up {a.get('engine_up_s')}/{b.get('engine_up_s')} s"]
for x, y in zip(a.get("requests", []), b.get("requests", [])):
    out.append(f"{x['prompt_tokens']}tok {x['ttft_s']}→{y['ttft_s']} s {'同' if x['tokens'] == y['tokens'] else '异'}")
print("；".join(out))
