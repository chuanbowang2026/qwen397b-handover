"""K 路诊断（不进仓）：K_TRACE=<目录> 时记每次 Triton 发射与图重放的时刻和 Python 调用点（只读，不改行为）。"""
import os, sys
_DIR = os.environ.get("K_TRACE")
if _DIR:
    import importlib.abc, importlib.machinery, time, traceback
    _f = None
    def _out():
        global _f
        if _f is None:
            os.makedirs(_DIR, exist_ok=True)
            _f = open(os.path.join(_DIR, f"trace-{os.getpid()}.txt"), "a", buffering=1)
        return _f
    def _where():
        st = traceback.extract_stack(limit=40)[:-2]
        keep = [f"{'/'.join(fr.filename.split('/')[-2:])}:{fr.lineno}:{fr.name}" for fr in st
                if any(k in fr.filename for k in ("vllm_dope", "/vllm/", "flag_gems", "torch_dope"))]
        return " <- ".join(reversed(keep[-7:]))
    def _log(kind, name):
        _out().write(f"{time.time_ns()} {kind} {name} | {_where()}\n")
    def _patch_jit(mod):
        JF = mod.JITFunction
        orig = JF.run
        def run(self, *a, **k):
            _log("L", getattr(self, "__name__", None) or getattr(getattr(self, "fn", None), "__name__", "?"))
            return orig(self, *a, **k)
        JF.run = run
    def _patch_graph(mod):
        G = mod.DopeGraph
        orig = G.replay
        def replay(self):
            _log("R", "replay")
            r = orig(self)
            _out().write(f"{time.time_ns()} E replay\n")
            return r
        G.replay = replay
    _HOOKS = {"triton.runtime.jit": _patch_jit, "torch_dope._graph": _patch_graph}
    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _HOOKS:
                return None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = finder.find_spec(name, path, target) if hasattr(finder, "find_spec") else None
                if spec is not None:
                    loader = spec.loader
                    orig_exec = loader.exec_module
                    def exec_module(module, _o=orig_exec, _n=name):
                        _o(module)
                        try:
                            _HOOKS[_n](module)
                        except Exception as e:  # noqa
                            _out().write(f"patch {_n} failed {e!r}\n")
                    loader.exec_module = exec_module
                    return spec
            return None
    sys.meta_path.insert(0, _Finder())

# ---- K_SAMPLE=<目录>：进程内采样剖析（后台线程每 ~1 ms 取一次主线程的栈；不发信号、不 ptrace，不打断上板进程的 DMA）。
# 只在标记文件 <目录>/ON 存在时采（驱动在要量的那一段前后建/删它）；采到的写 <目录>/sample-<pid>.jsonl（每 5 s 追加一次）。
_SDIR = os.environ.get("K_SAMPLE")
if _SDIR:
    import threading, time as _t, json as _json, sys as _sys
    _started = {}
    def _sampler(main_ident, pid):
        os.makedirs(_SDIR, exist_ok=True)
        path = os.path.join(_SDIR, f"sample-{pid}.jsonl")
        flag = os.path.join(_SDIR, "ON")
        ids, buf, last_flush, last_check, on = {}, [], _t.monotonic(), 0.0, False
        while True:
            now = _t.monotonic()
            if now - last_check > 0.1:
                on, last_check = os.path.exists(flag), now
            if on:
                fr = _sys._current_frames().get(main_ident)
                st = []
                while fr is not None and len(st) < 30:
                    co = fr.f_code
                    st.append(f"{'/'.join(co.co_filename.split('/')[-2:])}:{fr.f_lineno}:{co.co_name}")
                    fr = fr.f_back
                key = "<".join(st)
                i = ids.get(key)
                if i is None:
                    i = ids[key] = len(ids)
                    buf.append({"id": i, "stack": key})
                buf.append((_t.time_ns(), i))
            if buf and now - last_flush > 5:
                with open(path, "a") as f:
                    for x in buf:
                        f.write(_json.dumps(x) + "\n")
                buf, last_flush = [], now
            _t.sleep(0.001 if on else 0.05)
    def _ensure_sampler():
        pid = os.getpid()
        if pid not in _started:
            _started[pid] = threading.Thread(target=_sampler, args=(threading.main_thread().ident, pid), daemon=True)
            _started[pid].start()
    import importlib.abc as _iabc
    class _SFinder(_iabc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "torch_dope._graph":
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None:
                    orig_exec = spec.loader.exec_module
                    def exec_module(module, _o=orig_exec):
                        _o(module)
                        G = module.DopeGraph
                        orig = G.replay
                        def replay(self):
                            _ensure_sampler()
                            return orig(self)
                        G.replay = replay
                    spec.loader.exec_module = exec_module
                    return spec
            return None
    sys.meta_path.insert(0, _SFinder())
