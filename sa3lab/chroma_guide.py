"""Pitch guidance: the render follows the input's notes (chroma) while the prompt sets the sound.

A linear probe (models/derived/chroma/probe.npz, fitted on SAME-L latents) reads a 12-note profile
(chroma) from each latent frame. The target profile comes from the Inpaint (or Audio → audio) input.
After each sampling step the model's predicted clean latent is nudged by
`strength · G · (target − probe reading)`, on every step except the last (the model cleans up after
the final nudge). Notes only, no octave or voicing; ~93 ms frames. Method + measurements: the
chroma-guidance trial (chroma-trial/README.md, 2026-12-01).

**Data path.** Rides the segments box (`#sa3-seg-data`, segments.py) as one more key, so no render
input is added (the Composer and enqueue.py count /generate's inputs): `{"chroma": {"strength": 2.0}}`
(optional "kind": "cov" | "pinv", "skip_last": bool). 0 / absent = off. segments.js / strength_tl.js
keep keys they don't know, and segments.parse_plan ignores this one. `wire()` wraps the render
handlers outside segments.wire's wrapper (it reads the box, passes the args on unchanged);
studio.py's mlx_call hook carries `current()` to the MLX thread (`active()`), where the wrapped
`sample_flow_pingpong` hands the sampler a `model_fn` that applies the nudge. Off = `_active` is
None: one test, no other code runs, no RNG draw.

**The nudge is applied through `model_fn`.** The sampler computes `denoised = x − t·v`; returning
`v' = v − c/t` makes `denoised' = denoised + c` without touching upstream's (submodule) loop, and
works for the text-only, a2a and soft_sample (segments.py) samplers alike. It acts before
soft_sample's hold (a held frame's denoised is replaced by the reference afterwards): held and kept
frames ignore it, regenerated and released frames follow it. The wrapper exposes the inner
function's `__code__` / `__closure__` because soft_sample swaps the mask channel through that
closure cell (segments._cell).

**Placement.** The input sits at t = 0 of the render, as the encoder reads it (read_audio_any from
sample 0, cropped / zero-padded to the render's latent length). The target is computed from that
same crop at the latent frame rate; frames with no input (silence, past the input's end) get weight 0.

The sidecar's `gen.pitch_guidance` records strength, gain kind, skip_last, the probe's short hash
and whether it was applied; the control reads it back on "settings" (GET /sa3/chroma?name=…, used
by chroma_guide.js). Probe missing → the control is disabled with a message and renders go ahead
unguided. Not applied on the remote GPU box (remote.py): `applied` stays false there.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import threading
from pathlib import Path

import numpy as np

AI_AUDIO = Path(__file__).resolve().parents[1]
PROBE = AI_AUDIO / "models" / "derived" / "chroma" / "probe.npz"
KEY = "chroma"                         # key in the segments box JSON
KINDS = ("cov", "pinv")                # the probe's gain matrices
DEFAULT_KIND = "cov"
MAX_STRENGTH = 4.0                     # the slider's end; past ~3 the nudge overshoots (louder, less musical)
RULE = "v1"                            # bump when the nudge maths changes

SR, SPL = 44100, 4096                  # the probe was fitted on 44.1 kHz audio, 4096 samples per latent frame
N_FFT = 8192
FMIN, FMAX = 60.0, 2100.0
VOICED_DB = -45.0                      # frames quieter than this (re the loudest) are not guided

_tl = threading.local()                # handler thread: this job's settings (parse)
_active = None                         # MLX thread: (settings, input path) of the running generation
_probe: dict = {}
_targets: dict = {}


# ── settings ───────────────────────────────────────────────────────────────
def parse(raw) -> dict | None:
    """Segments-box JSON → {"strength", "kind", "skip_last"}; None = off (absent, 0, unreadable)."""
    try:
        d = json.loads(raw) if isinstance(raw, str) else raw
        c = d.get(KEY) if isinstance(d, dict) else None
        s = float(c.get("strength", 0)) if isinstance(c, dict) else 0.0
    except Exception:
        return None
    if not s > 0:
        return None
    return {"strength": round(min(s, MAX_STRENGTH), 3),
            "kind": c.get("kind") if c.get("kind") in KINDS else DEFAULT_KIND,
            "skip_last": bool(c.get("skip_last", True)), "applied": False}


def record(cfg: dict) -> dict:
    """The sidecar's gen.pitch_guidance."""
    r = {"strength": cfg["strength"], "gain": cfg["kind"], "skip_last": cfg["skip_last"],
         "probe": cfg.get("probe"), "applied": bool(cfg.get("applied")), "rule": RULE}
    if cfg.get("input"):
        r["input"] = cfg["input"]
    if cfg.get("note"):
        r["note"] = cfg["note"]
    return r


# ── probe ──────────────────────────────────────────────────────────────────
def load_probe() -> dict:
    """The probe's matrices (cached by file stamp). Raises when the file is missing or malformed."""
    st = PROBE.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    if _probe.get("stamp") != stamp:
        d = np.load(PROBE)
        p = {"stamp": stamp, "W": d["W"].astype(np.float32), "b": d["b"].astype(np.float32),
             "G": {k: d["G_" + k].astype(np.float32) for k in KINDS},
             "id": hashlib.sha256(PROBE.read_bytes()).hexdigest()[:12]}
        if p["W"].shape != (12, 256) or any(g.shape != (256, 12) for g in p["G"].values()):
            raise ValueError("probe.npz has the wrong shapes")
        _probe.clear()
        _probe.update(p)
    return _probe


def status() -> tuple[bool, str]:
    """(usable, message): the probe's short hash, or why guidance is off."""
    try:
        return True, load_probe()["id"]
    except Exception as e:  # noqa: BLE001
        why = "file missing" if isinstance(e, FileNotFoundError) else f"unreadable ({e})"
        return False, f"Pitch guidance is unavailable: probe {why} (models/derived/chroma/probe.npz). Renders work without it."


# ── target chroma at the latent frame rate (the trial's chroma_lib) ────────
_F = np.fft.rfftfreq(N_FFT, 1 / SR)
_SEL = (_F >= FMIN) & (_F <= FMAX)
_PC = (np.round(12 * np.log2(_F[_SEL] / 440.0)) + 9).astype(int) % 12      # C = 0
_WIN = np.hanning(N_FFT).astype(np.float32)
_PCM = np.zeros((12, int(_SEL.sum())), np.float32)
_PCM[_PC, np.arange(len(_PC))] = 1.0


def chroma_frames(x: np.ndarray, T: int):
    """mono x (n,) → (energy (T, 12), loudness (T,)); frame i is centred on latent frame i."""
    x = np.pad(x.astype(np.float32), (N_FFT // 2, N_FFT // 2 + T * SPL))
    idx = (np.arange(T) * SPL + SPL // 2)[:, None] + np.arange(N_FFT)[None, :]
    out = np.zeros((T, 12), np.float32)
    for s in range(0, T, 128):
        out[s:s + 128] = (np.abs(np.fft.rfft(x[idx[s:s + 128]] * _WIN, axis=1))[:, _SEL] ** 2) @ _PCM.T
    return out, out.sum(1)


def target(up, path, T: int):
    """(target (T, 12) centred log chroma, weight (T,) 1 = voiced) of the input as the encoder sees it:
    from sample 0, cropped / zero-padded to the render's T latent frames."""
    p = Path(path)
    st = p.stat()
    k = (str(p), st.st_mtime_ns, st.st_size, T)
    if k not in _targets:
        a = up.read_audio_any(str(p)).mean(0)[: T * SPL]
        energy, loud = chroma_frames(np.pad(a, (0, T * SPL - a.shape[-1])), T)
        rel = energy / (energy.sum(1, keepdims=True) + 1e-12)
        y = np.log(rel + 1e-3)
        tgt = (y - y.mean(1, keepdims=True)).astype(np.float32)
        w = (10 * np.log10(loud / (loud.max() + 1e-12) + 1e-12) > VOICED_DB).astype(np.float32)
        while len(_targets) >= 4:
            _targets.pop(next(iter(_targets)))
        _targets[k] = (tgt, w)
    return _targets[k]


# ── MLX side ───────────────────────────────────────────────────────────────
class _Guided:
    """`model_fn` with the nudge added to its denoised estimate (module doc). Step i = call i."""

    def __init__(self, up, inner, tgt, w, probe, cfg, steps: int):
        mx = up.mx
        self.mx, self.inner = mx, inner
        self.__code__, self.__closure__ = getattr(inner, "__code__", None), getattr(inner, "__closure__", None)
        self.W, self.b = mx.array(probe["W"]), mx.array(probe["b"])[:, None]
        self.G = mx.array(probe["G"][cfg["kind"]])
        self.tgt, self.w = mx.array(np.ascontiguousarray(tgt.T)), mx.array(w)[None, :]
        self.lam = cfg["strength"]
        self.last = steps - 1 if cfg["skip_last"] else steps        # steps i < last are nudged
        self.i = 0

    def __call__(self, x, t):
        mx = self.mx
        v = self.inner(x, t)
        i, self.i = self.i, self.i + 1
        if i >= self.last:
            return v
        f32 = mx.float32
        tc, vf = t[0].astype(f32), v.astype(f32)
        z = x.astype(f32) - tc * vf                                   # the sampler's denoised estimate
        err = (self.tgt - (self.W @ z[0] + self.b)) * self.w           # (12, T): target − probe reading
        corr = self.lam * (self.G @ err)                               # (256, T)
        return (vf - corr[None] / tc).astype(v.dtype)                  # denoised' = denoised + corr


def _guided(up, model_fn, x, sigmas):
    """model_fn wrapped for this generation, or the plain one (note recorded) when it can't be."""
    cfg, path = _active
    try:
        if not path:
            raise RuntimeError("no input audio (Inpaint or Audio → audio)")
        probe = load_probe()
        cfg["probe"] = probe["id"]
        tgt, w = target(up, path, x.shape[-1])
        if not w.any():
            raise RuntimeError("the input is silent")
        fn = _Guided(up, model_fn, tgt, w, probe, cfg, int(sigmas.shape[0]) - 1)
        cfg["applied"] = True
        return fn
    except Exception as e:  # noqa: BLE001  never lose a render over the guidance
        cfg["note"] = f"{type(e).__name__}: {e}"
        print(f"[chroma_guide] not applied: {cfg['note']}", flush=True)
        return model_fn


def current() -> dict | None:
    """This handler thread's settings (studio.py's mlx_call hook reads it before dispatching)."""
    return getattr(_tl, "cfg", None)


@contextlib.contextmanager
def active(cfg: dict | None, bound=None):
    """On the MLX thread: make `cfg` visible to the sampler hook, with the render's input audio
    (the Inpaint reference, else the a2a guide: never both, segments.wire refuses that job)."""
    global _active
    _active = None
    if cfg:
        a = bound.arguments if bound is not None else {}
        path = a.get("inpaint_audio_path") or a.get("a2a_audio_path")
        cfg["input"] = None if not path else "inpaint" if a.get("inpaint_audio_path") else "audio-to-audio"
        _active = (cfg, path)
    try:
        yield
    finally:
        _active = None


# ── studio wiring ──────────────────────────────────────────────────────────
def wire(demo) -> None:
    """Hook everything up. Call after segments.wire (our handler wrapper must sit outside it: the
    segments box is then the last argument), before launch."""
    import gradio as gr
    import library
    import sa3_gradio as up

    orig_sample = up.sample_flow_pingpong

    def sample(model_fn, x, sigmas, *a, **kw):
        if _active is not None:
            model_fn = _guided(up, model_fn, x, sigmas)
        return orig_sample(model_fn, x, sigmas, *a, **kw)
    up.sample_flow_pingpong = sample

    orig_rec = library.gen_record

    def gen_record(*a, **kw):
        g = orig_rec(*a, **kw)
        cfg = current()
        if cfg:
            g["pitch_guidance"] = record(cfg)
        return g
    library.gen_record = gen_record

    for bf in demo.fns.values():
        if bf.name not in ("generate", "promote", "pregen"):
            continue
        inner = bf.fn

        @functools.wraps(inner)
        def wrapped(*a, _inner=inner):
            _tl.cfg = parse(a[-1]) if a else None
            if _tl.cfg and not status()[0]:
                try:
                    gr.Warning(status()[1])
                except Exception:  # noqa: BLE001  a toast must never fail a render
                    pass
            try:
                return _inner(*a)
            finally:
                _tl.cfg = None
        bf.fn = wrapped
    _install_route(library)


def _install_route(library) -> None:
    from fastapi.responses import JSONResponse
    from gradio import routes

    def chroma_get(name: str = ""):
        ok, msg = status()
        out = {"ok": ok, "message": None if ok else msg, "probe": msg if ok else None, "strength": None}
        if name:                                   # a render's saved setting ("settings" button)
            try:
                g = json.loads(library._sidecar(library._audio_path(name)).read_text()).get("gen") or {}
                out["strength"] = float((g.get("pitch_guidance") or {}).get("strength") or 0)
            except Exception:
                pass
        return JSONResponse(out)

    orig = routes.App.create_app

    def create_app(*a, **kw):
        app = orig(*a, **kw)
        app.add_api_route("/sa3/chroma", chroma_get, methods=["GET"])
        ours = [r for r in app.router.routes if getattr(r, "path", "").startswith("/sa3/")]
        app.router.routes[:] = ours + [r for r in app.router.routes if r not in ours]
        return app
    routes.App.create_app = staticmethod(create_app)
