"""
lam_engine_torch.py
===================
GPU-batched LAM dynamics (PyTorch) with a transparent NumPy fallback.

The dynamics of the paper is the asynchronous exact-field rule of Algorithm 1
(:func:`iterate_async_batched`, :func:`iterate_async_auto`), started for
retrieval from the cue-driven seed (:func:`cue_seed_batched`). The synchronous
functions (``*_parallel_*``) implement the variant compared in Appendix G.

Runs unmodified on CPU-only machines (the NumPy fallback path, `*_numpy` functions)
and on a CUDA GPU when available.
"""

from __future__ import annotations

import logging

import numpy as np

from config import DEVICE, SITE_CHUNK

_DEFAULT_CHUNK = SITE_CHUNK if SITE_CHUNK is not None else 16

logger = logging.getLogger(__name__)

try:
    import torch

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------
def torch_available() -> bool:
    return _HAS_TORCH


def _resolve_torch_device(device: str) -> str | None:
    if not _HAS_TORCH:
        return None
    if device == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu" if device == "cuda" else device


def to_xi_tensor(xi: np.ndarray, device: str = DEVICE):
    """Move a (P,L,N) int8 memory tensor to the device as float32 (+-1)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch not available.")
    return torch.as_tensor(xi, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Batched one-step parallel dynamics (GPU / CPU Torch)
# ---------------------------------------------------------------------------
def one_step_parallel_batched(
    xi_t, sigma_t, site_chunk: int = _DEFAULT_CHUNK, mode: str = "cavity"
):
    """One synchronous parallel update of B states. Returns (B,L,N) float32 +-1.

    mode="cavity": Eq. (local-field) cavity rule used throughout the paper.
    mode="exact": exact single-flip energy gradient of the pairwise Hamiltonian.
    """
    if mode not in ("cavity", "exact"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'cavity' or 'exact'.")

    P, L, N = xi_t.shape
    binomL2 = L * (L - 1) / 2.0

    # Full overlaps m[b,p,a] = <xi[p,a], sigma[b,a]> / N
    m = torch.einsum("pln,bln->bpl", xi_t, sigma_t) / N  # (B,P,L)
    if mode == "exact":
        rowsum_full = m.sum(dim=2, keepdim=True)  # (B,P,1)
        G_full = rowsum_full - m  # (B,P,L)
        E2_shifted = (
            0.5 * N * (rowsum_full[:, :, 0] ** 2 - (m * m).sum(dim=2)) - N * binomL2
        ).unsqueeze(-1)  # (B,P,1)

    new_sigma = torch.empty_like(sigma_t)
    for s in range(0, N, site_chunk):
        e = min(s + site_chunk, N)
        xi_c = xi_t[:, :, s:e]  # (P,L,C)
        sig_c = sigma_t[:, :, s:e]  # (B,L,C)
        prod = xi_c.unsqueeze(0) * sig_c.unsqueeze(1)  # (B,P,L,C)

        if mode == "cavity":
            mhat = m.unsqueeze(-1) - prod / N  # (B,P,L,C)
            rowsum = mhat.sum(dim=2, keepdim=True)  # (B,P,1,C)
            F = rowsum - mhat  # (B,P,L,C)
            sum_m = rowsum[:, :, 0, :]  # (B,P,C)
            sum_m2 = (mhat * mhat).sum(dim=2)  # (B,P,C)
            Ehat = 0.5 * N * (sum_m**2 - sum_m2) - N * binomL2  # (B,P,C)
            S = (prod * F).sum(dim=2)  # (B,P,C)

        for a in range(L):
            prod_a = prod[:, :, a, :]  # (B,P,C)
            if mode == "cavity":
                Fa = F[:, :, a, :]
                arg = Ehat + (S - prod_a * Fa)
            else:
                Fa = G_full[:, :, a].unsqueeze(-1)
                arg = E2_shifted - prod_a * Fa
            mx = arg.amax(dim=1, keepdim=True)  # (B,1,C)
            w = torch.exp(arg - mx) * torch.sinh(xi_c[:, a, :].unsqueeze(0) * Fa)
            Hs = w.sum(dim=1)  # (B,C)
            sgn = torch.sign(Hs)
            sgn[sgn == 0] = 1.0
            new_sigma[:, a, s:e] = sgn
    return new_sigma


# ---------------------------------------------------------------------------
# Cue-driven seed of the unknown layers
# ---------------------------------------------------------------------------
def cue_seed_batched(xi_t, cue_t, known_layers):
    """Cue-driven seed for the UNKNOWN layers (batched, GPU)."""
    P, L, N = xi_t.shape
    binomL2 = L * (L - 1) / 2.0
    known = list(known_layers)
    unknown = [a for a in range(L) if a not in known]

    m = torch.einsum("pln,bln->bpl", xi_t, cue_t) / N  # (B,P,L)
    mask = torch.zeros(L, dtype=m.dtype, device=m.device)
    mask[known] = 1.0
    m = m * mask.view(1, 1, L)  # zero unknown overlaps
    sum_m = m.sum(dim=2)  # (B,P)
    sum_m2 = (m * m).sum(dim=2)
    Ehat = 0.5 * N * (sum_m**2 - sum_m2) - N * binomL2  # (B,P)
    F = m.sum(dim=2, keepdim=True) - m  # (B,P,L)
    mx = Ehat.amax(dim=1, keepdim=True)  # (B,1)
    w = torch.exp(Ehat - mx)  # (B,P)

    out = cue_t.clone()
    for a in unknown:
        coeff = w * torch.sinh(F[:, :, a])  # (B,P)
        H = torch.einsum("bp,pn->bn", coeff, xi_t[:, a, :])  # (B,N)
        s = torch.sign(H)
        s = torch.where(s == 0, torch.ones_like(s), s)
        out[:, a, :] = s
    return out


def cue_seed_numpy(xi: np.ndarray, cue: np.ndarray, known_layers):
    """NumPy version of cue_seed_batched."""
    P, L, N = xi.shape
    binomL2 = L * (L - 1) / 2.0
    known = list(known_layers)
    unknown = [a for a in range(L) if a not in known]
    xf = xi.astype(np.float64)
    m = np.einsum("pln,bln->bpl", xf, cue.astype(np.float64)) / N
    mask = np.zeros(L)
    mask[known] = 1.0
    m = m * mask.reshape(1, 1, L)
    sum_m = m.sum(2)
    sum_m2 = (m * m).sum(2)
    Ehat = 0.5 * N * (sum_m**2 - sum_m2) - N * binomL2
    F = m.sum(2, keepdims=True) - m
    w = np.exp(Ehat - Ehat.max(axis=1, keepdims=True))
    out = cue.copy().astype(np.int8)
    for a in unknown:
        coeff = w * np.sinh(F[:, :, a])
        H = coeff @ xf[:, a, :]
        s = np.sign(H).astype(np.int8)
        s[s == 0] = 1
        out[:, a, :] = s
    return out


# ---------------------------------------------------------------------------
# Iterated parallel dynamics & fixed-point relaxation (with cue clamping)
# ---------------------------------------------------------------------------
def iterate_parallel_batched(
    xi_t,
    sigma_t,
    n_steps: int,
    site_chunk: int = _DEFAULT_CHUNK,
    clamp_layers=None,
    mode: str = "cavity",
):
    """Apply n_steps batched parallel updates."""
    s = sigma_t
    cue = None
    if clamp_layers:
        clamp_layers = list(clamp_layers)
        cue = sigma_t[:, clamp_layers, :].clone()
    for _ in range(n_steps):
        s = one_step_parallel_batched(xi_t, s, site_chunk=site_chunk, mode=mode)
        if clamp_layers:
            s[:, clamp_layers, :] = cue
    return s


def relax_parallel_batched(
    xi_t,
    sigma_t,
    max_steps: int = 20,
    site_chunk: int = _DEFAULT_CHUNK,
    clamp_layers=None,
    mode: str = "cavity",
):
    """Iterate synchronous updates until fixed point or max_steps.

    Returns (final_states, steps_used, converged_mask).
    """
    B = sigma_t.shape[0]
    clamp = list(clamp_layers) if clamp_layers else None
    cue = sigma_t[:, clamp, :].clone() if clamp else None
    s = sigma_t.clone()
    steps = torch.zeros(B, dtype=torch.int32, device=sigma_t.device)
    done = torch.zeros(B, dtype=torch.bool, device=sigma_t.device)
    for t in range(1, max_steps + 1):
        act = (~done).nonzero(as_tuple=False).flatten()
        if act.numel() == 0:
            break
        nxt = one_step_parallel_batched(xi_t, s[act], site_chunk=site_chunk, mode=mode)
        if clamp:
            nxt[:, clamp, :] = cue[act]
        same = (nxt == s[act]).flatten(1).all(dim=1)
        s[act] = nxt
        steps[act[~same]] = t
        done[act[same]] = True
    return s, steps, done


# ---------------------------------------------------------------------------
# NumPy fallback (loops states through the reference field)
# ---------------------------------------------------------------------------
def iterate_parallel_batched_numpy(
    xi: np.ndarray,
    sigma_batch: np.ndarray,
    n_steps: int,
    clamp_layers=None,
    mode: str = "cavity",
) -> np.ndarray:
    """CPU fallback: (B,L,N) int8 -> (B,L,N) int8 after n_steps parallel steps."""
    from lam_engine import one_step_parallel

    clamp_layers = list(clamp_layers) if clamp_layers else None
    out = np.empty_like(sigma_batch, dtype=np.int8)
    for b in range(sigma_batch.shape[0]):
        s = sigma_batch[b].astype(np.int8)
        cue = s[clamp_layers].copy() if clamp_layers else None
        for _ in range(n_steps):
            s = one_step_parallel(xi, s, mode=mode)
            if clamp_layers:
                s[clamp_layers] = cue
        out[b] = s
    return out


def relax_parallel_batched_numpy(
    xi: np.ndarray,
    sigma_batch: np.ndarray,
    max_steps: int = 20,
    clamp_layers=None,
    mode: str = "cavity",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU fallback fixed-point relaxation matching relax_parallel_batched."""
    from lam_engine import one_step_parallel

    B = sigma_batch.shape[0]
    clamp = list(clamp_layers) if clamp_layers else None
    out = sigma_batch.copy().astype(np.int8)
    steps = np.zeros(B, dtype=np.int32)
    done = np.zeros(B, dtype=bool)
    for b in range(B):
        s = out[b]
        cue = s[clamp].copy() if clamp else None
        for t in range(1, max_steps + 1):
            nxt = one_step_parallel(xi, s, mode=mode)
            if clamp:
                nxt[clamp] = cue
            if np.array_equal(nxt, s):
                done[b] = True
                break
            s = nxt
            steps[b] = t
        out[b] = s
    return out, steps, done


# ---------------------------------------------------------------------------
# Asynchronous exact-field dynamics (Algorithm 1 of the paper)
# ---------------------------------------------------------------------------
def _pairs(m):
    """sum_{b<c} m^b m^c along the last axis."""
    s = m.sum(-1)
    return 0.5 * (s * s - (m * m).sum(-1))


def exact_field_all(xi_t, sigma_t, site_chunk: int = _DEFAULT_CHUNK):
    """Exact single-flip fields h_i^a of every neuron, all from the same state.

    Returns (B,L,N) float32, each field up to a positive per-(trial, site) factor,
    which leaves its sign unchanged.
    """
    _, L, N = xi_t.shape
    m = torch.einsum("pln,bln->bpl", xi_t, sigma_t) / N
    NQ = N * _pairs(m)
    G = m.sum(-1, keepdim=True) - m
    h = torch.empty_like(sigma_t)
    for s in range(0, N, site_chunk):
        e = min(s + site_chunk, N)
        xi_c = xi_t[:, :, s:e]
        x = xi_c.unsqueeze(0) * sigma_t[:, :, s:e].unsqueeze(1)
        for a in range(L):
            Ga = G[:, :, a].unsqueeze(-1)
            arg = NQ.unsqueeze(-1) - x[:, :, a, :] * Ga
            mx = arg.amax(dim=1, keepdim=True)
            w = torch.exp(arg - mx) * torch.sinh(xi_c[:, a, :].unsqueeze(0) * Ga)
            h[:, a, s:e] = w.sum(dim=1)
    return h


def one_step_static_batched(xi_t, sigma_t, site_chunk: int = _DEFAULT_CHUNK):
    """sign of the exact field at every neuron, all evaluated on the same state
    (ties keep the current value). Its overlap with a stored configuration is the
    one-step overlap m^(1) of the theory; it is a static quantity, not a dynamics."""
    h = exact_field_all(xi_t, sigma_t, site_chunk)
    return torch.where(h > 0, 1.0, torch.where(h < 0, -1.0, sigma_t))


def iterate_async_batched(
    xi_t,
    sigma_t,
    n_steps: int,
    clamp_layers=None,
    seed: int = 0,
    return_info: bool = False,
):
    """Algorithm 1 for a batch of B trials: at most ``n_steps`` asynchronous sweeps
    of the exact-field dynamics.

    One sweep visits every neuron of the free layers once, in a random order drawn
    per sweep and shared by the batch; clamped layers never move; ties keep the
    current value; a trial stops at the first sweep without flips. Overlaps, their
    sums and the pair energies are updated in O(P) per flip and recomputed at the
    start of every sweep. Returns the final (B,L,N) state and, if ``return_info``,
    the per-trial number of sweeps with a flip and the converged flag.
    """
    _, L, N = xi_t.shape
    B = sigma_t.shape[0]
    clamp = set(clamp_layers or [])
    free = [a for a in range(L) if a not in clamp]
    neurons = torch.tensor([(a, i) for a in free for i in range(N)], dtype=torch.long)
    s = sigma_t.clone()
    gen = torch.Generator().manual_seed(int(seed))
    done = torch.zeros(B, dtype=torch.bool, device=s.device)
    sweeps = torch.zeros(B, dtype=torch.int32, device=s.device)
    for t in range(1, n_steps + 1):
        m = torch.einsum("pln,bln->bpl", xi_t, s) / N
        S = m.sum(-1)
        NQ = N * _pairs(m)
        changed = torch.zeros(B, dtype=torch.bool, device=s.device)
        order = neurons[torch.randperm(len(neurons), generator=gen)]
        for a, i in order.tolist():
            xa = xi_t[:, a, i]
            sa = s[:, a, i]
            G = S - m[:, :, a]
            arg = NQ - (xa.unsqueeze(0) * sa.unsqueeze(1)) * G
            mx = arg.amax(dim=1, keepdim=True)
            h = (torch.exp(arg - mx) * torch.sinh(xa.unsqueeze(0) * G)).sum(1)
            new = torch.where(h > 0, 1.0, torch.where(h < 0, -1.0, sa))
            fl = (new != sa) & ~done
            if bool(fl.any()):
                idx = fl.nonzero().flatten()
                d = (2.0 / N) * new[idx].unsqueeze(1) * xa.unsqueeze(0)
                NQ[idx] += N * d * G[idx]
                m[idx, :, a] += d
                S[idx] += d
                s[idx, a, i] = new[idx]
                changed |= fl
        sweeps[changed] = t
        done |= ~changed
        if bool(done.all()):
            break
    if return_info:
        return s, sweeps, done
    return s


def iterate_async_auto(
    xi: np.ndarray,
    sigma_batch: np.ndarray,
    n_steps: int,
    clamp_layers=None,
    device: str = DEVICE,
    seed: int = 0,
    return_info: bool = False,
):
    """Algorithm 1 on CUDA/CPU PyTorch if available, else the NumPy reference
    :func:`lam_engine.relax_async` trial by trial. Returns (B,L,N) int8 (and, if
    ``return_info``, sweeps with a flip and converged flags as NumPy arrays)."""
    dev = _resolve_torch_device(device)
    if dev is not None:
        xi_t = to_xi_tensor(xi, device=dev)
        sig_t = torch.as_tensor(sigma_batch, dtype=torch.float32, device=dev)
        out, sw, dn = iterate_async_batched(
            xi_t, sig_t, n_steps, clamp_layers=clamp_layers, seed=seed, return_info=True
        )
        out = out.cpu().numpy().astype(np.int8)
        if return_info:
            return out, sw.cpu().numpy().astype(np.int32), dn.cpu().numpy().astype(bool)
        return out
    from lam_engine import relax_async

    L = xi.shape[1]
    clamp = set(clamp_layers or [])
    free = [a for a in range(L) if a not in clamp]
    rng = np.random.default_rng(seed)
    B = sigma_batch.shape[0]
    out = np.empty_like(sigma_batch, dtype=np.int8)
    sw = np.zeros(B, dtype=np.int32)
    dn = np.zeros(B, dtype=bool)
    for b in range(B):
        out[b], sw[b], dn[b] = relax_async(
            xi, sigma_batch[b], free_layers=free, max_sweeps=n_steps, rng=rng
        )
    if return_info:
        return out, sw, dn
    return out


def one_step_static_auto(
    xi: np.ndarray,
    sigma_batch: np.ndarray,
    device: str = DEVICE,
    site_chunk: int = _DEFAULT_CHUNK,
) -> np.ndarray:
    """One-step overlap states (exact field, ties keep the current value)."""
    dev = _resolve_torch_device(device)
    if dev is not None:
        xi_t = to_xi_tensor(xi, device=dev)
        sig_t = torch.as_tensor(sigma_batch, dtype=torch.float32, device=dev)
        return (
            one_step_static_batched(xi_t, sig_t, site_chunk)
            .cpu()
            .numpy()
            .astype(np.int8)
        )
    from lam_engine import compute_local_field

    out = np.empty_like(sigma_batch, dtype=np.int8)
    for b in range(sigma_batch.shape[0]):
        H = compute_local_field(xi, sigma_batch[b], mode="exact")
        out[b] = np.where(H > 0, 1, np.where(H < 0, -1, sigma_batch[b])).astype(np.int8)
    return out


# ---------------------------------------------------------------------------
# Unified entry points: dispatch to GPU or NumPy transparently
# ---------------------------------------------------------------------------
def iterate_parallel_auto(
    xi: np.ndarray,
    sigma_batch: np.ndarray,
    n_steps: int,
    clamp_layers=None,
    device: str = DEVICE,
    site_chunk: int = _DEFAULT_CHUNK,
    mode: str = "cavity",
) -> np.ndarray:
    """Run batched dynamics on CUDA/CPU PyTorch if available, else pure NumPy."""
    dev = _resolve_torch_device(device)
    if dev is not None:
        xi_t = to_xi_tensor(xi, device=dev)
        sig_t = torch.as_tensor(sigma_batch, dtype=torch.float32, device=dev)
        out_t = iterate_parallel_batched(
            xi_t,
            sig_t,
            n_steps,
            site_chunk=site_chunk,
            clamp_layers=clamp_layers,
            mode=mode,
        )
        return out_t.cpu().numpy().astype(np.int8)
    return iterate_parallel_batched_numpy(
        xi, sigma_batch, n_steps, clamp_layers=clamp_layers, mode=mode
    )


def relax_parallel_auto(
    xi: np.ndarray,
    sigma_batch: np.ndarray,
    max_steps: int = 20,
    clamp_layers=None,
    device: str = DEVICE,
    site_chunk: int = _DEFAULT_CHUNK,
    mode: str = "cavity",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run fixed-point relaxation on CUDA/CPU PyTorch if available, else pure NumPy."""
    dev = _resolve_torch_device(device)
    if dev is not None:
        xi_t = to_xi_tensor(xi, device=dev)
        sig_t = torch.as_tensor(sigma_batch, dtype=torch.float32, device=dev)
        out_t, steps_t, done_t = relax_parallel_batched(
            xi_t,
            sig_t,
            max_steps=max_steps,
            site_chunk=site_chunk,
            clamp_layers=clamp_layers,
            mode=mode,
        )
        return (
            out_t.cpu().numpy().astype(np.int8),
            steps_t.cpu().numpy().astype(np.int32),
            done_t.cpu().numpy().astype(bool),
        )
    return relax_parallel_batched_numpy(
        xi, sigma_batch, max_steps=max_steps, clamp_layers=clamp_layers, mode=mode
    )


def cue_seed_auto(
    xi: np.ndarray, cue: np.ndarray, known_layers, device: str = DEVICE
) -> np.ndarray:
    """Dispatches cue_seed_batched (GPU/Torch) or cue_seed_numpy (CPU)."""
    dev = _resolve_torch_device(device)
    if dev is not None:
        xi_t = to_xi_tensor(xi, device=dev)
        cue_t = torch.as_tensor(cue, dtype=torch.float32, device=dev)
        return cue_seed_batched(xi_t, cue_t, known_layers).cpu().numpy().astype(np.int8)
    return cue_seed_numpy(xi, cue, known_layers)


# ---------------------------------------------------------------------------
# Unit test
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from lam_engine import one_step_parallel

    rng = np.random.default_rng(0)
    for P, L, N in [(20, 2, 32), (50, 2, 64), (30, 3, 48), (25, 4, 40)]:
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, L, N))
        B = 7
        sig0 = rng.choice(np.array([-1, 1], dtype=np.int8), size=(B, L, N))
        ref = np.stack([one_step_parallel(xi, sig0[b]) for b in range(B)])

        if _HAS_TORCH:
            xi_t = to_xi_tensor(xi, device="cpu")
            sig_t = torch.as_tensor(sig0, dtype=torch.float32)
            got = (
                one_step_parallel_batched(xi_t, sig_t, site_chunk=8)
                .cpu()
                .numpy()
                .astype(np.int8)
            )
            ok = np.array_equal(got, ref)
            print(f"[torch ] P={P} L={L} N={N}: match={ok}")
            assert ok, "GPU batched dynamics disagree with reference!"
        got_np = iterate_parallel_batched_numpy(xi, sig0, n_steps=1)
        ok_np = np.array_equal(got_np, ref)
        print(f"[numpy ] P={P} L={L} N={N}: match={ok_np}")
        assert ok_np
    print("All dynamics-equivalence checks passed (CPU + GPU-if-available).")
