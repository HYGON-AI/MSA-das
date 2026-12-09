"""MSA128 FP8 64:4 V0 layout probe.

One wave computes 16 heads x 32 tokens x 128 dim with the tp8 fp8 building blocks
(MLS b8 + DS_READ b8 + mmac_f32_16x16x32_fp8_fp8) and dumps raw per-lane registers.

Checks:
  S  : s_reg tile n, lane, vec  -> (head = lane & 15, token = (lane >> 4) * 8 + n * 4 + vec)
  P8 : [tile0 4B, tile1 4B] == fp8(S * p_mul) of tokens (lane >> 4) * 8 + 0..7
  O  : o tile (c, t, md), lane, vec -> (head = lane & 15, dim = c*64 + t*32 + (lane >> 4)*8 + 2*vec + md),
       checked against P8 @ V (raw layout is discovered on failure)
  nm_filter: rows >= n_valid filled with NaN must not leak into O.

Usage: python tests/msa_test/test_msa128_fp8_v0_layout.py
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import ctypes
import os
import subprocess
import sys

import torch
from msa_test_utils import msa_gfx938_available

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(HERE, "v0_layout_kernel.cpp")
BUILD_DIR = "/tmp/msa_fp8_v0"
LIB = os.path.join(BUILD_DIR, "libv0.so")

AICC_FLAGS = [
    "-x", "hip", "-O3", "-std=c++20", "-fPIC", "-shared", "--offload-arch=gfx938",
    "-mcode-object-version=5",
    "-mllvm=-support-768-vgprs=true",
    "-mllvm=-disable-machine-sink",
    "-mllvm=-disable-code-sink",
    "-mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false",
    "-mllvm=-allow-gvn-convergent-call=true",
    "-mllvm=-disallow-uniform-vmed3-combine=true",
    "-mllvm=-hcu-pre-emit-load-store-opt=false",
    "-mllvm=-amdgpu-early-inline-all=true",
    "-mllvm=-amdgpu-function-calls=false",
    "-fno-finite-math-only", "-w",
]

H, T, D = 16, 32, 128
H_KV = 4
KV_STRIDE = H_KV * D  # bytes per token row in [tokens, h_kv, d] fp8 cache
FP8 = torch.float8_e4m3fn
FP8_NAN = 0x7F


def build():
    os.makedirs(BUILD_DIR, exist_ok=True)
    cmd = ["aicc", *AICC_FLAGS,
           "-I", os.path.join(ROOT, "csrc/gfx93/prefill/sparse/dsa_mls/legacy/include"),
           "-I", os.path.join(ROOT, "csrc"),
           SRC, "-o", LIB]
    # Do not let the exception chain print the full AICC command line; report
    # only what is needed to locate the failure.
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"v0 layout probe: AICC failed (exit {exc.returncode}); "
            f"source={os.path.basename(SRC)}, build dir={BUILD_DIR}"
        ) from None
    lib = ctypes.CDLL(LIB)
    lib.msa128_fp8_v0_launch.restype = ctypes.c_int
    lib.msa128_fp8_v0_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def f8(x_u8):
    return x_u8.view(FP8).float()


def run(lib, q_u8, kv_k_u8, kv_v_u8, kvh, n_valid, use_nm, p_mul):
    dev = q_u8.device
    s_out = torch.full((2, 64, 4), float("nan"), device=dev)
    p_out = torch.zeros((64, 2), dtype=torch.int32, device=dev)
    o_out = torch.full((2, 2, 2, 64, 4), float("nan"), device=dev)
    k_ptr = kv_k_u8.data_ptr() + kvh * D
    v_ptr = kv_v_u8.data_ptr() + kvh * D
    torch.cuda.synchronize()
    err = lib.msa128_fp8_v0_launch(q_u8.data_ptr(), k_ptr, v_ptr, KV_STRIDE, n_valid, int(use_nm),
                                   float(p_mul), s_out.data_ptr(), p_out.data_ptr(), o_out.data_ptr())
    assert err == 0, f"hip error {err}"
    return s_out.cpu(), p_out.cpu(), o_out.cpu()


def hyp_s_to_matrix(s_raw):
    """s_raw [2, 64, 4] -> S [16 heads, 32 tokens] using hypothesis mapping."""
    S = torch.full((H, T), float("nan"))
    for n in range(2):
        for lane in range(64):
            for v in range(4):
                S[lane & 15, (lane >> 4) * 8 + n * 4 + v] = s_raw[n, lane, v]
    return S


def p_bytes_to_matrix(p_raw):
    """p_raw [64, 2] int32 -> P8 bytes [16, 32] uint8, slot j -> token (lane >> 4) * 8 + j."""
    b = p_raw.contiguous().view(torch.uint8).view(64, 8)
    P = torch.zeros((H, T), dtype=torch.uint8)
    for lane in range(64):
        for j in range(8):
            P[lane & 15, (lane >> 4) * 8 + j] = b[lane, j]
    return P


def make_inputs(gen, n_valid, nan_tail):
    q = (torch.randn(H, D, generator=gen) * 1.5).to(FP8).view(torch.uint8)
    kv_k = (torch.randn(T, H_KV, D, generator=gen) * 1.5).to(FP8).view(torch.uint8)
    kv_v = (torch.randn(T, H_KV, D, generator=gen) * 1.5).to(FP8).view(torch.uint8)
    if nan_tail and n_valid < T:
        kv_k[n_valid:] = FP8_NAN
        kv_v[n_valid:] = FP8_NAN
    return q, kv_k, kv_v


def probe_s_mapping(lib, dev):
    """S[h, t] = t + 32 h exactly; decode (h, t) from every raw slot."""
    q = torch.zeros(H, D)
    k = torch.zeros(T, H_KV, D)
    kvh = 2
    q[:, 5] = 1.0
    q[:, 70] = torch.arange(H).float()
    q[:, 127] = 1.0
    k[:, kvh, 5] = (torch.arange(T) % 16).float()
    k[:, kvh, 70] = 32.0
    k[:, kvh, 127] = (16 * (torch.arange(T) // 16)).float()
    q8 = q.to(FP8).view(torch.uint8).to(dev)
    k8 = k.to(FP8).view(torch.uint8).to(dev)
    s_raw, _, _ = run(lib, q8, k8, k8, kvh, T, False, 0.0)
    bad = 0
    table = [[None] * 4 for _ in range(2)]
    for n in range(2):
        for lane in range(64):
            for v in range(4):
                val = s_raw[n, lane, v].item()
                code = int(round(val))
                h, t = code // 32, code % 32
                exp_h, exp_t = lane & 15, (lane >> 4) * 8 + n * 4 + v
                if abs(val - code) > 0 or (h, t) != (exp_h, exp_t):
                    bad += 1
                if lane in (0, 16, 32, 48) and table[n][v] is None:
                    table[n][v] = []
                if lane in (0, 16, 32, 48):
                    table[n][v].append(t)
    print("[probe S] token of (tile n, vec) for lane groups 0/16/32/48:")
    for n in range(2):
        print(f"  n={n}: " + "  ".join(f"v{v}->{table[n][v]}" for v in range(4)))
    print(f"[probe S] mismatches vs hypothesis: {bad}/512")
    return bad == 0


def discover(raw_vals, ref, label):
    """Map each raw value to its nearest ref position; report uniqueness."""
    flat = ref.flatten()
    pos = []
    ambiguous = 0
    for val in raw_vals.flatten().tolist():
        d = (flat - val).abs()
        best = torch.topk(d, 2, largest=False)
        tol = 1e-3 * max(1.0, abs(val))
        if best.values[0] > tol or best.values[1] <= tol:
            ambiguous += 1
            pos.append(None)
        else:
            pos.append(divmod(best.indices[0].item(), ref.shape[1]))
    print(f"[{label}] discovery: {len(pos) - ambiguous} unique / {ambiguous} ambiguous-or-missing")
    return pos


def check_case(lib, dev, name, n_valid, use_nm, nan_tail, kvh, seed, p_mul=1.0 / 16):
    gen = torch.Generator().manual_seed(seed)
    q8, k8, v8 = make_inputs(gen, n_valid, nan_tail)
    s_raw, p_raw, o_raw = run(lib, q8.to(dev), k8.to(dev), v8.to(dev), kvh, n_valid, use_nm, p_mul)

    qf = f8(q8)
    kf = f8(k8[:, kvh].contiguous())
    vf = f8(v8[:, kvh].contiguous())
    ok = True

    # ---- S ----
    S = hyp_s_to_matrix(s_raw)
    S_ref = qf @ kf.T
    valid = torch.arange(T) < n_valid
    s_err = (S[:, valid] - S_ref[:, valid]).abs().max().item()
    s_ok = s_err <= 1e-3 * S_ref[:, valid].abs().max().item()
    tail = S[:, ~valid]
    tail_desc = "none" if tail.numel() == 0 else (
        f"zeros={int((tail == 0).sum())} nan={int(tail.isnan().sum())} other={int(((tail != 0) & ~tail.isnan()).sum())}")
    print(f"[{name}] S valid max_abs_err={s_err:.3e} ok={s_ok}; invalid cols: {tail_desc}")
    ok &= s_ok
    if not s_ok and n_valid == T:
        discover(s_raw, S_ref, f"{name} S")

    # ---- P8 ----
    P8 = p_bytes_to_matrix(p_raw)
    P_host = torch.where(valid[None, :], S * p_mul, torch.zeros_like(S))
    P8_host = P_host.to(FP8).view(torch.uint8)
    p_mismatch = int((P8 != P8_host).sum())
    if p_mismatch:
        diff = (f8(P8) - f8(P8_host)).abs().max().item()
        print(f"[{name}] P8 byte mismatches={p_mismatch}/512 (max value diff {diff:.3e})")
    else:
        print(f"[{name}] P8 bytes identical to torch e4m3fn RNE (512/512)")
    ok &= p_mismatch == 0

    # ---- O ----
    O_ref = f8(P8)[:, valid] @ vf[valid]
    O = torch.full((H, D), float("nan"))
    for c in range(2):
        for t in range(2):
            for md in range(2):
                for lane in range(64):
                    for v in range(4):
                        d = c * 64 + t * 32 + (lane >> 4) * 8 + 2 * v + md
                        O[lane & 15, d] = o_raw[c, t, md, lane, v]
    o_err = (O - O_ref).abs().max().item()
    o_ok = bool(torch.isfinite(O).all()) and o_err <= 1e-3 * max(1.0, O_ref.abs().max().item())
    print(f"[{name}] O hyp(dim = c*64 + t*32 + (lane>>4)*8 + 2*v + md) max_abs_err={o_err:.3e} "
          f"finite={bool(torch.isfinite(O).all())} ok={o_ok}")
    if not o_ok and bool(torch.isfinite(o_raw).all()):
        pos = discover(o_raw, O_ref, f"{name} O")
        print(f"[{name}] O discovered (head, dim) for tile (c,t,md)=(0,0,0), lanes 0/16/32/48, vec 0..3:")
        for lane in (0, 16, 32, 48):
            row = [pos[(lane * 4) + v] for v in range(4)]
            print(f"    lane {lane:2d}: {row}")
        print(f"[{name}] tile (0,0,1) lane 0: {[pos[64 * 4 + v] for v in range(4)]}; "
              f"tile (0,1,0) lane 0: {[pos[2 * 64 * 4 + v] for v in range(4)]}; "
              f"tile (1,0,0) lane 0: {[pos[4 * 64 * 4 + v] for v in range(4)]}")
    ok &= o_ok

    # e4m3 encoding sanity: does fnuz decoding fit S better? (only meaningful if S failed)
    if not s_ok:
        qz = q8.view(torch.float8_e4m3fnuz).float()
        kz = k8[:, kvh].contiguous().view(torch.float8_e4m3fnuz).float()
        z_err = (S[:, valid] - (qz @ kz.T)[:, valid]).abs().max().item()
        print(f"[{name}] (fnuz decode S max_abs_err={z_err:.3e})")
    return ok


def main():
    if not msa_gfx938_available():
        return
    dev = torch.device("cuda")
    lib = build()
    results = {}
    results["probe_S"] = probe_s_mapping(lib, dev)
    results["full_kvh0"] = check_case(lib, dev, "full_kvh0", T, False, False, 0, 1)
    results["full_kvh3"] = check_case(lib, dev, "full_kvh3", T, False, False, 3, 2)
    results["tail20_nm_nan"] = check_case(lib, dev, "tail20_nm_nan", 20, True, True, 1, 3)
    results["tail9_nm_nan"] = check_case(lib, dev, "tail9_nm_nan", 9, True, True, 2, 4)
    results["tail1_nm_nan"] = check_case(lib, dev, "tail1_nm_nan", 1, True, True, 0, 5)
    print("---- informational: NaN tail WITHOUT nm_filter (expected to leak) ----")
    check_case(lib, dev, "tail20_nonm_nan", 20, False, True, 1, 6)
    print("==== summary ====")
    for k_, v_ in results.items():
        print(f"  {k_:16s} {'PASS' if v_ else 'FAIL'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
