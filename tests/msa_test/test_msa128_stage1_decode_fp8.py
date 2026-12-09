"""Stage1 FP8 decode correctness and performance benchmark."""

if __package__:
    from .test_msa128_stage1_decode_bf16 import run_decode
else:
    from test_msa128_stage1_decode_bf16 import run_decode


if __name__ == "__main__":
    raise SystemExit(run_decode(dtype="fp8"))
