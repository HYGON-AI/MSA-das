import os
from pathlib import Path
import subprocess
import shutil
from get_version import get_version

from setuptools import setup, find_packages
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
)


def is_flag_set(flag: str) -> bool:
    return os.getenv(flag, "FALSE").lower() in ["true", "1", "y", "yes"]

def get_features_args():
    bf16_type = os.getenv("FLASH_MLA_BF16_TYPE", "1")
    assert bf16_type == "0" or bf16_type == "1", "bf16_type must be 0 or 1"
    bf16_mode_names = {"0": "round_toward_zero", "1": "round_half_ulp_truncate"}
    print(f"Using BFloat16 rounding mode: {bf16_mode_names.get(bf16_type, 'unknown')}")
    features_args = []
    if is_flag_set("FLASH_MLA_DISABLE_FP16"):
        features_args.append("-DFLASH_MLA_DISABLE_FP16")
    features_args.append(f"-DFLASH_MLA_BF16_TYPE={bf16_type}")
    return features_args

def get_build_archs():
    raw = os.environ.get("MSA_BUILD_ARCHS", "gfx938,gfx936,gfx928")
    targets = tuple(dict.fromkeys(raw.replace(";", ",").split(",")))
    if any(arch not in {"gfx938", "gfx936", "gfx928", "gfx946"} for arch in targets):
        raise ValueError("MSA_BUILD_ARCHS expects comma-separated gfx938/gfx936/gfx928/gfx946")
    return targets

def get_code_object_version():
    override = os.getenv("FLASH_MLA_CODE_OBJECT_VERSION")
    if override:
        if override not in {"5", "6"}:
            raise ValueError("FLASH_MLA_CODE_OBJECT_VERSION must be 5 or 6")
        return override

    search_roots = [
        os.getenv("ROCM_HOME"),
        os.getenv("ROCM_PATH"),
        os.getenv("DTKROOT"),
        "/opt/dtk",
        "/opt/dtk-26.10",
        "/opt/dtk-26.04",
    ]
    for root in search_roots:
        if not root:
            continue
        bitcode = Path(root) / "dcc" / "dccgcn" / "bitcode" / "oclc_abi_version_600.bc"
        if bitcode.exists():
            return "6"
    return "5"

def get_compiler_major_version(compiler):
    result = subprocess.run(
        [compiler, "-dumpfullversion", "-dumpversion"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        return None
    version = result.stdout.strip().splitlines()[0]
    try:
        return int(version.split(".")[0])
    except (IndexError, ValueError):
        return None

def compiler_accepts_flag(compiler, flag):
    result = subprocess.run(
        [compiler, flag, "-x", "c++", "-fsyntax-only", "-"],
        input="int main() { return 0; }\n",
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0

def find_matching_c_compiler(cxx_compiler):
    cxx_path = Path(cxx_compiler)
    if not cxx_path.is_absolute():
        resolved = shutil.which(cxx_compiler)
        if resolved:
            cxx_path = Path(resolved)
    if cxx_path.name == "g++":
        candidate = cxx_path.with_name("gcc")
    else:
        candidate = cxx_path.with_name("cc")
    return str(candidate) if candidate.exists() else None

def configure_host_compiler():
    if os.getenv("CXX"):
        cxx_candidates = [os.getenv("CXX")]
    else:
        cxx_candidates = ["c++", "g++"]

    for candidate in cxx_candidates:
        if Path(candidate).is_absolute():
            compiler = candidate if Path(candidate).exists() else None
        else:
            compiler = shutil.which(candidate)
        if not compiler:
            continue
        major_version = get_compiler_major_version(compiler)
        if major_version is None or major_version < 9:
            continue
        if not compiler_accepts_flag(compiler, "-std=c++20"):
            continue
        os.environ["CXX"] = compiler
        matching_cc = find_matching_c_compiler(compiler)
        if matching_cc and not os.getenv("CC"):
            os.environ["CC"] = matching_cc
        print(f"Using host C++ compiler: {compiler}")
        return compiler

    raise RuntimeError(
        "MSA-das requires a host C++ compiler with GCC >= 9 and -std=c++20 support. "
        "Enable a newer compiler toolchain or set CXX/CC to suitable compiler paths."
    )

def get_host_cxx_standard_flag():
    compiler = configure_host_compiler()
    if compiler_accepts_flag(compiler, "-std=c++20"):
        return "-std=c++20"
    raise RuntimeError(f"{compiler} does not support -std=c++20")

this_dir = os.path.dirname(os.path.abspath(__file__))
os.environ['PYTORCH_NVCC'] = 'aicc'
targets = get_build_archs()
legacy_targets = [arch for arch in targets if arch != "gfx946"]

hytlass_submodule = "csrc/hytlass"
hytlass_override = os.environ.get("MSA_HYTLASS_DIR")
hytlass_dir = (
    Path(hytlass_override).expanduser().resolve()
    if hytlass_override else Path(this_dir) / hytlass_submodule
)
hytlass_header = hytlass_dir / "include/hytlass/hytlass.h"
if legacy_targets and not hytlass_override and not hytlass_header.is_file():
    subprocess.run(["git", "submodule", "update", "--init", "--", hytlass_submodule],
                   cwd=this_dir, check=True)
if legacy_targets and not hytlass_header.is_file():
    raise RuntimeError(f"Missing HYTLASS headers in {hytlass_dir}. See README.md.")

cxx_args = [
    "-O3", get_host_cxx_standard_flag(), "-DNDEBUG",
    "-Wno-deprecated-declarations", "-Wno-return-type",
]

gpu_llvm_prefix = "-" + "a" + "mdgpu"
code_object_version = get_code_object_version()
print(f"Using code object version: {code_object_version}")

aicc_flags = [
    f"-mcode-object-version={code_object_version}",
    "-mllvm=-support-768-vgprs=true",
    "-mllvm=-disable-machine-sink",
    "-mllvm=-disable-code-sink",
    "-mllvm=" + gpu_llvm_prefix + "-enable-rewrite-partial-reg-uses=false",
    "-mllvm=-allow-gvn-convergent-call=true",
    "-mllvm=-disallow-uniform-vmed3-combine=true",
    "-mllvm=-hcu-pre-emit-load-store-opt=false",
    "-mllvm=" + gpu_llvm_prefix + "-early-inline-all=true",
    "-mllvm=" + gpu_llvm_prefix + "-function-calls=false",
    "-fno-finite-math-only",
    "--gpu-max-threads-per-block=256",
    "-Wno-missing-template-arg-list-after-template-kw"
]


ext_modules = []
if legacy_targets:
    ext_modules.append(CUDAExtension(
        name="msa.cuda",
        sources=[
            "csrc/api/api.cpp",
            "csrc/gfx93/msa/stage1/msa128_stage1_page_max.cu",
            "csrc/gfx93/msa/stage1/msa128_stage1_prefill_bf16_gfx938.cu",
            "csrc/gfx93/msa/stage1/msa128_stage1_prefill_fp8_gfx938.cu",
            "csrc/gfx93/msa/stage1/msa128_stage1_decode_bf16_gfx938.cu",
            "csrc/gfx93/msa/stage1/msa128_stage1_decode_fp8_gfx938.cu",
            "csrc/gfx93/msa/stage2/msa128_stage2_topk.cu",
            "csrc/gfx93/msa/stage2/msa128_expand.cu",
            "csrc/gfx93/msa/stage2/msa128_verify.cu",
            "csrc/gfx93/msa/stage3/msa128_stage3.cu",
            "csrc/gfx93/msa/stage3/msa128_combine.cu",
            "csrc/gfx93/msa/stage3/msa128_verify_spans.cu",
            "csrc/gfx93/msa2/stage1/common/msa2_stage1_block_max.cu",
            "csrc/gfx93/msa2/stage1/common/msa2_stage1_compress_fp8_gfx938.cu",
            "csrc/gfx93/msa2/stage1/prefill/msa2_stage1_prefill_fp8_gfx938.cu",
            "csrc/gfx93/msa2/stage1/decode/msa2_stage1_decode_fp8_gfx938.cu",
            "csrc/gfx93/msa2/stage2/msa2_stage2_gfx938.cu",
            "csrc/gfx93/msa2/stage3/common/msa2_stage3.cu",
            "csrc/gfx93/msa2/stage3/prefill/msa2_stage3_attention_gfx938.cu",
            "csrc/gfx93/msa2/stage3/decode/msa2_stage3_decode_gfx938.cu",
            "csrc/gfx93/msa2/stage3/decode/msa2_stage3_combine_gfx938.cu",
        ],
        extra_compile_args={
            "cxx": cxx_args + get_features_args(),
            "nvcc": [
                "-O3",
                "-std=c++20",
                "-DNDEBUG",
                "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
                "-ffast-math",
                "-ftemplate-backtrace-limit=0",
                "-Rpass-analysis=kernel-resource-usage",
                "-w",
                # "-mllvm -enable-num-vgprs-512=true",
                # "-mllvm -allow-cse-cross-bb-convergent-call=true",
                # "-mllvm -full-vectorize-slp=true",
            ] + get_features_args() + ["--offload-arch=" + ",".join(legacy_targets)] + aicc_flags
        },
        include_dirs=[
            Path(this_dir) / "csrc",
            Path(this_dir) / "csrc" / "kerutils" / "include",
            Path(this_dir) / "csrc" / "gfx93",
            hytlass_dir / "include",
            Path(this_dir) / "csrc" / "gfx93" / "prefill" / "sparse" / "dsa_mls" / "legacy" / "include",
        ],
    ))

if "gfx946" in targets:
    root = Path(this_dir)
    source_root = root / "csrc/gfx94/msa2"
    device_sources = sorted(source_root.glob("stage*/**/*.cu"))
    # hipify leaves .hip siblings next to its .cu inputs on repeated builds.
    # Only add hand-written HIP sources that have no corresponding CUDA input.
    device_sources += sorted(
        src for src in source_root.glob("stage*/**/*.hip")
        if not src.with_suffix(".cu").is_file()
    )
    if not device_sources:
        raise RuntimeError("MSA_BUILD_ARCHS=gfx946 requires the MSA2 stage source files")
    ext_modules.append(CUDAExtension(
        name="msa._msa2",
        sources=["csrc/api/msa2_module.cpp"] + [
            src.relative_to(root).as_posix() for src in device_sources
        ],
        include_dirs=[str(root / "csrc"), str(source_root)],
        extra_compile_args={
            "cxx": cxx_args,
            "nvcc": ["-O3", "-std=c++20", "--offload-arch=gfx946",
                     f"-mcode-object-version={code_object_version}",
                     "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
                     "-Xarch_device", "-mllvm=-support-512-vgprs=true",
                     "-mllvm=-vgpr-greedy-alloc-mode=local-wave",
                     "-Rpass-analysis=kernel-resource-usage"],
        },
    ))

def _find_rocm_home():
    for variable in ("ROCM_HOME", "ROCM_PATH", "DTKROOT"):
        if os.environ.get(variable):
            return Path(os.environ[variable])
    hipcc = shutil.which("hipcc")
    if hipcc:
        root = Path(hipcc).resolve().parent.parent
        return root.parent if root.name == "hip" else root
    for root in (Path("/opt/dtk"), Path("/opt/rocm")):
        if (root / ".info/rocm_version").is_file():
            return root
    raise RuntimeError("Set ROCM_HOME to the DTK installation directory")


ROCM_HOME = _find_rocm_home()

pytorch_dep = 'torch'
if os.getenv('PYTORCH_VERSION'):
    pytorch_dep += "==" + os.getenv('PYTORCH_VERSION')

setup(
    name="msa",
    version=get_version(ROCM_HOME),
    packages=find_packages(include=['msa']),
    license_files=['LICENSE', 'THIRD_PARTY_NOTICES.md', 'licenses/HYTLASS-LICENSE.txt'],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    install_requires=[pytorch_dep],
)
