#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data_root="$repo_root/data"
check_only=false
core_only=false
repair=false

usage() {
    cat <<'EOF'
Usage: bash init_data.sh [--check-only | --repair] [--core-only] [--data-root DIR]
  Default          Initialize six benchmarks and all HSG training datasets.
  --check-only     Check local files against SHA-256; no network or writes.
  --repair         Replace mismatched files only after verifying their replacements.
  --core-only      Skip optional MATH and NuminaMath-TIR training splits.
  --data-root DIR  Put benchmarks/ and train/ under DIR (default: repository data/).
EOF
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

while (( $# )); do
    case "$1" in
        --check-only) check_only=true ;;
        --core-only) core_only=true ;;
        --repair) repair=true ;;
        --data-root)
            (( $# >= 2 )) && [[ -n "$2" && "$2" != -* ]] || die '--data-root needs a directory'
            data_root=$2
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
    shift
done
if "$check_only" && "$repair"; then
    die '--check-only and --repair cannot be used together'
fi
if command -v sha256sum >/dev/null 2>&1; then
    hash_command=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    hash_command=(shasum -a 256)
else
    die 'sha256sum or shasum is required'
fi
if ! "$check_only"; then
    command -v curl >/dev/null 2>&1 || die 'curl is required'
fi

pending=''
cleanup() {
    if [[ -n "$pending" ]]; then
        rm -f -- "$pending"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

matches() {
    local file=$1 expected=$2 alternate=${3:-} digest
    [[ -f "$file" ]] || return 1
    digest=$("${hash_command[@]}" < "$file") || return 1
    digest=${digest%% *}
    [[ "$digest" == "$expected" || ( -n "$alternate" && "$digest" == "$alternate" ) ]]
}

install_file() {
    local target="$data_root/$1" url=$2 expected=$3 alternate=${4:-}
    if matches "$target" "$expected" "$alternate"; then
        printf 'OK        %s\n' "$target"
        return
    fi
    if "$check_only"; then
        printf 'MISSING OR MISMATCHED  %s\n' "$target" >&2
        return 1
    fi
    [[ ! -L "$target" ]] || die "refusing to replace symlink: $target"
    if [[ -e "$target" ]]; then
        [[ -f "$target" ]] || die "not a regular file: $target"
        "$repair" || die "$target has a SHA-256 mismatch; use --repair to replace it"
    fi
    mkdir -p -- "$(dirname -- "$target")"
    pending=$(mktemp "${target}.partial.XXXXXX")
    printf 'DOWNLOAD  %s\n' "$target"
    curl --fail --location --silent --show-error --retry 3 --retry-delay 2 \
        --connect-timeout 15 --max-time 900 --output "$pending" "$url"
    matches "$pending" "$expected" || die "SHA-256 mismatch after downloading $url"
    mv -f -- "$pending" "$target"
    pending=''
}

hf=https://huggingface.co/datasets
hsg="$hf/zr888/HSG-SneakyMath-Diag/resolve/85facb5fc0bc8a6d0aa7361935c35b46b0e8af0d"
processbench="$hf/Qwen/ProcessBench/resolve/3bdcd5371ed567559a78f559c01c13a6deee7604"
math="$hf/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3"
numina="$hf/project-numina/NuminaMath-TIR/resolve/77a91d7b7a1a98ac4b1beb7d86c09d156b935dcd/data"
gsm8k=https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data
quixbugs=https://codeload.github.com/jkoppel/QuixBugs/tar.gz/4257f44b0ff1181dedaedee6a447e133219fcebf

failures=0
while read -r scope path url checksum alternate; do
    if [[ "$scope" == mixed ]] && "$core_only"; then
        continue
    fi
    if "$check_only"; then
        install_file "$path" "$url" "$checksum" "$alternate" || failures=$((failures + 1))
    else
        install_file "$path" "$url" "$checksum" "$alternate"
    fi
done <<EOF
core benchmarks/hsg/HSG_testDataset.json $hsg/HSG_testDataset.json b3df12a93786029aa254ebf68d0f96a63e0ad57bbc12e4cdf839256ce6a87183
core benchmarks/processbench/gsm8k.json $processbench/gsm8k.json fb1c59dfd1e83e1c5a48dbe598db27e4bc0b8bc524a09445f2d4b69178f61349
core benchmarks/processbench/math.json $processbench/math.json 60cb0d7a69cbec98d43cf50855b9b7e7294599c3c9a24bdd031abd18c3b6b136
core benchmarks/processbench/olympiadbench.json $processbench/olympiadbench.json e9d801c9f3c03f949adbfa08e90cb21ad85c0b9224bc5e98326f8215c218aa55
core benchmarks/processbench/omnimath.json $processbench/omnimath.json e8d7cf4512c82168dae2fe48b1718069a3002e7910af1d180a27ee0d9948ba47
core benchmarks/gsm8k/test.jsonl $gsm8k/test.jsonl 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14
core benchmarks/math/algebra.parquet $math/algebra/test-00000-of-00001.parquet 0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5
core benchmarks/math/counting_and_probability.parquet $math/counting_and_probability/test-00000-of-00001.parquet c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966
core benchmarks/math/geometry.parquet $math/geometry/test-00000-of-00001.parquet 98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a
core benchmarks/math/intermediate_algebra.parquet $math/intermediate_algebra/test-00000-of-00001.parquet e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb
core benchmarks/math/number_theory.parquet $math/number_theory/test-00000-of-00001.parquet ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9
core benchmarks/math/prealgebra.parquet $math/prealgebra/test-00000-of-00001.parquet 301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc
core benchmarks/math/precalculus.parquet $math/precalculus/test-00000-of-00001.parquet da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c
core benchmarks/numinamath-tir/test.parquet $numina/test-00000-of-00001.parquet c563eac44e004697447e78470e414c255f8c450478772a84173886daa24039c0
core benchmarks/quixbugs/QuixBugs-master.tar.gz $quixbugs b9f87db002c152e579f9fab860417b122ad9d7e6240f311dbf49082965151b1f a2ab622db0fc95f3e67c3bc3dd1edb0ea1840facf85ff63eeccad6accf1b13d1
core train/gsm8k/train.jsonl $gsm8k/train.jsonl 17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465
mixed train/math/algebra/train-00000-of-00001.parquet $math/algebra/train-00000-of-00001.parquet 73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f
mixed train/math/counting_and_probability/train-00000-of-00001.parquet $math/counting_and_probability/train-00000-of-00001.parquet d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31
mixed train/math/geometry/train-00000-of-00001.parquet $math/geometry/train-00000-of-00001.parquet 9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f
mixed train/math/intermediate_algebra/train-00000-of-00001.parquet $math/intermediate_algebra/train-00000-of-00001.parquet 0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6
mixed train/math/number_theory/train-00000-of-00001.parquet $math/number_theory/train-00000-of-00001.parquet 81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4
mixed train/math/prealgebra/train-00000-of-00001.parquet $math/prealgebra/train-00000-of-00001.parquet 765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc
mixed train/math/precalculus/train-00000-of-00001.parquet $math/precalculus/train-00000-of-00001.parquet 28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e
mixed train/numinamath-tir/data/train-00000-of-00001.parquet $numina/train-00000-of-00001.parquet 66163f9fdf2220fed2116142781fe7019a117191e7f08a3339a70a98401061d8
EOF

(( failures == 0 )) || die "$failures file(s) missing or mismatched; run initialization to download missing files"
printf 'Data ready: %s\n' "$data_root"
