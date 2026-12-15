#!/usr/bin/env bash
# Smoke-test a brainana dev build on the smoke dataset (dataset_devtest, built by build_devtest.py).
#
#   scripts/smoke/run_smoke.sh unit            # pytest + BIDS discovery dry run   (~2 min)
#   scripts/smoke/run_smoke.sh quick           # unit, then one session_longitudinal run
#                                              # on the quick-tier subjects       (~25 min)
#   scripts/smoke/run_smoke.sh full            # unit, then all subjects at subject, session
#                                              # and session_longitudinal         (~1h45)
#   scripts/smoke/run_smoke.sh check <run_dir> # re-run only the output checks on a finished run
#
# Options (after the tier):
#   --resume   reuse the level's work dir (Nextflow -resume). Off by default: resume
#              does not see changes to the Python package, so it can hide a regression.
#   --clean    delete a previous smoke run of the same tier/level before starting
#              (only a directory this script created, marked by .brainana_smoke).
#
# Settings come from the environment, or from scripts/smoke/local.env (not tracked):
#   BRAINANA_SMOKE_SRC    original devtest data the dataset is built from (dataset_devtest_bak)
#   BRAINANA_SMOKE_BIDS   the smoke dataset; built from SRC when it is missing or older than the spec
#   BRAINANA_SMOKE_OUT    where runs go: <OUT>/<tier>_<level>/{preprocessed,preprocessed_wd,run.log,config.yaml}
#   ENABLE_GPU            1 (default) or 0 (forces CPU via general.gpu_device=-1)
#   BRAINANA_IMAGE        run through this docker image instead of the local venv
#   BRAINANA_FS_LICENSE   FreeSurfer license (docker only)
#   NXF_MAX_CPUS / NXF_MAX_MEMORY   default 4 / "40 GB" (the shared box's slice)
#
# Pass/fail is never read from run_brainana.sh's exit code (it exits 0 even when
# Nextflow refuses its arguments). Each run is judged by check_run.py; this script
# exits 1 if any run's check fails. Full runs take hours: start them detached,
#   setsid nohup scripts/smoke/run_smoke.sh full > smoke_full.log 2>&1 < /dev/null &
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# The environment wins over local.env: keep what is already set, source, restore.
_from_env=$(declare -p BRAINANA_SMOKE_SRC BRAINANA_SMOKE_BIDS BRAINANA_SMOKE_OUT ENABLE_GPU \
    BRAINANA_IMAGE BRAINANA_FS_LICENSE NXF_MAX_CPUS NXF_MAX_MEMORY 2>/dev/null)
[ -f "$SCRIPT_DIR/local.env" ] && source "$SCRIPT_DIR/local.env"
eval "$_from_env"

tier=${1:-}
shift || true
resume=0
clean=0
check_dir=""
while [ $# -gt 0 ]; do
    case "$1" in
        --resume) resume=1 ;;
        --clean) clean=1 ;;
        *) if [ "$tier" = "check" ] && [ -z "$check_dir" ]; then check_dir=$1; else echo "unknown option: $1" >&2; exit 2; fi ;;
    esac
    shift
done
case "$tier" in
    unit|quick|full|check) ;;
    *) sed -n '2,12p' "$0"; exit 2 ;;
esac

: "${ENABLE_GPU:=1}"
: "${NXF_MAX_CPUS:=4}"
: "${NXF_MAX_MEMORY:=40 GB}"
export NXF_MAX_CPUS NXF_MAX_MEMORY
case "$ENABLE_GPU" in 0|1) ;; *) echo "ENABLE_GPU must be 0 or 1" >&2; exit 2 ;; esac

cd "$PROJECT_ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate

need() { [ -n "${!1:-}" ] || { echo "ERROR: set $1 (environment or scripts/smoke/local.env)" >&2; exit 2; }; }

run_check() {  # <run_dir>
    local rd=$1
    python scripts/smoke/check_run.py "$rd/preprocessed" \
        --work-dir "$rd/preprocessed_wd" \
        --bids-dir "$BRAINANA_SMOKE_BIDS"
}

if [ "$tier" = "check" ]; then
    need BRAINANA_SMOKE_BIDS
    [ -d "$check_dir/preprocessed" ] || { echo "ERROR: no preprocessed/ in $check_dir" >&2; exit 2; }
    run_check "$check_dir"
    exit $?
fi

# ------------------------------------------------------------
# dataset

ensure_dataset() {
    need BRAINANA_SMOKE_BIDS
    local truth=$BRAINANA_SMOKE_BIDS/smoke_truth.json
    if [ ! -f "$truth" ] || [ "$SCRIPT_DIR/devtest_spec.yaml" -nt "$truth" ] || [ "$SCRIPT_DIR/build_devtest.py" -nt "$truth" ]; then
        need BRAINANA_SMOKE_SRC
        echo "=== building $BRAINANA_SMOKE_BIDS from $BRAINANA_SMOKE_SRC"
        python scripts/smoke/build_devtest.py --source "$BRAINANA_SMOKE_SRC" --dest "$BRAINANA_SMOKE_BIDS" || exit 1
    fi
}

tier_subjects() {  # <tier> -> comma-separated subject labels
    python -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['tiers'][sys.argv[2]]))" \
        "$BRAINANA_SMOKE_BIDS/smoke_truth.json" "$1"
}

# config: package defaults + the smoke overrides
make_config() {  # <out_yaml> <level> <subjects_csv>
    python - "$1" "$2" "$3" "$ENABLE_GPU" <<'PY'
import sys, yaml
out, level, subjects, gpu = sys.argv[1:5]
cfg = yaml.safe_load(open("src/nhp_mri_prep/config/defaults.yaml"))
cfg["template"]["output_space"] = "NMT2Sym:res-1"
cfg["anat"]["synthesis_level"] = level
cfg["bids_filtering"]["subjects"] = [s for s in subjects.split(",") if s]
if gpu == "0":
    cfg["general"]["gpu_device"] = -1
with open(out, "w") as f:
    yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
PY
}

# ------------------------------------------------------------
# unit tier

run_unit() {
    echo "=== $(date '+%F %T') unit: pytest"
    pytest -q -x -p no:cacheprovider || { echo "=== unit: pytest FAILED"; return 1; }
    ensure_dataset
    local tmp
    tmp=$(mktemp -d)
    make_config "$tmp/config.yaml" session_longitudinal "$(tier_subjects full)"
    echo "=== $(date '+%F %T') unit: discovery dry run"
    if ! python src/nhp_mri_prep/nextflow_scripts/discover_bids_for_nextflow.py \
            --bids_dir "$BRAINANA_SMOKE_BIDS" --output_dir "$tmp" --config_file "$tmp/config.yaml" > "$tmp/discovery.log" 2>&1; then
        tail -20 "$tmp/discovery.log"; echo "=== unit: discovery FAILED ($tmp)"; return 1
    fi
    local leaked
    leaked=$(grep -l "/derivatives/" "$tmp"/*_jobs.json 2>/dev/null || true)
    [ -z "$leaked" ] || { echo "=== unit: discovery picked up derivatives/ ($leaked)"; return 1; }
    rm -rf "$tmp"
    echo "=== unit: PASS"
}

# ------------------------------------------------------------
# one pipeline run

run_level() {  # <tier> <level>
    local tier=$1 level=$2 rd subjects start rc dur
    need BRAINANA_SMOKE_OUT
    rd=$BRAINANA_SMOKE_OUT/${tier}_${level}
    subjects=$(tier_subjects "$tier")

    if [ -d "$rd" ] && [ "$resume" = 0 ]; then
        if [ "$clean" = 1 ] && [ -f "$rd/.brainana_smoke" ]; then
            echo "=== removing previous run $rd"
            rm -rf "$rd"
        elif [ -n "$(ls -A "$rd" 2>/dev/null)" ]; then
            echo "ERROR: $rd exists; pass --resume to continue it or --clean to start fresh" >&2
            return 2
        fi
    fi
    mkdir -p "$rd/preprocessed" "$rd/preprocessed_wd"
    touch "$rd/.brainana_smoke"
    make_config "$rd/config.yaml" "$level" "$subjects"

    echo "=== $(date '+%F %T') start $tier/$level: $subjects  ($(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty'), GPU=$ENABLE_GPU)"
    start=$(date +%s)
    if [ -n "${BRAINANA_IMAGE:-}" ]; then
        need BRAINANA_FS_LICENSE
        local gpu_args=()
        [ "$ENABLE_GPU" = 1 ] && gpu_args=(--gpus all)
        docker run --rm "${gpu_args[@]}" --cpus "$NXF_MAX_CPUS" --memory 40g \
            -e NXF_MAX_CPUS="$NXF_MAX_CPUS" -e NXF_MAX_MEMORY="$NXF_MAX_MEMORY" \
            -v "$BRAINANA_SMOKE_BIDS":/input:ro \
            -v "$rd/preprocessed":/output \
            -v "$rd/preprocessed_wd":/work \
            -v "$rd/config.yaml":/config.yaml:ro \
            -v "$BRAINANA_FS_LICENSE":/fs_license.txt:ro \
            "$BRAINANA_IMAGE" /input /output -w /work \
            --config /config.yaml --freesurfer_license /fs_license.txt \
            $([ "$resume" = 0 ] && echo --no_resume) > "$rd/run.log" 2>&1  # the entrypoint resumes by default
    else
        local nf_args=(run main.nf --no-docker
            --bids_dir "$BRAINANA_SMOKE_BIDS"
            --output_dir "$rd/preprocessed"
            --work_dir "$rd/preprocessed_wd"
            --config_file "$rd/config.yaml")
        [ "$resume" = 1 ] && nf_args+=(-resume)
        "$PROJECT_ROOT/run_brainana.sh" "${nf_args[@]}" > "$rd/run.log" 2>&1
    fi
    dur=$(( ($(date +%s) - start) / 60 ))
    echo "=== $(date '+%F %T') end $tier/$level after ${dur} min; checking (log: $rd/run.log)"
    run_check "$rd"
    rc=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$tier" "$level" "$dur" "$([ $rc = 0 ] && echo PASS || echo FAIL)" >> "$BRAINANA_SMOKE_OUT/summary.tsv"
    return $rc
}

# ------------------------------------------------------------

run_unit || exit 1
[ "$tier" = "unit" ] && exit 0

overall=0
if [ "$tier" = "quick" ]; then
    run_level quick session_longitudinal || overall=1
else
    for level in subject session session_longitudinal; do
        run_level full "$level" || overall=1
    done
fi
echo "=== smoke $tier: $([ $overall = 0 ] && echo PASS || echo FAIL)  (history: $BRAINANA_SMOKE_OUT/summary.tsv)"
exit $overall
