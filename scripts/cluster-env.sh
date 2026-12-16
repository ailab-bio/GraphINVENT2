# shellcheck shell=bash
#
# Check that this shell is set up to run GraphINVENT2 on Arrhenius. Source it,
# do not execute it:
#
#     source scripts/cluster-env.sh
#
# It defines nothing that outlives the session except Apptainer's cache
# location. The path variables come from ~/.bashrc, written once in RUN.md step
# A1, so that every shell has them -- including the one `sbatch` copies into a
# batch job, and the one that renders `run.sbatch` and expands `${GI2_SIF_GPU}`
# out of config/defaults.yaml. This script checks they are there, reports what
# they point at, and refuses to succeed when the working directory is not on
# project storage.
#
# Arrhenius has three storage areas and only one of them holds this project's
# code, images and data. The home quota turns a clone in the wrong place into a
# failure hours later rather than immediately:
#
#   /home/$USER                     quota 30 GiB and 500,000 files, hard limit
#                                   45 GiB and 750,000. NSC does not raise the
#                                   home ALLOCATION. ~/.bashrc and ~/.ssh,
#                                   nothing else: no clone, no image, no
#                                   caches, no results. Apptainer also refuses
#                                   to run an image stored here.
#   /nobackup/proj/disk/<project>   per project and shared by everyone on it;
#                                   250 GiB is only the documented floor and a
#                                   real allocation is far larger, so read the
#                                   actual numbers off `storagequota` rather
#                                   than assuming any. Everything goes here. No
#                                   snapshots and no backup: a deleted file is
#                                   gone. A flash area at
#                                   /nobackup/proj/flash/<project> exists for
#                                   projects that have one.
#   /scratch/local                  node-local, sized in proportion to the
#                                   cores allocated, erased between jobs.
#                                   Staging only; Arrhenius has no global
#                                   scratch file system.
#
# QUOTA IS NOT THE WALL, THE HARD LIMIT IS. `storagequota` prints both, for
# bytes and for files. Usage may sit above Quota for a grace period -- normally
# 30 days, and 90 for files while the Dardel migration runs -- after which it
# has to be back under. The Hard limit is what writes actually fail against, and
# it is inflated during the migration and will be lowered again.
#
# THE FILE COUNT IS THE COLUMN THAT RUNS OUT FIRST, and on a project that has
# been running a while it is usually the one near its quota while the bytes are
# nowhere near theirs. An environment of small files is what exhausts it, which
# is why this project runs from a container image -- one file -- rather than a
# conda tree.
#
# Nothing project-specific is written here. This repository is public and a
# project name identifies a funded allocation, so every per-person value is read
# from the environment; RUN.md step A1 has the block to append to ~/.bashrc.

# --- the values that come from your ~/.bashrc -------------------------------

# THE ACCOUNT CAN COME TWO WAYS. Either ARR_GPU and ARR_CPU, the whole strings
# one per partition, or NAISS_PROJECT, the base that submit.py suffixes. At
# least one route has to be there; the paths are required either way.
_gi2_missing=""
for _gi2_var in GI2_DATA GI2_ROOT GI2_SIF_GPU GI2_SIF_CPU; do
    eval "_gi2_value=\${$_gi2_var:-}"
    [ -n "${_gi2_value}" ] || _gi2_missing="${_gi2_missing} ${_gi2_var}"
done
unset _gi2_var _gi2_value

if [ -z "${NAISS_PROJECT:-}" ] && { [ -z "${ARR_GPU:-}" ] || [ -z "${ARR_CPU:-}" ]; }; then
    _gi2_missing="${_gi2_missing} an-account (ARR_GPU+ARR_CPU, or NAISS_PROJECT)"
fi

if [ -n "${_gi2_missing}" ]; then
    echo "FATAL: these are not set in this shell:${_gi2_missing}" >&2
    echo >&2
    echo "  ARR_GPU        <project>-gpu, the account the GPU nodes charge" >&2
    echo "  ARR_CPU        <project>-cpu, for the cpu and fat nodes" >&2
    echo "                 OR set NAISS_PROJECT to the base, with no suffix," >&2
    echo "                 and submit.py appends the one each job needs." >&2
    echo "  GI2_DATA       where this project's data, images and clone live," >&2
    echo "                 under /nobackup/proj/disk/<STORAGE project>/... --" >&2
    echo "                 which need not be the project the jobs charge." >&2
    echo "  GI2_ROOT       \$GI2_DATA/GraphINVENT2, the clone" >&2
    echo "  GI2_SIF_GPU    the aarch64 image, for the gpu partition" >&2
    echo "  GI2_SIF_CPU    the x86-64 image, for the cpu partition" >&2
    echo >&2
    echo "All of them belong in ~/.bashrc: RUN.md step A1 has the block to" >&2
    echo "append. They are deliberately absent from this repository, which is" >&2
    echo "public: a project name identifies a funded allocation." >&2
    echo >&2
    echo "If you have just edited ~/.bashrc, open a new shell: \`exec bash -l\`." >&2
    unset _gi2_missing
    return 1 2>/dev/null || exit 1
fi
unset _gi2_missing

case "${NAISS_PROJECT:-}${ARR_GPU:-}${ARR_CPU:-}" in
    *CHANGEME*)
        echo "FATAL: a CHANGEME placeholder survives in your ~/.bashrc." >&2
        echo >&2
        echo "  NAISS_PROJECT = ${NAISS_PROJECT:-unset}" >&2
        echo "  ARR_GPU       = ${ARR_GPU:-unset}" >&2
        echo "  ARR_CPU       = ${ARR_CPU:-unset}" >&2
        echo >&2
        echo "Replace it with what \`projinfo\` prints, then open a new shell:" >&2
        echo "\`exec bash -l\`. RUN.md step A1." >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

case "${NAISS_PROJECT:-}" in
    *-gpu|*-cpu)
        # Arrhenius charges the GPU nodes to <project>-gpu and the CPU and fat
        # nodes to <project>-cpu, and `submit.py` appends whichever the job
        # needs. A base that already carries one suffix would send every job to
        # that partition's account, so half of them would be rejected.
        echo "FATAL: NAISS_PROJECT ends in a partition suffix." >&2
        echo >&2
        echo "  NAISS_PROJECT = ${NAISS_PROJECT}" >&2
        echo >&2
        echo "Set it to the BASE project, with no -gpu or -cpu: submit.py adds" >&2
        echo "the suffix each job needs, since the account has to agree with" >&2
        echo "the partition. To give both whole strings instead, set ARR_GPU" >&2
        echo "and ARR_CPU and leave NAISS_PROJECT unset." >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

# --- normalize the paths ----------------------------------------------------

# A trailing slash on `GI2_DATA` makes `$GI2_DATA/GraphINVENT2` carry a `//`.
# Nothing breaks on it -- POSIX collapses repeated slashes -- but it reaches
# `run.sbatch` as a bind path, every log line, and every `grep` for the clone's
# path. It is collapsed here, once, and re-exported; ~/.bashrc is left exactly
# as written.
#
# THIS RECURS RATHER THAN BEING A ONE-OFF: bash tab-completion appends a slash
# to a directory, so anyone who rebuilds that line by completing a path puts one
# back. Until 2026-12-16 the comparison below was made on the raw string, so a
# single trailing slash printed the "come apart from \$GI2_ROOT" note in every
# session -- a false alarm that teaches the reader to ignore a real one.
_gi2_tidy() {
    printf '%s' "$1" | sed 's|//*|/|g; s|\(.\)/$|\1|'
}
for _gi2_var in GI2_DATA GI2_ROOT GI2_SIF_GPU GI2_SIF_CPU; do
    eval "_gi2_before=\$$_gi2_var"
    _gi2_after="$(_gi2_tidy "${_gi2_before}")"
    if [ "${_gi2_before}" != "${_gi2_after}" ]; then
        eval "export $_gi2_var=\"\${_gi2_after}\""
        _gi2_tidied="yes"
    fi
done
unset _gi2_var _gi2_before _gi2_after
unset -f _gi2_tidy

# --- the session-only part --------------------------------------------------

# Apptainer's cache defaults to ~/.apptainer, and an image is 8 to 10 GB against
# a 30 GiB home quota -- and against a 500,000-file quota, which a layer cache
# eats into. /scratch/local exists only inside a job, which
# is also where Arrhenius says to build the image, so these are set per session
# rather than in ~/.bashrc.
export APPTAINER_TMPDIR="/scratch/local/${USER}-apptainer"
export APPTAINER_CACHEDIR="${APPTAINER_TMPDIR}/cache"

# --- the guard --------------------------------------------------------------

# `pwd -P` resolves symlinks, so a link from home into /nobackup does not pass
# by accident -- and a link the other way, which is the mistake worth catching,
# does not pass at all.
_gi2_cwd="$(pwd -P)"
case "${_gi2_cwd}" in
    /nobackup/*)
        ;;
    *)
        echo "FATAL: this directory is not on project storage." >&2
        echo >&2
        echo "  you are in: ${_gi2_cwd}" >&2
        echo "  expected:   ${GI2_ROOT}" >&2
        echo >&2
        echo "Arrhenius has three storage areas and only /nobackup is for this" >&2
        echo "project's code, images, data and results:" >&2
        echo >&2
        echo "  /home/\$USER                    quota 30 GiB / 500k files, and" >&2
        echo "                                 NSC does not grow it. ~/.bashrc" >&2
        echo "                                 and ~/.ssh ONLY, and Apptainer" >&2
        echo "                                 refuses an image stored here." >&2
        echo "  /nobackup/proj/disk/<project>  250+ GiB. Everything. No backup." >&2
        echo "  /scratch/local                 node-local, erased between jobs." >&2
        echo >&2
        echo "If the clone is in the wrong place, move it:" >&2
        echo "  mkdir -p ${GI2_DATA} && mv <the clone> ${GI2_ROOT}" >&2
        unset _gi2_cwd
        return 1 2>/dev/null || exit 1
        ;;
esac

# A clone somewhere else under /nobackup works -- submit.py renders absolute
# paths from wherever it is run -- but every instruction in RUN.md says
# $GI2_ROOT, so say that they have come apart rather than letting the reader
# wonder later.
#
# Compared against the normalized path: `pwd -P` never reports a `//`, so a
# trailing slash in ~/.bashrc made these unequal and printed the note every
# session. See the normalization block above.
_gi2_root_norm="$(printf '%s' "${GI2_ROOT}" | sed 's|//*|/|g; s|/$||')"
if [ "${_gi2_cwd}" != "${_gi2_root_norm}" ]; then
    echo "note: \$GI2_ROOT is ${_gi2_root_norm}, and you are in ${_gi2_cwd}." >&2
    echo "      Jobs run fine from here; the \`gi2\` alias will not bring you" >&2
    echo "      back to it. Move the clone or fix GI2_ROOT in ~/.bashrc." >&2
fi
unset _gi2_cwd _gi2_root_norm

# --- what the session now has ------------------------------------------------

# Which account each partition will charge, however it was supplied: the whole
# strings if ARR_GPU and ARR_CPU are set, otherwise the suffixed base.
_gi2_acct_gpu="${ARR_GPU:-${NAISS_PROJECT:+${NAISS_PROJECT}-gpu}}"
_gi2_acct_cpu="${ARR_CPU:-${NAISS_PROJECT:+${NAISS_PROJECT}-cpu}}"

# Name the variable the value actually came from, so a reader can tell the two
# routes apart at a glance.
if [ -n "${ARR_GPU:-}" ] || [ -n "${ARR_CPU:-}" ]; then
    _gi2_acct_src="\$ARR_GPU / \$ARR_CPU"
else
    _gi2_acct_src="\$NAISS_PROJECT + suffix"
fi

cat <<EOF
cluster-env: ready
  account, gpu  ${_gi2_acct_gpu}
  account, cpu  ${_gi2_acct_cpu}   (${_gi2_acct_src})
  data          \$GI2_DATA        ${GI2_DATA}
  clone         \$GI2_ROOT        ${GI2_ROOT}
  image, gpu    \$GI2_SIF_GPU     ${GI2_SIF_GPU}$([ -f "${GI2_SIF_GPU}" ] || printf '   (not built yet)')
  image, cpu    \$GI2_SIF_CPU     ${GI2_SIF_CPU}$([ -f "${GI2_SIF_CPU}" ] || printf '   (not built yet)')
  apptainer tmp \$APPTAINER_TMPDIR ${APPTAINER_TMPDIR}
EOF
if [ -n "${_gi2_tidied:-}" ]; then
    echo "  (repeated slashes collapsed for this session; ~/.bashrc untouched)"
fi
unset _gi2_acct_gpu _gi2_acct_cpu _gi2_acct_src _gi2_tidied
