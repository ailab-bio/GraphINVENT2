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
# they point at, and REFUSES TO SUCCEED when the working directory is not on
# project storage.
#
# Arrhenius has three storage areas and only one of them holds this project's
# code, images and data. The home quota turns a clone in the wrong place into a
# failure hours later rather than immediately:
#
#   /home/$USER                     30 GiB and 500,000 files, AND THE LIMIT
#                                   CANNOT BE RAISED. ~/.bashrc and ~/.ssh.
#                                   Nothing else: no clone, no image, no
#                                   caches, no results. Apptainer is also
#                                   configured to REFUSE an image stored here.
#   /nobackup/proj/disk/<project>   at least 250 GiB per project, more on
#                                   request, shared by everyone on it.
#                                   Everything goes here. NO SNAPSHOTS AND NO
#                                   BACKUP: a deleted file is gone.
#                                   /nobackup/proj/flash/<project> is the same
#                                   thing on faster media.
#   /scratch/local                  node-local, sized in proportion to the
#                                   cores allocated, and erased between jobs.
#                                   Staging only. There is no global scratch
#                                   file system on Arrhenius.
#
# THE FILE COUNT IS A QUOTA TOO and it is the one that bites: check
# `storagequota` for files, not only for bytes. An environment of small files
# is what exhausts it, which is the reason this project runs from a container
# image -- one file -- rather than a conda tree.
#
# NOTHING PROJECT-SPECIFIC IS WRITTEN HERE. This repository is public, and a
# project name identifies a funded allocation, so every per-person value is
# read from the environment. RUN.md step A1 has the block to append to
# ~/.bashrc.

# --- the values that come from your ~/.bashrc -------------------------------

_gi2_missing=""
for _gi2_var in NAISS_PROJECT GI2_DATA GI2_ROOT GI2_SIF_GPU GI2_SIF_CPU; do
    eval "_gi2_value=\${$_gi2_var:-}"
    [ -n "${_gi2_value}" ] || _gi2_missing="${_gi2_missing} ${_gi2_var}"
done
unset _gi2_var _gi2_value

if [ -n "${_gi2_missing}" ]; then
    echo "FATAL: these are not set in this shell:${_gi2_missing}" >&2
    echo >&2
    echo "  NAISS_PROJECT  the project, as \`projinfo\` prints it, WITHOUT the" >&2
    echo "                 -gpu or -cpu suffix. It is also the directory name" >&2
    echo "                 under /nobackup/proj/disk." >&2
    echo "  GI2_DATA       /nobackup/proj/disk/\$NAISS_PROJECT/\$USER" >&2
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

case "${NAISS_PROJECT}" in
    *CHANGEME*)
        echo "FATAL: a CHANGEME placeholder survives in your ~/.bashrc." >&2
        echo >&2
        echo "  NAISS_PROJECT = ${NAISS_PROJECT}" >&2
        echo >&2
        echo "Replace it with the project \`projinfo\` prints, then open a new" >&2
        echo "shell: \`exec bash -l\`. RUN.md step A1." >&2
        return 1 2>/dev/null || exit 1
        ;;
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
        echo "the partition. It is also the storage directory name, which" >&2
        echo "carries no suffix either." >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

# --- the session-only part --------------------------------------------------

# Apptainer's cache defaults to ~/.apptainer, and an image is 8 to 10 GB against
# a 30 GiB home quota that cannot be raised -- and against a 500,000-file limit,
# which a layer cache eats into. /scratch/local exists only inside a job, which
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
        echo "  /home/\$USER                    30 GiB, 500k files, CANNOT be" >&2
        echo "                                 raised. ~/.bashrc and ~/.ssh ONLY," >&2
        echo "                                 and Apptainer refuses to run an" >&2
        echo "                                 image stored here." >&2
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
if [ "${_gi2_cwd}" != "${GI2_ROOT}" ]; then
    echo "note: \$GI2_ROOT is ${GI2_ROOT}, and you are in ${_gi2_cwd}." >&2
    echo "      Jobs run fine from here; the \`gi2\` alias will not bring you" >&2
    echo "      back to it. Move the clone or fix GI2_ROOT in ~/.bashrc." >&2
fi
unset _gi2_cwd

# --- what the session now has ------------------------------------------------

cat <<EOF
cluster-env: ready
  project       \$NAISS_PROJECT   ${NAISS_PROJECT}
                                 jobs charge ${NAISS_PROJECT}-gpu or ${NAISS_PROJECT}-cpu
  data          \$GI2_DATA        ${GI2_DATA}
  clone         \$GI2_ROOT        ${GI2_ROOT}
  image, gpu    \$GI2_SIF_GPU     ${GI2_SIF_GPU}$([ -f "${GI2_SIF_GPU}" ] || printf '   (not built yet)')
  image, cpu    \$GI2_SIF_CPU     ${GI2_SIF_CPU}$([ -f "${GI2_SIF_CPU}" ] || printf '   (not built yet)')
  apptainer tmp \$APPTAINER_TMPDIR ${APPTAINER_TMPDIR}
EOF
