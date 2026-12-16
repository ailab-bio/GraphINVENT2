# shellcheck shell=bash
#
# The Berzelius session environment. Source it, do not execute it:
#
#     source scripts/cluster-env.sh
#
# It defines the paths every other cluster instruction refers to, and it
# REFUSES TO SUCCEED when the working directory is not on the project
# filesystem. That refusal is the point of the file. Berzelius has three
# storage areas and only one of them is for this project's data; putting a
# clone, an image or a results tree in the wrong one is the first mistake a new
# user makes, and the home directory's 20 GB quota turns it into a failure
# hours later rather than immediately.
#
#   /home/$USER                     20 GB, 1 M files, backed up nightly.
#                                   ~/.bashrc and ~/.ssh. Nothing else: no
#                                   clone, no image, no caches, no results.
#   /proj/<dir>/users/$USER         2,000 GiB and 2 M files PER PROJECT, not
#                                   per user, and not backed up. Everything
#                                   goes here.
#   /scratch/local                  node-local NVMe, exists only inside a job
#                                   and is erased between jobs. Staging only.
#                                   Copy anything you want to keep to /proj
#                                   before the job ends.
#
# THE ACCOUNT AND THE DIRECTORY ARE DIFFERENT STRINGS and this trips nearly
# everyone. `projinfo` prints the SLURM account to charge; `ls /proj` shows the
# directory name. They may look alike and are not interchangeable.
#
# NOTHING PROJECT-SPECIFIC IS WRITTEN HERE. This repository is public, and an
# account identifies a funded project, so both values are read from the
# environment. Put them in ~/.bashrc once:
#
#     export BZ_PROJECT=<the account projinfo prints>
#     export BZ_PROJECT_DIR=<the directory ls /proj shows>
#
# and nothing else about them anywhere.

# --- the two values that must come from you --------------------------------

if [ -z "${BZ_PROJECT:-}" ] || [ -z "${BZ_PROJECT_DIR:-}" ]; then
    echo "FATAL: BZ_PROJECT and BZ_PROJECT_DIR are not both set." >&2
    echo >&2
    echo "  BZ_PROJECT      the SLURM account to charge. \`projinfo\` prints it." >&2
    echo "  BZ_PROJECT_DIR  the project directory name. \`ls /proj\` shows it." >&2
    echo >&2
    echo "These are different strings. Put both in ~/.bashrc and open a new" >&2
    echo "shell. They are deliberately absent from this repository, which is" >&2
    echo "public: an account identifies a funded project." >&2
    return 1 2>/dev/null || exit 1
fi

# --- derived paths ----------------------------------------------------------

export PROJ_DATA="/proj/${BZ_PROJECT_DIR}/users/${USER}"
export PROJ_ROOT="${PROJ_DATA}/GraphINVENT2"
export PROJ_SIF="${PROJ_DATA}/graphinvent2-x86_64.sif"

# Apptainer's cache defaults to ~/.apptainer, and this image is 8 to 10 GB
# against a 20 GB home quota. The NSC documentation does not mention these two
# variables; they are here because the arithmetic says the default will fail.
# /scratch/local exists only inside a job, which is also where the build belongs.
export APPTAINER_TMPDIR="/scratch/local/${USER}-apptainer"
export APPTAINER_CACHEDIR="${APPTAINER_TMPDIR}/cache"

# --- the guard --------------------------------------------------------------

# `pwd -P` resolves symlinks, so a link from home into /proj does not pass by
# accident -- and a link the other way, which is the mistake worth catching,
# does not pass at all.
_gi2_cwd="$(pwd -P)"
case "${_gi2_cwd}" in
    /proj/*)
        ;;
    *)
        echo "FATAL: this directory is not on the project filesystem." >&2
        echo >&2
        echo "  you are in: ${_gi2_cwd}" >&2
        echo "  expected:   ${PROJ_ROOT}" >&2
        echo >&2
        echo "Berzelius has three storage areas and only /proj is for this" >&2
        echo "project's code, image, data and results:" >&2
        echo >&2
        echo "  /home/\$USER        20 GB. ~/.bashrc and ~/.ssh ONLY." >&2
        echo "  /proj/.../users/\$USER   2,000 GiB. Everything." >&2
        echo "  /scratch/local     node-local, erased between jobs. Staging." >&2
        echo >&2
        echo "If the clone is in the wrong place, move it:" >&2
        echo "  mkdir -p ${PROJ_DATA} && mv <the clone> ${PROJ_ROOT}" >&2
        unset _gi2_cwd
        return 1 2>/dev/null || exit 1
        ;;
esac
unset _gi2_cwd

# --- what the session now has ------------------------------------------------

cat <<EOF
cluster-env: ready
  account       \$BZ_PROJECT      ${BZ_PROJECT}
  project dir   \$BZ_PROJECT_DIR  ${BZ_PROJECT_DIR}
  data          \$PROJ_DATA       ${PROJ_DATA}
  clone         \$PROJ_ROOT       ${PROJ_ROOT}
  image         \$PROJ_SIF        ${PROJ_SIF}$([ -f "${PROJ_SIF}" ] || printf '   (not built yet)')
  apptainer tmp \$APPTAINER_TMPDIR ${APPTAINER_TMPDIR}
EOF
