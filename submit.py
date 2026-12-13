"""
Run a GraphINVENT2 job.

    python submit.py experiments/<exp>/jobs/<job>
    python submit.py experiments/<exp>/jobs/<job> --slurm
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent
# The editable install writes a .pth file that does not survive a repository
# path containing spaces, so the source directories go on the path here.
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "graphinvent")]

from parameters import config  # noqa: E402

TEMPLATE = REPO_ROOT / "config" / "slurm.sh.template"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a GraphINVENT2 job.")
    parser.add_argument(
        "job_dir",
        type=Path,
        help="job directory, e.g. experiments/my_experiment/jobs/my_job",
    )
    parser.add_argument(
        "--slurm",
        action="store_true",
        help="submit to SLURM instead of running here",
    )
    args = parser.parse_args()

    params = config.resolve(args.job_dir)

    job_dir = Path(params["job_dir"])
    for name in ("results", "checkpoints", "logs"):
        (job_dir / name).mkdir(parents=True, exist_ok=True)

    # Derived here rather than inside the job so that the recorded config holds
    # the feature vocabulary the job will actually use, not the empty
    # placeholders the merge leaves behind.
    constants = config.derive(params)
    resolved_path = job_dir / "results" / "config.resolved.yaml"
    with open(resolved_path, "w") as f:
        yaml.safe_dump(
            {key: getattr(constants, key) for key in params},
            f,
            sort_keys=True,
            default_flow_style=False,
        )
    print(f"* Resolved configuration written to {resolved_path}", flush=True)

    if args.slurm:
        script_path = write_slurm_script(params)
        print(f"* Submitting {script_path}", flush=True)
        subprocess.run(["sbatch", str(script_path)], check=True)
    else:
        import main as graphinvent_main

        graphinvent_main.run(constants)


def render_slurm_script(params: dict) -> str:
    """Render the one SLURM template for this job."""
    slurm = params["slurm"]
    job_dir = Path(params["job_dir"]).resolve()

    if not slurm["account"]:
        raise ValueError(
            "slurm.account is unset, and SLURM rejects a job without one.\n"
            "Set it in config/defaults.yaml, or per experiment:\n"
            "    slurm:\n"
            "      account: <your-project-id>\n"
            "Some clusters need a suffix on the account name for GPU jobs; see\n"
            "the comment on slurm.account in config/defaults.yaml."
        )

    # The partition is OPTIONAL, because not every cluster has one to name.
    # Arrhenius routes GPU and CPU work to `gpu` and `cpu`; Berzelius has a
    # single default partition and its own documented batch script passes no
    # `-p` at all, so a hard-coded `#SBATCH -p` there is a submission error
    # rather than a tuning choice. Left null on all three keys, no line is
    # written and the cluster's default applies.
    partition = slurm["partition"] or (
        slurm["partition_gpu"] if slurm["gpus"] else slurm["partition_cpu"]
    )

    # The account follows the partition. On Arrhenius a GPU job is charged to
    # `<project>-gpu` and a CPU job to the bare `<project>`, and submitting a
    # CPU job under the -gpu account is rejected. Honoring the suffix only in a
    # comment left every preprocess and screening job charged to the GPU
    # account, so this derives it instead of asking for it twice.
    account = slurm["account"]
    if slurm.get("account_cpu") and not slurm["gpus"]:
        account = slurm["account_cpu"]
    elif not slurm["gpus"] and account.endswith("-gpu"):
        account = account[: -len("-gpu")]

    extra = []
    if partition:
        extra.append(f"#SBATCH -p {partition}")
    if slurm["gpus"]:
        extra.append(f"#SBATCH --gpus={slurm['gpus']}")
    if slurm["memory"]:
        extra.append(f"#SBATCH --mem={slurm['memory']}")
    # Two keys that exist for Berzelius and are null elsewhere. `reservation`
    # reaches its `devel` lane, which is the right place for a first job and
    # for anything short; `constraint` picks an A100 by memory (`thin` is the
    # 40 GB card, `fat` the 80 GB one) on the Ampere half of the system. The
    # H200 nodes need neither: the GPU generation is selected by which login
    # node the job is submitted from, not by a batch directive.
    if slurm.get("reservation"):
        extra.append(f"#SBATCH --reservation={slurm['reservation']}")
    if slurm.get("constraint"):
        extra.append(f'#SBATCH -C "{slurm["constraint"]}"')

    # Container or interpreter. `slurm.container` names an Apptainer image built
    # from container/graphinvent.def, which is how a cluster job is meant to
    # run; null means run whatever interpreter rendered this script, which is
    # the laptop. Not a branch on the cluster -- it is a value under `slurm:`
    # that is set on one machine and null on another, exactly like `partition`.
    container = slurm.get("container")
    if container:
        # Apptainer binds $HOME and the current directory and nothing else, so
        # a repository or a data root on a project filesystem is invisible
        # inside the image unless it is named here. A relative data_root lives
        # under the repository and is already covered.
        binds = [str(REPO_ROOT)]
        data_root = Path(params["data_root"])
        if data_root.is_absolute():
            binds.append(str(data_root))
        run_command = " ".join(
            ["apptainer", "exec", "--nv"]
            + [f"-B {shlex.quote(b)}" for b in binds]
            + [shlex.quote(str(Path(container))), "python"]
        )
    else:
        run_command = shlex.quote(sys.executable)

    return TEMPLATE.read_text().format(
        account=account,
        job_name=job_dir.name,
        time=slurm["time"],
        ntasks=slurm["ntasks"],
        cpus_per_task=slurm["cpus_per_task"],
        resources="".join(line + "\n" for line in extra),
        # Absolute: sbatch resolves the log paths before the script runs cd.
        logs_dir=f"{job_dir}/logs/",
        modules="\n".join(f"module load {m}" for m in slurm["modules"]),
        # shlex.quote because a repository path may contain spaces.
        repo_root=shlex.quote(str(REPO_ROOT)),
        run_command=run_command,
        job_dir=shlex.quote(str(job_dir)),
    )


def write_slurm_script(params: dict) -> Path:
    """
    Write the rendered script to `run.sbatch` beside the config, so the
    submitted script can be read or resubmitted by hand.

    One file. It used to write a second copy to `logs/submit.sh` and submit
    That one, which nothing else in the tree names: `run.sbatch` is what
    CLAUDE.md's experiment layout, `.gitignore`, RUN.md's resubmission line and
    `scripts/render-sbatch.py` all refer to. So after `render-sbatch.py --all`
    the two files disagreed and `--slurm` submitted the stale one, beside a
    docstring claiming there is no second source of truth.
    """
    script_path = Path(params["job_dir"]) / "run.sbatch"
    script_path.write_text(render_slurm_script(params))
    return script_path


if __name__ == "__main__":
    main()
