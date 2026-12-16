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

from parameters import config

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


def _check_walltime(slurm: dict, job_dir: Path) -> None:
    """
    Refuse a walltime the cluster will reject anyway.

    Berzelius documents a 72-hour maximum, so `sbatch` rejects a longer job --
    but it does so at submission, which on a chain like preprocess -> train is
    after the expensive half has already run. Two jobs in this repository
    declared 128 and 86 hours until 2026-12-15 and neither could ever have been
    submitted. Failing here instead costs nothing and says what to do.

    `slurm.max_time` is the cluster's ceiling, not a preference: raising it does
    not raise the limit. Re-derive the walltime instead, by RUN.md's procedure.
    """
    limit = slurm.get("max_time")
    if not limit:
        return

    def seconds(value: str) -> int:
        # SLURM accepts days-hours:minutes:seconds; this repository writes
        # hours:minutes:seconds, where the hours field may exceed 24.
        days, _, rest = str(value).partition("-")
        if not rest:
            days, rest = "0", days
        parts = [int(p) for p in rest.split(":")]
        while len(parts) < 3:
            parts.append(0)
        h, m, s = parts[:3]
        return ((int(days) * 24 + h) * 60 + m) * 60 + s

    want, cap = seconds(slurm["time"]), seconds(limit)
    if want <= cap:
        return
    raise ValueError(
        f"{job_dir.parts[-3]}/{job_dir.name} asks for slurm.time "
        f"{slurm['time']}, above the cluster maximum of {limit}.\n"
        "SLURM would reject this at submission, which on a preprocess-then-train "
        "chain is after the preprocess job has already run.\n"
        "Re-derive the walltime rather than raising slurm.max_time, which is the "
        "cluster's limit and not a preference: measure a per-unit cost on a short "
        "job of the same type and run `python scripts/estimate-walltime.py "
        "--write`. RUN.md, \"The walltime estimation procedure\", has the steps.\n"
        "If the work genuinely does not fit in the cap, it has to be split and "
        "chained from a checkpoint; see CLAUDE.md on --dependency, which is an "
        "open interface decision rather than something this guard can take."
    )


def render_slurm_script(params: dict) -> str:
    """Render the one SLURM template for this job."""
    slurm = params["slurm"]
    job_dir = Path(params["job_dir"]).resolve()

    if not slurm["account"]:
        raise ValueError(
            "slurm.account is unset, and SLURM rejects a job without one.\n"
            "It is deliberately absent from this repository, which is public: an\n"
            "account identifies a funded project. Put it in your shell instead --\n"
            "`export BZ_PROJECT=<your account>` in ~/.bashrc -- and pass it in.\n"
            "`projinfo` prints it. Note that the account and the /proj directory\n"
            "name are DIFFERENT strings; see config/defaults.yaml."
        )

    _check_walltime(slurm, job_dir)

    # The partition is OPTIONAL for a GPU job: Berzelius' own documented batch
    # script passes no `-p` and its default partition is correct. It is NOT
    # optional for a CPU-only job, which is why `partition_cpu` is set rather
    # than null -- Berzelius terminates a job holding no GPU on a GPU resource,
    # so every `gpus: 0` job has to be steered to `berzelius-cpu`.
    partition = slurm["partition"] or (
        slurm["partition_gpu"] if slurm["gpus"] else slurm["partition_cpu"]
    )

    # One account serves both partitions on Berzelius. The suffix derivation
    # that used to live here -- charging a CPU job to the bare `<project>` and a
    # GPU job to `<project>-gpu` -- was an Arrhenius convention and went with
    # that cluster on 2026-12-15, along with the `account_cpu` key.
    account = slurm["account"]

    extra = []
    if partition:
        extra.append(f"#SBATCH -p {partition}")
    if slurm["gpus"]:
        extra.append(f"#SBATCH --gpus={slurm['gpus']}")
    if slurm["memory"]:
        extra.append(f"#SBATCH --mem={slurm['memory']}")
    # `reservation` reaches Berzelius' `devel`, `safe` and MIG lanes; `devel` is
    # the right place for a first job and for anything short.
    if slurm.get("reservation"):
        extra.append(f"#SBATCH --reservation={slurm['reservation']}")
    # `constraint` ONLY ON A GPU JOB. `thin` and `fat` name A100 memory variants
    # -- 40 GB and 80 GB -- so they describe GPU nodes and nothing else. The
    # CPU-only nodes match neither, and a CPU job carrying `-C thin` asks for a
    # node that cannot exist: SLURM leaves it pending indefinitely rather than
    # rejecting it, which is the worst of the three outcomes. Emitting it
    # unconditionally put `-C "thin"` on every preprocess job until 2026-12-15.
    # Hopper needs no constraint at all, so this stays null there.
    if slurm.get("constraint") and slurm["gpus"]:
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
