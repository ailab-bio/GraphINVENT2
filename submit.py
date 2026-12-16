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

    A longer job is rejected by `sbatch` -- but at submission, which on a chain
    like preprocess -> train is after the expensive half has already run. The
    Arrhenius documentation states no maximum and says to read the limit off
    `sinfo`, so `slurm.max_time` carries Berzelius' documented 72 hours as a
    placeholder until somebody checks. Two jobs in this repository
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
            "`export NAISS_PROJECT=<your project>` in ~/.bashrc -- and pass it in.\n"
            "`projinfo` prints it. Give the BASE string: Arrhenius requires a\n"
            "`-gpu` or `-cpu` suffix and this script appends the one the job's\n"
            "partition needs. See config/defaults.yaml."
        )

    _check_walltime(slurm, job_dir)

    # THE PARTITION IS NOT OPTIONAL ON ARRHENIUS. `cpu` is the default, so a GPU
    # job that names no partition is placed on CPU nodes with no GPU; and the
    # account suffix below has to agree with the partition, so the two are
    # derived from one thing, the job's own `gpus`.
    gpu_job = bool(slurm["gpus"])
    partition = slurm["partition"] or (
        slurm["partition_gpu"] if gpu_job else slurm["partition_cpu"]
    )

    # THE ACCOUNT CARRIES THE PARTITION on Arrhenius: the string must end in
    # `-gpu` to reach the GPU nodes and `-cpu` to reach the CPU and fat ones, so
    # `account` holds the base and the suffix is appended here. A value that
    # already carries either suffix is used as it stands, which is what makes an
    # explicit per-experiment override still work -- and what lets the Berzelius
    # variant, where one account serves both partitions, set the whole string.
    #
    # This derivation existed until 2026-12-15, was deleted with the Arrhenius
    # target, and is back with it. The difference is that it is now keyed off
    # the same `gpus` the partition is, so the two cannot disagree.
    account = slurm["account"]
    if not account.endswith(("-gpu", "-cpu")):
        account = f"{account}-gpu" if gpu_job else f"{account}-cpu"

    extra = []
    if partition:
        extra.append(f"#SBATCH -p {partition}")
    if gpu_job:
        extra.append(f"#SBATCH --gpus={slurm['gpus']}")
    if slurm["memory"]:
        extra.append(f"#SBATCH --mem={slurm['memory']}")
    # `reservation` is null on Arrhenius, which documents none; on Berzelius it
    # reaches that cluster's `devel`, `safe` and MIG lanes.
    if slurm.get("reservation"):
        extra.append(f"#SBATCH --reservation={slurm['reservation']}")
    # `constraint` ONLY ON A GPU JOB, and null on Arrhenius, which documents no
    # node features. Where one is set -- Berzelius' `thin` and `fat` name A100
    # memory variants -- it describes GPU nodes and nothing else: a CPU job
    # carrying `-C thin` asks for a node that cannot exist, and SLURM leaves it
    # pending indefinitely rather than rejecting it, which is the worst of the
    # three outcomes. Emitting it unconditionally put `-C "thin"` on every
    # preprocess job until 2026-12-15.
    if slurm.get("constraint") and gpu_job:
        extra.append(f'#SBATCH -C "{slurm["constraint"]}"')

    # Container or interpreter, and on Arrhenius there are TWO images because
    # the two partitions are two architectures: `gpu` is aarch64 (GH200 with Arm
    # Grace) and `cpu`/`fat` are x86-64 (AMD Turin). An image built for one does
    # not run on the other, so the pair is picked from `gpus` exactly as the
    # partition and the account suffix are. `container` is the explicit
    # override and wins over both.
    #
    # Null means run whatever interpreter rendered this script, which is the
    # laptop. Not a branch on the cluster -- these are values under `slurm:`
    # that are set on one machine and null on another, exactly like `partition`.
    container = slurm.get("container") or (
        slurm.get("container_gpu") if gpu_job else slurm.get("container_cpu")
    )
    if container:
        # Apptainer binds $HOME and the current directory and nothing else, so
        # a repository or a data root on a project filesystem is invisible
        # inside the image unless it is named here. A relative data_root lives
        # under the repository and is already covered.
        binds = [str(REPO_ROOT)]
        data_root = Path(params["data_root"])
        if data_root.is_absolute():
            binds.append(str(data_root))
        # `--nv` ONLY ON A GPU JOB. It binds the host's NVIDIA driver libraries
        # into the image, which a `gpus: 0` job on the `cpu` partition has no
        # use for: those nodes have no NVIDIA driver at all, so Apptainer warns
        # about files it cannot find, which reads like a broken image in a log
        # nobody is watching.
        nv = ["--nv"] if gpu_job else []
        run_command = " ".join(
            ["apptainer", "exec"]
            + nv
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
