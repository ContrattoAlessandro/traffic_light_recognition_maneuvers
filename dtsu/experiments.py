"""Every model reported in the paper and the thesis, and how each one is trained, selected and compared.

This registry is the single source of truth for ``scripts/reproduce.py`` (export, training and evaluation commands)
and ``scripts/make_tables.py`` (the ablation table). ``tests/test_experiments.py`` checks that every ablation step
changes exactly what it claims to change.

The models:
- **R**, the main model: the factorized head with partial labels on DTLD, ATLAS, OpenLane-V2 and BDD100K,
  class-weighted cross-entropy, the label-swapping flip, input 1280. Three seeds.
- **M**, the baseline: the same detector with joint ``<moves>|<color>`` classes on OpenLane-V2 and D*_US (the data
  with maneuver labels), input 1024. Three seeds.
- The recipe ablation, one change per step: M -> F0 -> F7 -> F8 -> W -> WF -> R, with F8F (F8 + flip, no class
  weights) as the other order of the two long-tail steps, and S (input 1536) as the alternative to R that was not
  chosen. F0 separates the head from the first dataset without maneuver labels (ATLAS). Single seed (seed 0).

Published runs keep the folder names of the research log (``docs/EXPERIMENT_LOG.md``), so every number can be traced
to its entry. A model whose ``run`` is None has not been trained yet; ``scripts/reproduce.py`` writes it to
``runs/<name>``.
"""

from dataclasses import dataclass, fields

SOURCES = ("dtld", "atlas", "openlane", "bdd")
MOVES_SOURCES = ("openlane", "dtld_us")  # the training data of M (scripts/export_moves_set.py)


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    head: str = "factorized"  # "factorized" (R and its ablations) or "moves" (the baseline M)
    sources: tuple = SOURCES
    resolution: int = 1280
    epochs: int = 5
    batch_size: int = 4
    grad_accum: int = 4
    class_weights: float | None = 0.5  # power of the n_c ** -power weights of the pictogram / color cross-entropy
    flip_swap: bool = True
    seeds: tuple = (0,)  # None = trained without a seed
    run: str | None = None  # run folder of the published result; None = not trained yet
    selection: tuple | None = None  # (epoch, threshold) of the published run, chosen on the tune splits
    log: str = ""  # entry of docs/EXPERIMENT_LOG.md

    @property
    def dataset_dir(self):
        if self.head == "moves":
            return "data/train_moves"
        return "data/train_full" if self.sources == SOURCES else "data/train_" + "_".join(self.sources)

    def run_dir(self, seed=None):
        """The run a result is read from: the published run for the first seed (the default), else ``new_run_dir``."""
        if self.run is not None and seed in (None, self.seeds[0]):
            return self.run
        return self.new_run_dir(seed)

    def new_run_dir(self, seed=0):
        """Where a new training run is written (never over a published run)."""
        return f"runs/{self.name}" if seed in (0, None) else f"runs/{self.name}_seed{seed}"

    def recipe(self):
        """The training settings, the fields the ablation steps compare."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name in RECIPE_FIELDS}


RECIPE_FIELDS = ("head", "sources", "resolution", "epochs", "batch_size", "grad_accum", "class_weights", "flip_swap")
EFFECTIVE_BATCH = ("batch_size", "grad_accum")  # the same effective batch counts as the same recipe

EXPERIMENTS = {
    e.name: e
    for e in (
        Experiment(
            "M",
            "baseline: joint maneuver + color classes, data with maneuver labels only",
            head="moves",
            sources=MOVES_SOURCES,
            resolution=1024,
            epochs=4,
            class_weights=None,
            flip_swap=False,
            seeds=(None, 1, 2),
            run="runs/rfdetr_m_mix",
            selection=(1, 0.25),
            log="Exp 5",
        ),
        Experiment(
            "F0",
            "factorized head on the two datasets M draws from: DTLD + OpenLane-V2",
            sources=("dtld", "openlane"),
            resolution=1024,
            class_weights=None,
            flip_swap=False,
            run="runs/exp13_F0",
            selection=(3, 0.2),
            log="Exp 13",
        ),
        Experiment(
            "F7",
            "factorized head, partial labels: DTLD + ATLAS + OpenLane-V2",
            sources=("dtld", "atlas", "openlane"),
            resolution=1024,
            class_weights=None,
            flip_swap=False,
            run="runs/exp7_multi_F",
            selection=(3, 0.25),
            log="Exp 7",
        ),
        Experiment(
            "F8",
            "+ BDD100K train",
            resolution=1024,
            class_weights=None,
            flip_swap=False,
            run="runs/exp8_bdd_F",
            selection=(3, 0.45),
            log="Exp 8",
        ),
        Experiment(
            "W",
            "+ class-weighted cross-entropy (n_c^-0.5)",
            resolution=1024,
            flip_swap=False,
            run="runs/exp9_W",
            selection=(1, 0.25),
            log="Exp 9",
        ),
        Experiment(
            "F8F",
            "F8 + label-swapping flip, without class weights",
            resolution=1024,
            class_weights=None,
            run="runs/exp12_F8F",
            selection=(4, 0.35),
            log="Exp 12",
        ),
        Experiment(
            "WF",
            "+ label-swapping horizontal flip",
            resolution=1024,
            run="runs/exp9_WF",
            selection=(4, 0.35),
            log="Exp 9",
        ),
        Experiment(
            "R",
            "input 1024 -> 1280 px (main model)",
            seeds=(0, 1, 2),
            run="runs/exp10_R",
            selection=(2, 0.35),
            log="Exp 10",
        ),
        Experiment(
            "S",
            "input 1280 -> 1536 px (not chosen: twice the latency)",
            resolution=1536,
            batch_size=2,
            grad_accum=8,
            run="runs/exp11_S",
            selection=(2, 0.35),
            log="Exp 11",
        ),
    )
}


@dataclass(frozen=True)
class Step:
    """One ablation step: ``new`` against ``old``, paired on the same frames, in ``file``."""

    new: str
    old: str
    changes: tuple  # recipe fields that differ between the two models
    file: str  # result file pairing them (relative to results/)
    new_side: str = "a"  # side of the file that holds ``new`` ("a" = --run, "b" = --reference)


# The rows of the ablation table, in order. Each step but those from M changes one thing; M -> F0 changes the head, and
# with it the labels and the DTLD frames it can use (every frame, not only those of D*_US), and M has its own number
# of epochs. M -> F7 is the same comparison with ATLAS added.
STEPS = (
    Step("F0", "M", ("head", "sources", "epochs"), "ablation_recipe/F0_vs_M.json"),
    Step("F7", "F0", ("sources",), "ablation_recipe/F7_vs_F0.json"),
    Step("F7", "M", ("head", "sources", "epochs"), "ablation_recipe/F7_vs_M.json"),
    Step("F8", "F7", ("sources",), "ablation_recipe/F8_vs_F7.json"),
    Step("W", "F8", ("class_weights",), "ablation_recipe/W_vs_F8.json"),
    Step("F8F", "F8", ("flip_swap",), "ablation_recipe/F8F_vs_F8.json"),
    Step("WF", "W", ("flip_swap",), "ablation_recipe/WF_vs_W.json"),
    Step("WF", "F8F", ("class_weights",), "ablation_recipe/WF_vs_F8F.json"),
    Step("R", "WF", ("resolution",), "ablation_resolution/R_vs_1024.json"),
    Step("S", "R", ("resolution",), "ablation_resolution/R_vs_1536.json", new_side="b"),
)

# Each model's own metrics: (result file relative to results/, side). M's file comes from scripts/evaluate_moves.py.
RESULTS = {
    "M": ("M.json", "a"),
    "F0": ("ablation_recipe/F7_vs_F0.json", "b"),
    "F7": ("ablation_recipe/F8_vs_F7.json", "b"),
    "F8": ("ablation_recipe/F8_vs_F7.json", "a"),
    "W": ("ablation_recipe/W_vs_F8.json", "a"),
    "F8F": ("ablation_recipe/F8F_vs_F8.json", "a"),
    "WF": ("ablation_resolution/1024.json", "a"),
    "R": ("R.json", "a"),
    "S": ("ablation_resolution/1536.json", "a"),
}

LATENCY_MS = {1024: 22, 1280: 29.5, 1536: 54}  # network only, RTX 5070, bf16, batch 1

# The perception cells (``dtsu.evaluation.CELLS``) of the datasets that no model trains on. The out-of-domain score of
# the paper is the mean center AP over these five cells.
OOD_DATASETS = {"lisa": ("lisa_day", "lisa_night"), "s2tld": ("s2tld_720p", "s2tld_1080p"), "vzc": ("vzc_all",)}
OOD_AP = tuple(cell for cells in OOD_DATASETS.values() for cell in cells)


def differences(a, b):
    """Recipe fields in which experiments a and b differ (batch size and accumulation only if the effective batch
    differs)."""
    ra, rb = EXPERIMENTS[a].recipe(), EXPERIMENTS[b].recipe()
    diff = {k for k in RECIPE_FIELDS if ra[k] != rb[k]}
    if diff & set(EFFECTIVE_BATCH) and ra["batch_size"] * ra["grad_accum"] == rb["batch_size"] * rb["grad_accum"]:
        diff -= set(EFFECTIVE_BATCH)
    return tuple(k for k in RECIPE_FIELDS if k in diff)


# ------------------------------------------------------------------ commands
def export_command(exp):
    if exp.head == "moves":
        return ["scripts/export_moves_set.py", "--out", exp.dataset_dir]
    return ["scripts/export_training_set.py", "--out", exp.dataset_dir, "--sources", *exp.sources]


def train_command(exp, seed=0, out_dir=None):
    cmd = [
        "scripts/train.py",
        "--dataset-dir",
        exp.dataset_dir,
        "--out-dir",
        out_dir or exp.new_run_dir(seed),
        "--variant",
        "RFDETRMedium",
        "--resolution",
        str(exp.resolution),
        "--epochs",
        str(exp.epochs),
        "--batch-size",
        str(exp.batch_size),
        "--grad-accum",
        str(exp.grad_accum),
        "--lr",
        "1e-4",
        "--lr-encoder",
        "1.5e-4",
    ]
    if exp.head == "moves":
        cmd.append("--moves")
    if exp.class_weights is not None:
        cmd += ["--class-weights", str(exp.class_weights)]
    if exp.flip_swap:
        cmd.append("--flip-swap")
    if seed is not None:
        cmd += ["--seed", str(seed)]
    return cmd


def selection_args(exp, prefix=""):
    """``--epoch``/``--threshold`` of a published run (selected on the tune splits), else nothing (select now)."""
    if exp.selection is None or exp.run is None:
        return []
    return [f"--{prefix}epoch", str(exp.selection[0]), f"--{prefix}threshold", str(exp.selection[1])]


def evaluate_command(name, seed=0, run=None, out=None):
    """Selection on the tune splits and every metric of one run. Seeds other than the first go to results/seeds/
    (the publication protocol); a new run of a first seed goes to results/reproduced/, never over a published file."""
    exp = EXPERIMENTS[name]
    run = run or exp.new_run_dir(seed)
    if out is None:
        out = f"results/seeds/{name}_seed{seed}.json" if seed not in (0, None) else f"results/reproduced/{name}.json"
    script = "scripts/evaluate_moves.py" if exp.head == "moves" else "scripts/evaluate.py"
    return [script, "--run", run, "--out", out]


def step_command(step):
    """The command that writes ``step.file``: the "a" model is evaluated paired with the "b" model."""
    a, b = (step.new, step.old) if step.new_side == "a" else (step.old, step.new)
    ea, eb = EXPERIMENTS[a], EXPERIMENTS[b]
    out = "results/" + step.file
    if eb.head == "moves":  # M against a factorized model: M is --run, the factorized model the reference ("a")
        return [
            "scripts/evaluate_moves.py",
            "--run",
            eb.run_dir(),
            *selection_args(eb),
            "--reference",
            ea.run_dir(),
            *selection_args(ea, "reference-"),
            "--no-detection",
            "--out",
            out,
        ]
    return [
        "scripts/evaluate.py",
        "--run",
        ea.run_dir(),
        *selection_args(ea),
        "--reference",
        eb.run_dir(),
        *selection_args(eb, "reference-"),
        "--out",
        out,
    ]
