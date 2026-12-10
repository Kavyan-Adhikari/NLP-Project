# analyze.py
# Scores every model x condition run and writes tables, examples and figures under results/summary/.
# Partitions are pooled by default (no model is trained here), and runs missing segments are flagged and kept out of the figures.
import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import quantiles

from evaluate import ErrorCounts, is_runaway, normalize, word_errors
from musdb_lyrics import LyricsSegment, load_segments


# Giving each model a fixed color and marker by its position in experiment.json, so a model keeps its look in every figure.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
ERROR_COLORS = {"substitutions": "#257de0", "deletions": "#f47230", "insertions": "#00b894"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
BOOTSTRAP_RESAMPLES = 2000


# Starting the loading and scoring of runs part of the program.
@dataclass
class Cell:
    """
    One model x condition result: its predictions (pooled across partitions), timing, and the error counts scored from them.
    kept holds the error counts with runaway segments left out, and matched is how many selected segments have a prediction.
    """
    model: str
    parameters: str
    condition: str
    target_snr_db: float | None
    selected_segments: int
    predictions: dict[str, str]
    seconds: list[float]
    totals: ErrorCounts = field(default_factory=ErrorCounts)
    by_type: dict[str, ErrorCounts] = field(default_factory=lambda: defaultdict(ErrorCounts))
    segment_wers: list[float] = field(default_factory=list)
    runaways: list[tuple[LyricsSegment, str, int]] = field(default_factory=list)
    kept: ErrorCounts = field(default_factory=ErrorCounts)
    matched: int = 0
    segment_scores: dict[str, tuple[ErrorCounts, bool]] = field(default_factory=dict)

    @property
    def scored(self) -> int:
        """
        :return: number of segments scored
        """
        return len(self.segment_wers)

    @property
    def complete(self) -> bool:
        """
        :return: True only when every selected segment has a prediction
        """
        return self.matched >= self.selected_segments

    @property
    def coverage(self) -> float:
        """
        :return: share of selected segments that have a prediction
        """
        return self.matched / self.selected_segments if self.selected_segments else 0.0

    @property
    def median_segment_wer(self) -> float:
        """
        :return: the median per-segment WER
        """
        values = sorted(self.segment_wers)
        if not values:
            return 0.0
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2

    @property
    def runaway_rate(self) -> float:
        """
        :return: share of scored segments that are runaways
        """
        return len(self.runaways) / self.scored if self.scored else 0.0

    @property
    def seconds_per_segment(self) -> float | None:
        """
        :return: average transcription time per clip, or None if no timing was recorded
        """
        return sum(self.seconds) / len(self.seconds) if self.seconds else None


def condition_label(condition: dict) -> str:
    """
    Labels a condition for chart axes, adding its target SNR on a second line when it has one.

    :param condition: the condition's entry in experiment.json
    :return: e.g. "loud\n0 dB"
    """
    snr = condition.get("target_snr_db")
    if snr is None:
        return condition["id"]
    return f"{condition['id']}\n{snr:g} dB"


def load_cell(results_root: Path, model: dict, condition: dict, partitions, n_selected) -> Cell | None:
    """
    Collects one model x condition's predictions and per-clip timing from every selected partition's results folder.

    :param results_root: folder containing the results
    :param model: the model's entry in experiment.json
    :param condition: the condition's entry in experiment.json
    :param partitions: partitions to pool
    :param n_selected: number of segments selected for scoring
    :return: the unscored Cell, or None if no partition has results (so runs that never happened are skipped)
    """
    predictions: dict[str, str] = {}
    seconds: list[float] = []
    found = False
    for partition in partitions:
        run_dir = results_root / model["id"] / condition["id"] / partition
        pred_path = run_dir / "predictions.json"
        if not pred_path.is_file():
            continue
        found = True
        predictions.update(json.loads(pred_path.read_text(encoding="utf-8")))
        raw_path = run_dir / "raw_predictions.jsonl"
        if raw_path.is_file():
            for line in raw_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    elapsed = json.loads(line).get("elapsed_seconds")
                    if isinstance(elapsed, (int, float)):
                        seconds.append(elapsed)
    if not found:
        return None
    return Cell(
        model=model["id"],
        parameters=model.get("parameters", ""),
        condition=condition["id"],
        target_snr_db=condition.get("target_snr_db"),
        selected_segments=n_selected,
        predictions=predictions,
        seconds=seconds,
    )


def score(cell: Cell, segments: list[LyricsSegment]) -> None:
    """
    Scores only the segments that have a prediction, so an incomplete run gets flagged instead of padded with empty outputs.

    :param cell: the run to score (updated in place)
    :param segments: the selected lyric segments
    """
    for segment in segments:
        hypothesis = cell.predictions.get(segment.snippet_name)
        if hypothesis is None:
            continue
        cell.matched += 1
        counts = word_errors(segment.text, hypothesis)
        cell.totals += counts
        cell.by_type[segment.vocals_type] += counts
        if counts.reference_words:
            cell.segment_wers.append(counts.wer)
        # Setting runaway segments aside so "WER without runaways" can be computed from the rest.
        hypothesis_words = len(normalize(hypothesis))
        runaway = is_runaway(counts.reference_words, hypothesis_words)
        cell.segment_scores[segment.snippet_name] = (counts, runaway)
        if runaway:
            cell.runaways.append((segment, hypothesis, hypothesis_words))
        else:
            cell.kept += counts


@dataclass
class TrackBenefit:
    error_difference: int = 0
    reference_words: int = 0
    segments: int = 0

    def add(self, mixture: ErrorCounts, separated: ErrorCounts) -> None:
        self.error_difference += mixture.errors - separated.errors
        self.reference_words += mixture.reference_words
        self.segments += 1


@dataclass(frozen=True)
class SeparationBenefit:
    model: str
    mixture_condition: str
    separated_condition: str
    target_snr_db: float | None
    cohort: str
    tracks: int
    segments: int
    reference_words: int
    wer_benefit: float | None
    ci_95_low: float | None
    ci_95_high: float | None


def bootstrap_interval(
    tracks: list[TrackBenefit], rng: random.Random
) -> tuple[float | None, float | None]:
    """Resample whole paired tracks, computing a corpus WER difference in each draw."""
    if sum(track.reference_words > 0 for track in tracks) < 2:
        return None, None

    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = rng.choices(tracks, k=len(tracks))
        reference_words = sum(track.reference_words for track in sample)
        if reference_words:
            draws.append(sum(track.error_difference for track in sample) / reference_words)
    if len(draws) < 2:
        return None, None

    percentiles = quantiles(draws, n=40, method="inclusive")
    return percentiles[0], percentiles[-1]


def separation_benefits(
    cells: list[Cell], segments: list[LyricsSegment], conditions: list[dict], seed: int
) -> list[SeparationBenefit]:
    """Compare complete runs on identical segments, with and without paired runaways."""
    complete = {(cell.model, cell.condition): cell for cell in cells if cell.complete}
    mixtures = {condition["id"]: condition["separated_from"]
                for condition in conditions if condition.get("separated_from")}
    rng = random.Random(seed)
    results = []
    for separated in complete.values():
        mixture_condition = mixtures.get(separated.condition)
        if mixture_condition is None:
            continue
        mixture = complete.get((separated.model, mixture_condition))
        if mixture is None:
            continue

        all_tracks = defaultdict(TrackBenefit)
        non_runaway_tracks = defaultdict(TrackBenefit)
        for segment in segments:
            mixture_counts, mixture_runaway = mixture.segment_scores[segment.snippet_name]
            separated_counts, separated_runaway = separated.segment_scores[segment.snippet_name]
            track_key = (segment.partition, segment.track)
            all_tracks[track_key].add(mixture_counts, separated_counts)
            if not (mixture_runaway or separated_runaway):
                non_runaway_tracks[track_key].add(mixture_counts, separated_counts)

        for cohort, track_groups in (("all", all_tracks), ("paired_non_runaway", non_runaway_tracks)):
            tracks = list(track_groups.values())
            words = sum(track.reference_words for track in tracks)
            benefit = sum(track.error_difference for track in tracks) / words if words else None
            lower, upper = bootstrap_interval(tracks, rng)
            results.append(SeparationBenefit(
                model=separated.model,
                mixture_condition=mixture_condition,
                separated_condition=separated.condition,
                target_snr_db=separated.target_snr_db,
                cohort=cohort,
                tracks=len(tracks),
                segments=sum(track.segments for track in tracks),
                reference_words=words,
                wer_benefit=benefit,
                ci_95_low=lower,
                ci_95_high=upper,
            ))
    return results


# Starting the table outputs part of the program.
def write_separation_csv(benefits: list[SeparationBenefit], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[column.name for column in fields(SeparationBenefit)])
        writer.writeheader()
        writer.writerows(asdict(benefit) for benefit in benefits)


def write_csv(cells: list[Cell], path: Path) -> None:
    """
    Writes summary.csv with one row per model x condition.
    Error-type rates are per reference word, so they add up to the WER.

    :param cells: the scored runs
    :param path: path to summary.csv
    """
    fields = [
        "model", "parameters", "condition", "target_snr_db", "complete", "coverage",
        "segments_scored", "reference_words", "wer", "substitution_rate",
        "deletion_rate", "insertion_rate", "median_segment_wer", "runaway_rate",
        "wer_without_runaways", "wer_type_a", "wer_type_b", "wer_type_c",
        "seconds_per_segment",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in cells:
            words = c.totals.reference_words or 1
            sps = c.seconds_per_segment
            writer.writerow({
                "model": c.model,
                "parameters": c.parameters,
                "condition": c.condition,
                "target_snr_db": "" if c.target_snr_db is None else c.target_snr_db,
                "complete": c.complete,
                "coverage": f"{c.coverage:.4f}",
                "segments_scored": c.scored,
                "reference_words": c.totals.reference_words,
                "wer": f"{c.totals.wer:.4f}",
                "substitution_rate": f"{c.totals.substitutions / words:.4f}",
                "deletion_rate": f"{c.totals.deletions / words:.4f}",
                "insertion_rate": f"{c.totals.insertions / words:.4f}",
                "median_segment_wer": f"{c.median_segment_wer:.4f}",
                "runaway_rate": f"{c.runaway_rate:.4f}",
                "wer_without_runaways": f"{c.kept.wer:.4f}",
                **{
                    f"wer_type_{t}": f"{c.by_type[t].wer:.4f}" if t in c.by_type else ""
                    for t in "abc"
                },
                "seconds_per_segment": "" if sps is None else f"{sps:.4f}",
            })


def print_table(cells: list[Cell], conditions: list[dict]) -> None:
    """
    Prints three model x condition tables (corpus WER, WER without runaways, median per-segment WER).
    Incomplete runs are marked with * and runs with no predictions at all show "-".

    :param cells: the scored runs
    :param conditions: conditions from experiment.json, in display order
    """
    models = list(dict.fromkeys(c.model for c in cells))
    grid = {(c.model, c.condition): c for c in cells}
    cond_ids = [k["id"] for k in conditions if any(c.condition == k["id"] for c in cells)]
    for title, value in (
        ("Corpus WER", lambda c: c.totals.wer),
        ("WER without runaway segments", lambda c: c.kept.wer),
        ("Median per-segment WER", lambda c: c.median_segment_wer),
    ):
        print(f"\n{title}")
        print(f"{'model':24}" + "".join(f"{k:>12}" for k in cond_ids))
        for m in models:
            row = f"{m:24}"
            for k in cond_ids:
                c = grid.get((m, k))
                if c is None or c.matched == 0:
                    row += f"{'-':>12}"
                else:
                    mark = "" if c.complete else "*"
                    row += f"{value(c):11.1%}{mark or ' '}"
            print(row)
    if any(not c.complete for c in cells):
        print("\n* incomplete run: scored only on the segments it has; excluded from figures")
        for c in cells:
            if not c.complete:
                print(f"  {c.model} / {c.condition}: {c.matched} of {c.selected_segments} segments")


# Starting the figures part of the program.
def _style(ax, ylabel: str | None = None, percent: bool = True) -> None:
    """
    Applies the shared chart style (no top/right borders, light horizontal grid, muted axis text).

    :param ax: the chart to style
    :param ylabel: y-axis label, if any
    :param percent: True to show y values as percentages
    """
    from matplotlib.ticker import PercentFormatter

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT, fontsize=10)


def _model_style(model_index: int) -> dict:
    """
    Gives a model its fixed color and marker based on its position in experiment.json.

    :param model_index: the model's position in experiment.json
    :return: matplotlib line style settings
    """
    return {
        "color": SERIES_COLORS[model_index % len(SERIES_COLORS)],
        "marker": MARKERS[model_index % len(MARKERS)],
        "linewidth": 2,
        "markersize": 7,
        "markeredgecolor": "white",
        "markeredgewidth": 1.5,
    }


def _label_end(ax, x, y, text) -> None:
    """
    Queues a series name to be written just to the right of its last point, so lines can be read without the legend.
    The labels are drawn by _place_end_labels once the chart's layout is final.

    :param ax: the chart
    :param x: x position of the last point
    :param y: y position of the last point
    :param text: the label
    """
    ax._end_labels = getattr(ax, "_end_labels", []) + [(x, y, text)]


def _place_end_labels(fig, min_gap_points: float = 11) -> None:
    """
    Draws the queued end labels, nudging them apart vertically so labels of lines that end close together don't overlap.

    :param fig: the figure, after tight_layout
    :param min_gap_points: smallest vertical distance between two labels, in points
    """
    to_points = 72 / fig.dpi
    for ax in fig.axes:
        items = getattr(ax, "_end_labels", [])
        if not items:
            continue

        # Sorting the labels bottom to top in points and pushing each one up until it clears the one below.
        points = sorted((ax.transData.transform((x, y))[1] * to_points, x, y, text) for x, y, text in items)
        placed = []
        for target, *_ in points:
            placed.append(max(target, placed[-1] + min_gap_points) if placed else target)

        # Shifting the whole group back down by the average push, so labels stay centered on their lines.
        shift = sum(p - t[0] for p, t in zip(placed, points)) / len(points)
        for p, (target, x, y, text) in zip(placed, points):
            ax.annotate(
                text, (x, y), xytext=(6, p - shift - target), textcoords="offset points",
                va="center", fontsize=8.5, color=TEXT,
            )


def make_figures(cells: list[Cell], models: list[dict], conditions: list[dict], out: Path,
                 scope: str, benefits: list[SeparationBenefit]) -> list[Path]:
    """
    Draws every figure from the complete runs; incomplete runs never appear in figures.

    :param cells: the scored runs
    :param models: models from experiment.json
    :param conditions: conditions from experiment.json
    :param out: folder the figures are saved in
    :param scope: partitions and segment count, shown in the titles
    :param benefits: paired WER differences and bootstrap intervals
    :return: paths of the figures written
    """
    # Importing matplotlib here and using the non-interactive backend, so the script runs without a display and --no-figures skips it entirely.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    complete = [c for c in cells if c.complete]
    if not complete:
        return []
    out.mkdir(parents=True, exist_ok=True)
    model_index = {m["id"]: i for i, m in enumerate(models)}
    present_models = [m for m in models if any(c.model == m["id"] for c in complete)]
    present_conditions = [k for k in conditions if any(c.condition == k["id"] for c in complete)]
    x_labels = [condition_label(k) for k in present_conditions]

    # Placing separated conditions at the same x position as the mixture they came from (drawn as dashed lines), so the line charts keep one x axis of background levels instead of running loud -> quiet_sep.
    base_conditions = [k for k in present_conditions if not k.get("separated_from")]
    separated_conditions = [k for k in present_conditions if k.get("separated_from")]
    base_x = {k["id"]: x for x, k in enumerate(base_conditions)}
    base_labels = [condition_label(k) for k in base_conditions]
    grid = {(c.model, c.condition): c for c in complete}
    written = []

    def model_name(m):
        """
        :param m: the model's entry in experiment.json
        :return: e.g. "small (244M)"
        """
        return f"{m['id'].removeprefix('whisper-')} ({m.get('parameters', '?')})"

    def line_panel(ax, metric, label_ends=True):
        """
        Draws one line per model across the background levels, plus a dashed line for its separated results when they exist.

        :param ax: the chart
        :param metric: function giving the value to plot for a run
        :param label_ends: True to label each line at its end
        """
        for m in present_models:
            style = _model_style(model_index[m["id"]])
            pts = [(base_x[k["id"]], metric(grid[(m["id"], k["id"])]))
                   for k in base_conditions if (m["id"], k["id"]) in grid]
            if pts:
                px, py = zip(*pts)
                ax.plot(px, py, label=model_name(m), **style)
                if label_ends:
                    _label_end(ax, px[-1], py[-1], m["id"].removeprefix("whisper-"))
            sep = [(base_x[k["separated_from"]], metric(grid[(m["id"], k["id"])]))
                   for k in separated_conditions
                   if (m["id"], k["id"]) in grid and k["separated_from"] in base_x]
            if sep:
                sx, sy = zip(*sep)
                ax.plot(sx, sy, **{**style, "linestyle": "--", "markerfacecolor": "white",
                                   "markeredgecolor": style["color"]})
        ax.set_xticks(range(len(base_conditions)), base_labels)
        ax.set_xlim(-0.3, len(base_conditions) - 0.4)

    def add_style_key(handles, labels):
        """
        Adds a solid/dashed key to a legend when separated results are present.

        :param handles: the legend's line handles
        :param labels: the legend's labels
        :return: (handles, labels) with the key added
        """
        if not separated_conditions:
            return handles, labels
        from matplotlib.lines import Line2D
        handles = list(handles) + [
            Line2D([], [], color=TEXT_SECONDARY, linewidth=2, label="mixture / clean"),
            Line2D([], [], color=TEXT_SECONDARY, linewidth=2, linestyle="--", label="separated (Demucs)"),
        ]
        return handles, list(labels) + ["mixture / clean", "separated (Demucs)"]

    # Figure 1: WER at each background level, with corpus WER on the left and WER without runaways on the right.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    line_panel(axes[0], lambda c: c.totals.wer)
    axes[0].set_title("Corpus WER", loc="left", fontsize=11, color=TEXT)
    line_panel(axes[1], lambda c: c.kept.wer)
    axes[1].set_title("WER without runaway segments", loc="left", fontsize=11, color=TEXT)
    _style(axes[0], "Word error rate")
    _style(axes[1])
    axes[0].set_ylim(bottom=0)
    handles, labels = add_style_key(*axes[0].get_legend_handles_labels())
    fig.legend(handles, labels, frameon=False, ncol=len(labels), loc="upper left",
               bbox_to_anchor=(0.005, 0.93), fontsize=8.5)
    fig.suptitle(f"WER by background level ({scope})", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 0.97, 0.9))
    _place_end_labels(fig)
    written.append(out / "wer_vs_condition.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # Figure 2: model x condition heatmap of corpus WER, with each value written in its cell (white text on dark cells).
    data = np.full((len(present_models), len(present_conditions)), np.nan)
    for i, m in enumerate(present_models):
        for j, k in enumerate(present_conditions):
            if (m["id"], k["id"]) in grid:
                data[i, j] = grid[(m["id"], k["id"])].totals.wer
    fig, ax = plt.subplots(figsize=(1.6 * len(present_conditions) + 2.5, 0.7 * len(present_models) + 1.6))
    image = ax.imshow(data, cmap="Blues", vmin=0, vmax=np.nanmax(data), aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                dark = data[i, j] > 0.6 * np.nanmax(data)
                ax.text(j, i, f"{data[i, j]:.1%}", ha="center", va="center", fontsize=9,
                        color="white" if dark else TEXT)
    ax.set_xticks(range(len(present_conditions)), x_labels)
    ax.set_yticks(range(len(present_models)), [model_name(m) for m in present_models])
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Corpus WER ({scope})", loc="left", fontsize=11, color=TEXT)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, format=lambda v, _: f"{v:.0%}")
    fig.tight_layout()
    written.append(out / "heatmap_wer.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # Figure 3: one panel per condition, with a stacked bar per model splitting its errors into substitutions, deletions and insertions.
    fig, axes = plt.subplots(1, len(present_conditions), figsize=(3 * len(present_conditions) + 1, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, present_conditions):
        names = []
        for pos, m in enumerate(present_models):
            c = grid.get((m["id"], k["id"]))
            names.append(m["id"].removeprefix("whisper-"))
            bottom = 0.0
            if c is None:
                continue
            words = c.totals.reference_words or 1
            for kind, color in ERROR_COLORS.items():
                value = getattr(c.totals, kind) / words
                ax.bar(pos, value, bottom=bottom, width=0.7, color=color,
                       edgecolor="white", linewidth=1.5,
                       label=kind if pos == 0 else None)
                bottom += value
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_title(condition_label(k).replace("\n", " "), loc="left", fontsize=10, color=TEXT)
        _style(ax, "Errors per reference word" if ax is axes[0] else None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper right", fontsize=9)
    fig.suptitle(f"Error types ({scope})", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    written.append(out / "error_breakdown.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # Figure 4: WER by vocals type (one singer vs several singers), one panel per type.
    types = [t for t in "abc" if any(t in c.by_type for c in complete)]
    type_names = {"a": "a: one singer", "b": "b: several singers, same words",
                  "c": "c: several singers, different words"}
    fig, axes = plt.subplots(1, len(types), figsize=(4.2 * len(types), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, types):
        line_panel(ax, lambda c, t=t: c.by_type[t].wer, label_ends=(ax is axes[-1]))
        ax.set_title(type_names[t], loc="left", fontsize=10, color=TEXT)
        _style(ax, "Word error rate" if ax is axes[0] else None)
    # Fixing the shared y axis at 0 only after every panel is drawn, so its top fits all three panels.
    axes[0].set_ylim(bottom=0)
    handles, labels = add_style_key(*axes[0].get_legend_handles_labels())
    fig.legend(handles, labels, frameon=False, ncol=len(labels), loc="upper right", fontsize=9)
    fig.suptitle(f"WER by vocals type ({scope})", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    written.append(out / "wer_by_vocals_type.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # Figure 5: share of segments where the model got stuck repeating itself (runaway outputs).
    fig, ax = plt.subplots(figsize=(6.5, 4))
    line_panel(ax, lambda c: c.runaway_rate)
    _style(ax, "Share of segments")
    ax.set_ylim(bottom=0)
    from matplotlib.ticker import PercentFormatter
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.legend(*add_style_key(*ax.get_legend_handles_labels()), frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(f"Runaway outputs (>2x reference length)\n{scope}", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    written.append(out / "runaway_rate.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # Figure 6 (Claims 1 and 2): separation benefit, WER(mixture) - WER(separated), at each background level.
    # Above 0 means separation helped.
    # The right panel excludes any segment that ran away in either condition.
    if benefits:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        levels = [k for k in separated_conditions if k["separated_from"] in base_x]
        level_x = range(len(levels))
        benefit_grid = {(b.model, b.separated_condition, b.cohort): b for b in benefits}
        for ax, (title, cohort) in zip(axes, (("Corpus WER", "all"),
                                              ("WER on paired non-runaway segments", "paired_non_runaway"))):
            ax.axhline(0, color=TEXT_SECONDARY, linewidth=1)
            for m in present_models:
                pts = []
                style = _model_style(model_index[m["id"]])
                for x, k in zip(level_x, levels):
                    benefit = benefit_grid.get((m["id"], k["id"], cohort))
                    if benefit is None or benefit.wer_benefit is None:
                        continue
                    pts.append((x, benefit.wer_benefit))
                    if benefit.ci_95_low is not None:
                        ax.vlines(x, benefit.ci_95_low, benefit.ci_95_high,
                                  color=style["color"], linewidth=1, alpha=0.7)
                if pts:
                    px, py = zip(*pts)
                    ax.plot(px, py, label=model_name(m), **style)
                    _label_end(ax, px[-1], py[-1], m["id"].removeprefix("whisper-"))
            ax.set_xticks(list(level_x), [condition_label(next(b for b in base_conditions if b["id"] == k["separated_from"])) for k in levels])
            ax.set_xlim(-0.3, len(levels) - 0.4)
            ax.set_title(title, loc="left", fontsize=11, color=TEXT)
            _style(ax, "WER(mixture) - WER(separated)" if ax is axes[0] else None)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=len(labels), loc="upper left",
                   bbox_to_anchor=(0.005, 0.93), fontsize=8.5)
        fig.suptitle(f"Separation benefit with 95% track bootstrap intervals ({scope})",
                     x=0.01, ha="left", fontsize=12, color=TEXT)
        fig.tight_layout(rect=(0, 0, 0.97, 0.9))
        _place_end_labels(fig)
        written.append(out / "separation_benefit.png")
        fig.savefig(written[-1], dpi=200)
        plt.close(fig)

    # Figure 7: speed vs accuracy, one point per model, with seconds per segment and WER pooled over all of that model's complete runs.
    points = []
    for m in present_models:
        model_cells = [c for c in complete if c.model == m["id"] and c.seconds]
        if not model_cells:
            continue
        sps = sum(sum(c.seconds) for c in model_cells) / sum(len(c.seconds) for c in model_cells)
        wer = sum(c.totals.errors for c in model_cells) / sum(c.totals.reference_words for c in model_cells)
        points.append((m, sps, wer))
    if points:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for m, sps, wer in points:
            style = _model_style(model_index[m["id"]])
            style.pop("linewidth")
            ax.plot([sps], [wer], linestyle="none", **{**style, "markersize": 9})
            ax.annotate(model_name(m), (sps, wer), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=TEXT)
        from matplotlib.ticker import FuncFormatter

        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Seconds per segment (log scale, MLX on Apple Silicon)", color=TEXT, fontsize=10)
        _style(ax, "Corpus WER, all conditions")
        xs_ = [p[1] for p in points]
        ax.set_xlim(min(xs_) / 1.3, max(xs_) * 2.2)
        ax.set_ylim(0, max(p[2] for p in points) * 1.15)
        ax.set_title(f"Runtime vs accuracy ({scope})", loc="left", fontsize=11, color=TEXT)
        fig.tight_layout()
        written.append(out / "runtime_vs_wer.png")
        fig.savefig(written[-1], dpi=200)
        plt.close(fig)

    return written


# Starting the example transcriptions part of the program.
def write_examples(cells, segments, models, conditions, path: Path, n: int, seed: int) -> None:
    """
    Writes examples.md: a random sample of segments showing every model's output in every condition, then the 10 longest runaway outputs.

    :param cells: the scored runs
    :param segments: the selected lyric segments
    :param models: models from experiment.json
    :param conditions: conditions from experiment.json
    :param path: path to examples.md
    :param n: number of random segments to show
    :param seed: random seed, so the same segments are picked every time
    """
    complete = [c for c in cells if c.complete]
    grid = {(c.model, c.condition): c for c in complete}
    present_models = [m["id"] for m in models if any(c.model == m["id"] for c in complete)]
    present_conditions = [k["id"] for k in conditions if any(c.condition == k["id"] for c in complete)]
    lines = ["# Transcription examples", ""]
    if not complete:
        lines.append("No complete runs.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    def cell_text(text: str) -> str:
        """
        Escapes "|" so outputs don't break the markdown table, and shortens very long outputs (usually runaways).

        :param text: a transcription
        :return: the text, safe for a table cell and at most 120 characters
        """
        text = text.strip().replace("|", "\\|")
        return text if len(text) <= 120 else text[:117] + "..."

    rng = random.Random(seed)
    lines += [f"Random sample of {n} segments (seed {seed}).", ""]
    for segment in rng.sample(segments, min(n, len(segments))):
        lines += [
            f"## {segment.snippet_name} ({segment.partition}, type {segment.vocals_type})",
            "",
            f"**Reference:** {segment.text}",
            "",
            "| model | " + " | ".join(present_conditions) + " |",
            "|---|" + "---|" * len(present_conditions),
        ]
        for m in present_models:
            row = [m]
            for k in present_conditions:
                c = grid.get((m, k))
                row.append(cell_text(c.predictions.get(segment.snippet_name, "")) if c else "")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    runaways = sorted(
        ((c, seg, hyp, words) for c in complete for seg, hyp, words in c.runaways),
        key=lambda item: -item[3],
    )
    lines += ["# Longest runaway outputs", ""]
    for c, seg, hyp, words in runaways[:10]:
        lines += [
            f"- **{c.model} / {c.condition}**, {seg.snippet_name}: {words} words output"
            f" for {len(normalize(seg.text))} reference words  ",
            f"  reference: {seg.text}  ",
            f"  output: {cell_text(hyp)}",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Starting the command-line part of the program.
def main() -> None:
    """
    Reads the command-line options, scores every run, and writes the tables, examples and figures.
    """
    parser = argparse.ArgumentParser(
        description="Aggregate every model x condition run into one summary table, figures and transcription examples."
    )
    parser.add_argument("--config", default="experiment.json")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--out", default="results/summary")
    parser.add_argument("--partition", nargs="+", default=["train", "val", "test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--types", nargs="+", default=["a", "b", "c"], choices=["a", "b", "c"])
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    models = config["models"]
    # Leaving out "original", the single-song direct-media pilot, since it has no MUSDB segments to pool.
    conditions = [k for k in config["conditions"] if k["id"] != "original"]
    segments = load_segments(partitions=tuple(args.partition), vocals_types=tuple(args.types))
    scope = ", ".join(args.partition) + f"; {len(segments)} segments"

    cells = []
    for model in models:
        for condition in conditions:
            cell = load_cell(Path(args.results_root), model, condition, args.partition, len(segments))
            if cell is not None:
                score(cell, segments)
                cells.append(cell)
    if not cells:
        raise SystemExit(f"No predictions found under {args.results_root}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    benefits = separation_benefits(cells, segments, conditions, args.seed)
    write_csv(cells, out / "summary.csv")
    write_separation_csv(benefits, out / "separation_benefit.csv")
    write_examples(cells, segments, models, conditions, out / "examples.md", args.examples, args.seed)
    print_table(cells, conditions)
    written = [] if args.no_figures else make_figures(cells, models, conditions, out / "figures", scope, benefits)
    print(f"\nWrote {out / 'summary.csv'}, {out / 'separation_benefit.csv'}, {out / 'examples.md'}" +
          "".join(f"\n      {p}" for p in written))


if __name__ == "__main__":
    main()
