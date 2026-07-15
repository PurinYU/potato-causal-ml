#!/usr/bin/env python3
"""
causal_design_adjustment.py
================================
Publication-ready causal-design and adjustment-set pipeline for the PEI
potato-yield study.

PURPOSE
-------
For a selected seasonal water-deficit/excess treatment (SS, MS, or LS), this
script:

1. Reads the study dataset and the season-specific candidate-Z table.
2. Runs the PC causal-discovery algorithm on numeric study variables.
3. Applies agronomic and temporal prior-knowledge constraints.
4. Converts the learned partially directed graph into a reproducible DAG.
5. Uses DoWhy to enumerate valid backdoor adjustment sets.
6. Separates common causes of treatment and yield (confounders) from
   outcome-predictive covariates (prognostic covariates).
7. Writes graph, adjustment-set, diagnostic, and metadata files.

The treatment season controls both the treatment column and candidate-Z input:

    SS -> "SS Water Def Excess" and "candidate_Z_SS.csv"
    MS -> "MS Water Def Excess" and "candidate_Z_MS.csv"
    LS -> "LS Water Def Excess" and "candidate_Z_LS.csv"

No source-code path needs to be edited when the season changes.

EXPECTED INPUTS
---------------
A. Study dataset (default)

    data_path/merged_yield_climate_soil.csv

Required identifier/query columns:

    PostalCode                  optional for graph learning; retained for checks
    Year                        optional for graph learning; retained for checks
    Yield t/ac                  outcome
    {SEASON} Water Def Excess   treatment, where SEASON is SS, MS, or LS

Every variable listed by the candidate-Z file must also exist in the study
CSV after aliases are applied. All causal-discovery variables must be numeric.

B. Season-specific candidate-Z table (default template)

    data_path/causal_candidates/candidate_Z_{season}.csv

Expected columns:

    controls          candidate adjustment/control variables
    outcome causes    optional variables known a priori to cause/predict yield

Blank cells are allowed. The union of nonblank values from these two columns is
used as the candidate node set. Values in "outcome causes" can optionally be
forced to point to the outcome in the final DAG.

Example execution
-----------------
Use generic publication paths:

    python causal_design_adjustment.py --season MS

Use explicit paths without editing the script:

    python causal_design_adjustment.py \
        --season MS \
        --data data_path/merged_yield_climate_soil.csv \
        --z-union-dir data_path/causal_candidates \
        --output-root outputs/causal_design

Switch treatment season only:

    python causal_design_adjustment.py --season SS
    python causal_design_adjustment.py --season MS
    python causal_design_adjustment.py --season LS

Main outputs
------------
For season MS, files are written under outputs/causal_design/MS/:

    MS_candidate_variables.csv
    MS_pc_cpdag_edges.csv
    MS_final_dag_edges.csv
    MS_edge_decisions.csv
    MS_adjustment_sets.csv
    MS_covariate_roles.csv
    MS_final_Z.csv
    MS_final_dag.dot
    MS_final_dag.png               when Graphviz is installed
    MS_causal_design_summary.json

Methodological notes
--------------------
* PC returns a CPDAG/partially directed graph. A fully directed acyclic graph is
  required by DoWhy. The final orientation is therefore obtained by combining
  PC adjacencies with explicit agronomic/temporal rules and a deterministic
  ordering for edges that remain statistically unoriented.
* The PC result and every orientation/reversal/removal decision are exported,
  so the knowledge-constrained DAG is auditable.
* Fisher-Z requires continuous data and can be numerically sensitive to exact
  or near-exact derived relationships. The script reports correlation-matrix
  rank and condition number before running PC. It never silently drops a node.
* The final_Z table contains the selected backdoor variables under "controls"
  and eligible outcome-only causes under "outcome causes". Descendants of the
  treatment are not included.

Dependencies
------------
    pip install pandas numpy scipy networkx pydot graphviz \
                causal-learn==0.1.4.8 dowhy==0.14

The Python graphviz package is sufficient for DOT output. The separate Graphviz
system application is required only to render PNG/PDF images.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd

try:
    import pydot
except ImportError as exc:  # pragma: no cover - dependency check
    raise ImportError("pydot is required. Install it with: pip install pydot") from exc

try:
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
except ImportError as exc:  # pragma: no cover - dependency check
    raise ImportError(
        "causal-learn is required. Install it with: pip install causal-learn==0.1.4.8"
    ) from exc

try:
    from dowhy.causal_identifier import BackdoorAdjustment, EstimandType
    from dowhy.causal_identifier.auto_identifier import AutoIdentifier
except ImportError as exc:  # pragma: no cover - dependency check
    raise ImportError("DoWhy is required. Install it with: pip install dowhy==0.14") from exc


LOGGER = logging.getLogger("causal_design")

VALID_SEASONS = ("SS", "MS", "LS")
OUTCOME_DEFAULT = "Yield t/ac"

# Publication-safe default paths. They are intentionally placeholders.
DATA_DEFAULT = Path("data_path/merged_yield_climate_soil.csv")
Z_UNION_DIR_DEFAULT = Path("data_path/causal_candidates")
Z_UNION_TEMPLATE_DEFAULT = "candidate_Z_{season}.csv"
OUTPUT_ROOT_DEFAULT = Path("outputs/causal_design")

# Explicit schema aliases. Add aliases here instead of changing source data
# silently elsewhere in the pipeline.
COLUMN_ALIASES: dict[str, str] = {
    "AWCmm": "AWC",
    "AWC mm": "AWC",
    "Yield_t/ac": "Yield t/ac",
    "Last_yield": "Lag Yield",
    "Moving_Avg": "Moving Avg",
}

HISTORICAL_YIELD_VARIABLES = frozenset({"Lag Yield", "Moving Avg"})
PREPLANT_CLIMATE_VARIABLES = frozenset({"Acc Rain bf Plant"})
SOIL_VARIABLES = frozenset(
    {
        "COFRAG",
        "VFSAND",
        "TSAND",
        "TSILT",
        "TCLAY",
        "ORGCARB",
        "PHCA",
        "PH2",
        "BASES",
        "CEC",
        "KSAT",
        "KP0",
        "KP33",
        "KP1500",
        "BD",
        "AWC",
        "AWCmm",
    }
)

STAGE_TIER = {"SS": 2, "MS": 3, "LS": 4, "GS": 5}


@dataclass(frozen=True)
class PipelineConfig:
    season: str
    data_path: str
    z_union_path: str
    output_dir: str
    treatment: str
    outcome: str
    alpha: float
    independence_test: str
    max_conditioning_set: int | None
    missing_strategy: str
    force_outcome_causes: bool
    render_png: bool


@dataclass(frozen=True)
class VariableInfo:
    name: str
    category: str
    stage: str | None
    tier: int
    within_stage_rank: int
    candidate_source: str

    @property
    def order_key(self) -> tuple[int, int, str]:
        return (self.tier, self.within_stage_rank, self.name.casefold())


def normalize_label(value: object) -> str:
    """Normalize a label for tolerant matching without changing output names."""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().casefold())


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    """Return unique nonblank strings while preserving their first occurrence."""
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        value = str(value).strip()
        if not value or value.casefold() == "nan" or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def resolve_z_union_path(
    explicit_path: str | None,
    z_union_dir: str,
    template: str,
    season: str,
) -> Path:
    """Resolve the candidate-Z path automatically from the selected season."""
    if explicit_path:
        return Path(explicit_path)

    formatted = template.format(season=season, SEASON=season)
    expected = Path(z_union_dir) / formatted
    if expected.exists():
        return expected

    # Tolerant fallback for spaces/underscores/hyphens and filename case.
    directory = Path(z_union_dir)
    if directory.exists():
        expected_norm = normalize_label(Path(formatted).stem)
        matches = [
            path
            for path in directory.glob("*.csv")
            if normalize_label(path.stem) == expected_norm
        ]
        if len(matches) == 1:
            LOGGER.warning("Using filename variant %s instead of %s", matches[0], expected)
            return matches[0]
        if len(matches) > 1:
            raise FileExistsError(
                f"Multiple candidate-Z files match season {season}: "
                + ", ".join(map(str, matches))
            )
    return expected


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read a CSV using common encodings and provide a useful failure message."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    errors: list[str] = []
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise UnicodeError(f"Could not decode {path}. Attempts: {' | '.join(errors)}")


def find_column(df: pd.DataFrame, requested_names: Sequence[str]) -> str | None:
    """Find a dataframe column using punctuation/case-insensitive matching."""
    lookup = {normalize_label(column): column for column in df.columns}
    for requested in requested_names:
        found = lookup.get(normalize_label(requested))
        if found is not None:
            return found
    return None


def apply_alias(name: str) -> str:
    """Apply an explicit variable-name alias."""
    return COLUMN_ALIASES.get(name.strip(), name.strip())


def load_candidate_variables(
    path: Path,
    treatment: str,
    outcome: str,
) -> tuple[list[str], list[str], pd.DataFrame]:
    """
    Load controls and known outcome causes from the season-specific candidate CSV.

    Returns
    -------
    controls, outcome_causes, audit_table
    """
    raw = read_csv_robust(path)
    controls_col = find_column(raw, ("controls", "control", "candidate controls"))
    outcome_col = find_column(
        raw,
        ("outcome causes", "outcome_causes", "outcome cause", "prognostic covariates"),
    )
    if controls_col is None and outcome_col is None:
        raise ValueError(
            f"{path} must contain at least one of: 'controls', 'outcome causes'. "
            f"Found columns: {list(raw.columns)}"
        )

    def values_from(column: str | None) -> list[tuple[str, str]]:
        if column is None:
            return []
        pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for raw_value in raw[column].dropna().astype(str).tolist():
            original = raw_value.strip()
            if not original or original.casefold() == "nan":
                continue
            resolved = apply_alias(original)
            if resolved in seen:
                continue
            seen.add(resolved)
            pairs.append((original, resolved))
        return pairs

    control_pairs = values_from(controls_col)
    outcome_pairs = values_from(outcome_col)

    # Treatment and outcome are query nodes, not candidate adjustment covariates.
    control_pairs = [pair for pair in control_pairs if pair[1] not in {treatment, outcome}]
    outcome_pairs = [pair for pair in outcome_pairs if pair[1] not in {treatment, outcome}]
    controls = [resolved for _, resolved in control_pairs]
    outcome_causes = [resolved for _, resolved in outcome_pairs]

    records: list[dict[str, object]] = []
    for source_name, pairs in (
        ("controls", control_pairs),
        ("outcome causes", outcome_pairs),
    ):
        for original, resolved in pairs:
            records.append(
                {
                    "original_variable": original,
                    "variable": resolved,
                    "candidate_source": source_name,
                    "alias_applied": original != resolved,
                }
            )

    audit = pd.DataFrame(records).drop_duplicates(
        subset=["variable", "candidate_source"], keep="first"
    )
    return controls, outcome_causes, audit


def parse_stage(name: str) -> str | None:
    """Extract GS/SS/MS/LS prefix from a seasonal feature name."""
    match = re.match(r"^(GS|SS|MS|LS)\s+", name.strip(), flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def stage_feature_rank(name: str) -> int:
    """
    Rank variables within a season according to physical/derived ordering.

    Lower values are oriented earlier when PC leaves an edge unresolved.
    """
    lowered = name.casefold()
    if "water def excess" in lowered:
        return 5
    if "acc etc" in lowered or re.search(r"\betc\b", lowered):
        return 4
    if "gdd" in lowered or "vpd" in lowered:
        return 3
    if "mean temp" in lowered and "min temp" not in lowered and "max temp" not in lowered:
        return 2
    # Min/max temperature, wind, radiation, and rainfall are treated as
    # observed meteorological drivers within the season.
    return 1


def classify_variable(
    name: str,
    treatment: str,
    outcome: str,
    candidate_sources: Mapping[str, str],
) -> VariableInfo:
    """Assign each node an agronomic category and deterministic causal order."""
    source = candidate_sources.get(name, "query node")
    if name == outcome:
        return VariableInfo(name, "outcome", None, 99, 0, source)
    if name in HISTORICAL_YIELD_VARIABLES:
        return VariableInfo(name, "historical_yield", None, 1, 0, source)
    if name in PREPLANT_CLIMATE_VARIABLES:
        return VariableInfo(name, "preplant_climate", None, 1, 0, source)
    if name in SOIL_VARIABLES:
        return VariableInfo(name, "soil", None, 0, 0, source)

    stage = parse_stage(name)
    if stage is not None:
        category = "treatment" if name == treatment else "seasonal_climate"
        return VariableInfo(
            name,
            category,
            stage,
            STAGE_TIER[stage],
            stage_feature_rank(name),
            source,
        )

    # Unknown measured baseline covariates are placed before seasonal variables.
    # They remain visible in the audit output so readers can explicitly classify
    # them if additional variables are added later.
    return VariableInfo(name, "unclassified_baseline", None, 1, 1, source)


def build_variable_metadata(
    nodes: Sequence[str],
    treatment: str,
    outcome: str,
    candidate_audit: pd.DataFrame,
) -> dict[str, VariableInfo]:
    source_map: dict[str, str] = {}
    if not candidate_audit.empty:
        grouped = candidate_audit.groupby("variable")["candidate_source"].apply(
            lambda s: "; ".join(unique_preserve_order(s.astype(str)))
        )
        source_map = grouped.to_dict()
    source_map[treatment] = "treatment query"
    source_map[outcome] = "outcome query"
    return {
        node: classify_variable(node, treatment, outcome, source_map)
        for node in nodes
    }


def is_climate_like(info: VariableInfo) -> bool:
    return info.category in {"preplant_climate", "seasonal_climate", "treatment"}


def direction_allowed(
    source: str,
    target: str,
    metadata: Mapping[str, VariableInfo],
    treatment: str,
    outcome: str,
) -> tuple[bool, str]:
    """Evaluate agronomic and temporal prior knowledge for source -> target."""
    if source == target:
        return False, "self-edge prohibited"

    src = metadata[source]
    dst = metadata[target]

    # Yield is terminal in the within-year causal graph.
    if source == outcome:
        return False, "yield cannot cause predictors"

    # Soil properties are treated as exogenous baseline attributes.
    if dst.category == "soil":
        return False, "soil variables have no incoming edges"

    # Pre-plant climate is temporally prior to all current-season variables.
    if dst.category == "preplant_climate":
        return False, "pre-plant climate has no incoming within-year edges"

    # Historical-yield encodings may point only to the current outcome. They
    # cannot be caused by current-year climate or other same-row covariates.
    if src.category == "historical_yield" and target != outcome:
        return False, "historical yield features may only affect yield"
    if dst.category == "historical_yield":
        return False, "current-row variables cannot cause historical yield"

    # Current climate variables cannot be caused by soil, historical yield, or
    # the current outcome. Earlier climate may precede later climate.
    if is_climate_like(dst) and not is_climate_like(src):
        return False, "climate nodes cannot be caused by non-climate covariates"

    # Enforce seasonal ordering (SS before MS before LS). GS aggregates are
    # placed after stage-specific variables when present.
    if src.stage is not None and dst.stage is not None:
        if STAGE_TIER[src.stage] > STAGE_TIER[dst.stage]:
            return False, "later-season variables cannot cause earlier-season variables"
        if src.stage == dst.stage and src.within_stage_rank > dst.within_stage_rank:
            return False, "derived within-season variables cannot cause their earlier drivers"

    # The treatment is not allowed to cause another same-stage weather driver.
    if source == treatment and is_climate_like(dst) and target != outcome:
        return False, "water-balance treatment cannot cause weather drivers"

    return True, "allowed"


def build_background_knowledge(
    nodes: Sequence[str],
    metadata: Mapping[str, VariableInfo],
    treatment: str,
    outcome: str,
    forced_outcome_causes: Sequence[str],
) -> tuple[BackgroundKnowledge, set[tuple[str, str]], pd.DataFrame]:
    """Construct causal-learn background knowledge and a complete rule audit."""
    bk = BackgroundKnowledge()
    graph_nodes = {name: GraphNode(name) for name in nodes}
    required: set[tuple[str, str]] = {(treatment, outcome)}
    required.update((variable, outcome) for variable in forced_outcome_causes)

    audit_rows: list[dict[str, object]] = []
    for source in nodes:
        for target in nodes:
            if source == target:
                continue
            allowed, reason = direction_allowed(
                source, target, metadata, treatment, outcome
            )
            is_required = (source, target) in required
            if is_required and not allowed:
                raise ValueError(
                    f"Required edge {source!r} -> {target!r} conflicts with prior rule: {reason}"
                )
            if not allowed:
                bk.add_forbidden_by_node(graph_nodes[source], graph_nodes[target])
            audit_rows.append(
                {
                    "source": source,
                    "target": target,
                    "allowed": allowed,
                    "required": is_required,
                    "rule_reason": reason,
                }
            )

    for source, target in sorted(required):
        bk.add_required_by_node(graph_nodes[source], graph_nodes[target])

    return bk, required, pd.DataFrame(audit_rows)


def prepare_pc_data(
    data: pd.DataFrame,
    nodes: Sequence[str],
    missing_strategy: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate, clean, and standardize the PC input matrix."""
    missing_columns = [node for node in nodes if node not in data.columns]
    if missing_columns:
        raise KeyError(
            "The following causal variables are absent from the study dataset: "
            + ", ".join(missing_columns)
        )

    numeric = data.loc[:, nodes].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    missing_before = numeric.isna().sum()

    if missing_strategy == "drop":
        cleaned = numeric.dropna(axis=0, how="any").copy()
    elif missing_strategy == "median":
        cleaned = numeric.fillna(numeric.median(numeric_only=True)).copy()
    else:  # pragma: no cover - argparse restricts values
        raise ValueError(f"Unknown missing strategy: {missing_strategy}")

    if cleaned.shape[0] < max(30, len(nodes) + 5):
        raise ValueError(
            f"Only {cleaned.shape[0]} complete observations remain for {len(nodes)} nodes. "
            "This is insufficient for a stable PC analysis."
        )

    standard_deviation = cleaned.std(axis=0, ddof=0)
    constant = standard_deviation[standard_deviation <= np.finfo(float).eps].index.tolist()
    if constant:
        raise ValueError(
            "PC cannot use constant variables. Remove or correct: " + ", ".join(constant)
        )

    standardized = (cleaned - cleaned.mean(axis=0)) / standard_deviation
    corr = np.corrcoef(standardized.to_numpy(dtype=float), rowvar=False)
    rank = int(np.linalg.matrix_rank(corr))
    condition = float(np.linalg.cond(corr))

    diagnostics = {
        "input_rows": int(len(data)),
        "pc_rows": int(len(standardized)),
        "rows_removed_or_imputed": int(len(data) - len(standardized))
        if missing_strategy == "drop"
        else int((missing_before > 0).sum()),
        "node_count": int(len(nodes)),
        "correlation_matrix_rank": rank,
        "correlation_matrix_condition_number": condition,
        "rank_deficiency": int(len(nodes) - rank),
        "missing_counts": {
            column: int(value)
            for column, value in missing_before.items()
            if int(value) > 0
        },
    }
    return standardized, diagnostics


def run_pc_discovery(
    standardized: pd.DataFrame,
    background_knowledge: BackgroundKnowledge,
    alpha: float,
    independence_test: str,
    max_conditioning_set: int | None,
):
    """Run stable PC using causal-learn."""
    return pc(
        data=standardized.to_numpy(dtype=float),
        alpha=alpha,
        indep_test=independence_test,
        stable=True,
        uc_rule=0,
        uc_priority=2,
        mvpc=False,
        background_knowledge=background_knowledge,
        verbose=False,
        show_progress=False,
        node_names=list(standardized.columns),
        max_k=max_conditioning_set,
    )


def extract_pc_edges(graph_matrix: np.ndarray, nodes: Sequence[str]) -> pd.DataFrame:
    """Convert causal-learn endpoint encoding to a readable CPDAG edge table."""
    rows: list[dict[str, object]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            ij = int(graph_matrix[i, j])
            ji = int(graph_matrix[j, i])
            if ij == 0 and ji == 0:
                continue
            if ij == -1 and ji == 1:
                relation = "directed"
                source, target = nodes[i], nodes[j]
            elif ij == 1 and ji == -1:
                relation = "directed"
                source, target = nodes[j], nodes[i]
            elif ij == -1 and ji == -1:
                relation = "undirected"
                source, target = nodes[i], nodes[j]
            elif ij == 1 and ji == 1:
                relation = "bidirected/conflict"
                source, target = nodes[i], nodes[j]
            else:
                relation = f"endpoint({ij},{ji})"
                source, target = nodes[i], nodes[j]
            rows.append(
                {
                    "node_a": nodes[i],
                    "node_b": nodes[j],
                    "pc_relation": relation,
                    "pc_source": source,
                    "pc_target": target,
                    "endpoint_a_to_b": ij,
                    "endpoint_b_to_a": ji,
                }
            )
    return pd.DataFrame(rows)


def orient_final_dag(
    nodes: Sequence[str],
    pc_edges: pd.DataFrame,
    metadata: Mapping[str, VariableInfo],
    treatment: str,
    outcome: str,
    required_edges: set[tuple[str, str]],
) -> tuple[nx.DiGraph, pd.DataFrame]:
    """
    Orient the CPDAG skeleton into a DAG using prior rules and a total order.

    The total order is used only when an adjacency remains unoriented or a PC
    direction conflicts with the specified agronomic ordering. Every decision
    is recorded in the returned audit table.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    decision_rows: list[dict[str, object]] = []

    edge_lookup: dict[frozenset[str], pd.Series] = {
        frozenset((row.node_a, row.node_b)): row
        for row in pc_edges.itertuples(index=False)
    }
    all_pairs = set(edge_lookup)
    all_pairs.update(frozenset(edge) for edge in required_edges)

    def choose_by_order(a: str, b: str) -> tuple[str, str]:
        return (a, b) if metadata[a].order_key < metadata[b].order_key else (b, a)

    for pair in sorted(all_pairs, key=lambda p: sorted(p)):
        if len(pair) != 2:
            continue
        a, b = sorted(pair)
        row = edge_lookup.get(pair)
        pc_relation = row.pc_relation if row is not None else "absent"
        pc_source = row.pc_source if row is not None else None
        pc_target = row.pc_target if row is not None else None

        required_match = [edge for edge in required_edges if frozenset(edge) == pair]
        if required_match:
            source, target = required_match[0]
            decision = "required prior edge"
            action = "added" if row is None else "oriented"
        else:
            allow_ab, reason_ab = direction_allowed(a, b, metadata, treatment, outcome)
            allow_ba, reason_ba = direction_allowed(b, a, metadata, treatment, outcome)

            if not allow_ab and not allow_ba:
                decision_rows.append(
                    {
                        "node_a": a,
                        "node_b": b,
                        "pc_relation": pc_relation,
                        "pc_source": pc_source,
                        "pc_target": pc_target,
                        "final_source": None,
                        "final_target": None,
                        "action": "removed",
                        "decision_basis": f"both directions forbidden: {reason_ab}; {reason_ba}",
                    }
                )
                continue
            if allow_ab and not allow_ba:
                source, target = a, b
                decision = f"only allowed direction; reverse forbidden because {reason_ba}"
            elif allow_ba and not allow_ab:
                source, target = b, a
                decision = f"only allowed direction; reverse forbidden because {reason_ab}"
            else:
                ordered_source, ordered_target = choose_by_order(a, b)
                if pc_relation == "directed" and pc_source == ordered_source:
                    source, target = pc_source, pc_target
                    decision = "PC direction agrees with agronomic total order"
                else:
                    source, target = ordered_source, ordered_target
                    decision = "agronomic total order resolved/overrode orientation"

            if pc_relation == "directed" and (source, target) == (pc_source, pc_target):
                action = "retained"
            elif pc_relation == "directed":
                action = "reversed"
            else:
                action = "oriented"

        allowed, reason = direction_allowed(source, target, metadata, treatment, outcome)
        if not allowed:
            raise RuntimeError(
                f"Internal error: selected final edge {source} -> {target} violates {reason}"
            )
        graph.add_edge(source, target)
        decision_rows.append(
            {
                "node_a": a,
                "node_b": b,
                "pc_relation": pc_relation,
                "pc_source": pc_source,
                "pc_target": pc_target,
                "final_source": source,
                "final_target": target,
                "action": action,
                "decision_basis": decision,
            }
        )

    if not nx.is_directed_acyclic_graph(graph):
        cycles = list(nx.simple_cycles(graph))
        raise RuntimeError(
            "Prior-constrained orientation produced a cycle. Review variable ordering. "
            f"First cycles: {cycles[:3]}"
        )
    return graph, pd.DataFrame(decision_rows)


def enumerate_adjustment_sets(
    graph: nx.DiGraph,
    treatment: str,
    outcome: str,
) -> tuple[list[tuple[str, ...]], tuple[str, ...], str]:
    """Use DoWhy's exhaustive backdoor identifier and return unique sets."""
    exhaustive_identifier = AutoIdentifier(
        estimand_type=EstimandType.NONPARAMETRIC_ATE,
        backdoor_adjustment=BackdoorAdjustment.BACKDOOR_EXHAUSTIVE,
        optimize_backdoor=False,
    )
    adjustment_objects = exhaustive_identifier.identify_backdoor(
        graph=graph,
        action_nodes=[treatment],
        outcome_nodes=[outcome],
        observed_nodes=list(graph.nodes),
    )

    sets: list[tuple[str, ...]] = []
    for adjustment in adjustment_objects:
        values = getattr(adjustment, "adjustment_variables", ()) or ()
        cleaned = tuple(sorted(set(values)))
        if cleaned not in sets:
            sets.append(cleaned)
    sets.sort(key=lambda values: (len(values), values))
    if not sets:
        raise RuntimeError(
            f"DoWhy did not identify a valid backdoor adjustment set for {treatment} -> {outcome}."
        )

    # DoWhy's default identifier may retain superfluous variables. For the
    # downstream model we use the smallest enumerated valid set, with a
    # lexical tie-break for complete reproducibility.
    default_set = sets[0]
    lines = [
        "DoWhy backdoor identification",
        f"Treatment: {treatment}",
        f"Outcome: {outcome}",
        f"Number of valid sets: {len(sets)}",
        f"Selected smallest set: {list(default_set)}",
        "",
        "All valid sets:",
    ]
    lines.extend(f"  {index + 1}. {list(values)}" for index, values in enumerate(sets))
    return sets, default_set, "\n".join(lines) + "\n"


def classify_covariate_roles(
    graph: nx.DiGraph,
    candidates: Sequence[str],
    treatment: str,
    outcome: str,
    adjustment_sets: Sequence[tuple[str, ...]],
    default_set: tuple[str, ...],
    declared_outcome_causes: Sequence[str],
    metadata: Mapping[str, VariableInfo],
) -> pd.DataFrame:
    """Classify candidate nodes using ancestry and treatment-descendant status."""
    ancestors_t = nx.ancestors(graph, treatment)

    # Remove arrows leaving treatment before identifying common causes and
    # prognostic causes. This prevents a pure treatment cause (for example,
    # rainfall -> water balance -> yield) from being mislabeled as a confounder
    # merely because it reaches yield through the treatment's causal effect.
    backdoor_graph = graph.copy()
    backdoor_graph.remove_edges_from(list(backdoor_graph.out_edges(treatment)))
    ancestors_y = nx.ancestors(backdoor_graph, outcome)
    descendants_t = nx.descendants(graph, treatment)
    any_adjustment = set().union(*(set(s) for s in adjustment_sets)) if adjustment_sets else set()
    default_adjustment = set(default_set)
    declared = set(declared_outcome_causes)

    rows: list[dict[str, object]] = []
    for variable in candidates:
        if variable in descendants_t:
            role = "treatment descendant (exclude from adjustment)"
        elif variable in ancestors_t and variable in ancestors_y:
            role = "confounder/common cause"
        elif variable in ancestors_y and variable not in ancestors_t:
            role = "prognostic/outcome-only cause"
        elif variable in ancestors_t and variable not in ancestors_y:
            role = "treatment predictor only"
        else:
            role = "other/no directed ancestral path"

        rows.append(
            {
                "variable": variable,
                "graph_role": role,
                "category": metadata[variable].category,
                "stage": metadata[variable].stage,
                "ancestor_of_treatment": variable in ancestors_t,
                "ancestor_of_outcome": variable in ancestors_y,
                "descendant_of_treatment": variable in descendants_t,
                "declared_outcome_cause": variable in declared,
                "in_default_backdoor_set": variable in default_adjustment,
                "in_any_backdoor_set": variable in any_adjustment,
            }
        )
    return pd.DataFrame(rows)


def build_final_z_table(
    role_table: pd.DataFrame,
    default_set: Sequence[str],
) -> pd.DataFrame:
    """
    Create a downstream-ready two-column Z table.

    controls: DoWhy-selected default backdoor variables.
    outcome causes: eligible prognostic covariates not already in controls.
    """
    controls = sorted(set(default_set))
    prognostic = sorted(
        set(
            role_table.loc[
                (role_table["graph_role"] == "prognostic/outcome-only cause")
                & (~role_table["descendant_of_treatment"]),
                "variable",
            ].astype(str)
        )
        - set(controls)
    )
    length = max(len(controls), len(prognostic), 1)
    return pd.DataFrame(
        {
            "controls": controls + [None] * (length - len(controls)),
            "outcome causes": prognostic + [None] * (length - len(prognostic)),
        }
    )


def graph_to_edge_table(
    graph: nx.DiGraph,
    metadata: Mapping[str, VariableInfo],
) -> pd.DataFrame:
    rows = []
    for source, target in sorted(graph.edges()):
        rows.append(
            {
                "source": source,
                "target": target,
                "source_category": metadata[source].category,
                "target_category": metadata[target].category,
                "source_stage": metadata[source].stage,
                "target_stage": metadata[target].stage,
            }
        )
    return pd.DataFrame(rows)


def write_graph_files(
    graph: nx.DiGraph,
    metadata: Mapping[str, VariableInfo],
    dot_path: Path,
    png_path: Path,
    render_png: bool,
) -> bool:
    """Write a DOT graph and, when Graphviz is available, a PNG rendering."""
    dot = pydot.Dot(graph_type="digraph", rankdir="LR", overlap="false")
    shape_by_category = {
        "outcome": "doubleoctagon",
        "treatment": "hexagon",
        "soil": "box",
        "historical_yield": "component",
        "preplant_climate": "parallelogram",
        "seasonal_climate": "ellipse",
        "unclassified_baseline": "diamond",
    }
    for node in graph.nodes:
        info = metadata[node]
        dot.add_node(
            pydot.Node(
                node,
                label=node,
                shape=shape_by_category.get(info.category, "ellipse"),
            )
        )
    for source, target in graph.edges:
        dot.add_edge(pydot.Edge(source, target))
    dot.write_raw(str(dot_path))

    if not render_png:
        return False
    if shutil.which("dot") is None:
        LOGGER.warning(
            "Graphviz executable 'dot' was not found. DOT file was written, but PNG was skipped."
        )
        return False
    dot.write_png(str(png_path))
    return True


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_outputs(
    config: PipelineConfig,
    candidate_audit: pd.DataFrame,
    metadata: Mapping[str, VariableInfo],
    pc_edges: pd.DataFrame,
    final_graph: nx.DiGraph,
    edge_decisions: pd.DataFrame,
    prior_audit: pd.DataFrame,
    adjustment_sets: Sequence[tuple[str, ...]],
    default_set: tuple[str, ...],
    estimand_text: str,
    role_table: pd.DataFrame,
    final_z: pd.DataFrame,
    data_diagnostics: Mapping[str, object],
) -> dict[str, str]:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = config.season

    paths = {
        "candidate_variables": out / f"{prefix}_candidate_variables.csv",
        "pc_edges": out / f"{prefix}_pc_cpdag_edges.csv",
        "final_edges": out / f"{prefix}_final_dag_edges.csv",
        "edge_decisions": out / f"{prefix}_edge_decisions.csv",
        "prior_rules": out / f"{prefix}_prior_rules.csv",
        "adjustment_sets": out / f"{prefix}_adjustment_sets.csv",
        "roles": out / f"{prefix}_covariate_roles.csv",
        "final_z": out / f"{prefix}_final_Z.csv",
        "dot": out / f"{prefix}_final_dag.dot",
        "png": out / f"{prefix}_final_dag.png",
        "estimand": out / f"{prefix}_identified_estimand.txt",
        "summary": out / f"{prefix}_causal_design_summary.json",
    }

    metadata_df = pd.DataFrame([asdict(metadata[name]) for name in metadata]).rename(
        columns={"name": "variable"}
    )
    candidate_full = (
        candidate_audit.merge(metadata_df, on="variable", how="outer")
        if not candidate_audit.empty
        else metadata_df.copy()
    )
    candidate_full.to_csv(paths["candidate_variables"], index=False)
    pc_edges.to_csv(paths["pc_edges"], index=False)
    graph_to_edge_table(final_graph, metadata).to_csv(paths["final_edges"], index=False)
    edge_decisions.to_csv(paths["edge_decisions"], index=False)
    prior_audit.to_csv(paths["prior_rules"], index=False)
    role_table.to_csv(paths["roles"], index=False)
    final_z.to_csv(paths["final_z"], index=False)

    adjustment_rows = [
        {
            "set_id": f"backdoor_{index + 1}",
            "n_variables": len(values),
            "variables": " | ".join(values),
            "is_default": tuple(values) == tuple(default_set),
        }
        for index, values in enumerate(adjustment_sets)
    ]
    pd.DataFrame(adjustment_rows).to_csv(paths["adjustment_sets"], index=False)
    paths["estimand"].write_text(estimand_text, encoding="utf-8")

    png_written = write_graph_files(
        final_graph,
        metadata,
        paths["dot"],
        paths["png"],
        config.render_png,
    )

    summary = {
        "config": asdict(config),
        "software": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "networkx": nx.__version__,
            "causal-learn": package_version("causal-learn"),
            "dowhy": package_version("dowhy"),
        },
        "data_diagnostics": dict(data_diagnostics),
        "graph": {
            "pc_adjacencies": int(len(pc_edges)),
            "final_dag_nodes": int(final_graph.number_of_nodes()),
            "final_dag_edges": int(final_graph.number_of_edges()),
            "is_dag": bool(nx.is_directed_acyclic_graph(final_graph)),
        },
        "adjustment": {
            "number_of_valid_backdoor_sets": int(len(adjustment_sets)),
            "default_backdoor_set": list(default_set),
            "all_backdoor_sets": [list(values) for values in adjustment_sets],
            "final_model_controls": final_z["controls"].dropna().tolist(),
            "final_model_outcome_causes": final_z["outcome causes"].dropna().tolist(),
        },
        "output_files": {
            key: str(path)
            for key, path in paths.items()
            if key != "png" or png_written
        },
    }
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {key: str(value) for key, value in paths.items() if key != "png" or png_written}


def run_pipeline(args: argparse.Namespace) -> dict[str, object]:
    season = args.season.upper()
    treatment = args.treatment or f"{season} Water Def Excess"
    outcome = args.outcome
    z_path = resolve_z_union_path(
        args.z_union_path,
        args.z_union_dir,
        args.z_union_template,
        season,
    )
    output_dir = Path(args.output_root) / season

    config = PipelineConfig(
        season=season,
        data_path=str(Path(args.data)),
        z_union_path=str(z_path),
        output_dir=str(output_dir),
        treatment=treatment,
        outcome=outcome,
        alpha=args.alpha,
        independence_test=args.independence_test,
        max_conditioning_set=args.max_conditioning_set,
        missing_strategy=args.missing_strategy,
        force_outcome_causes=args.force_outcome_causes,
        render_png=args.render_png,
    )

    LOGGER.info("Season: %s", season)
    LOGGER.info("Treatment: %s", treatment)
    LOGGER.info("Outcome: %s", outcome)
    LOGGER.info("Candidate-Z file: %s", z_path)

    study_data = read_csv_robust(Path(args.data))
    controls, outcome_causes, candidate_audit = load_candidate_variables(
        z_path, treatment, outcome
    )
    candidates = unique_preserve_order([*controls, *outcome_causes])
    nodes = unique_preserve_order([*candidates, treatment, outcome])

    # Validate dataset names after aliases were resolved in the candidate file.
    missing = [name for name in nodes if name not in study_data.columns]
    if missing:
        raise KeyError(
            "Candidate/query variables missing from the study dataset: "
            + ", ".join(missing)
        )

    metadata = build_variable_metadata(nodes, treatment, outcome, candidate_audit)
    forced = outcome_causes if args.force_outcome_causes else []
    background, required_edges, prior_audit = build_background_knowledge(
        nodes, metadata, treatment, outcome, forced
    )

    pc_data, data_diagnostics = prepare_pc_data(
        study_data, nodes, args.missing_strategy
    )
    condition = float(data_diagnostics["correlation_matrix_condition_number"])
    rank_deficiency = int(data_diagnostics["rank_deficiency"])
    if rank_deficiency > 0 or not math.isfinite(condition) or condition > 1e12:
        LOGGER.warning(
            "The selected variables contain exact/near-exact derived relationships "
            "(rank deficiency=%s, condition number=%.3g). PC completed with the "
            "requested CI test, but this diagnostic must be retained with the analysis.",
            rank_deficiency,
            condition,
        )

    causal_graph = run_pc_discovery(
        pc_data,
        background,
        args.alpha,
        args.independence_test,
        args.max_conditioning_set,
    )
    pc_edges = extract_pc_edges(causal_graph.G.graph, nodes)
    final_graph, edge_decisions = orient_final_dag(
        nodes,
        pc_edges,
        metadata,
        treatment,
        outcome,
        required_edges,
    )

    adjustment_sets, default_set, estimand_text = enumerate_adjustment_sets(
        final_graph, treatment, outcome
    )
    role_table = classify_covariate_roles(
        final_graph,
        candidates,
        treatment,
        outcome,
        adjustment_sets,
        default_set,
        outcome_causes,
        metadata,
    )
    final_z = build_final_z_table(role_table, default_set)

    outputs = write_outputs(
        config,
        candidate_audit,
        metadata,
        pc_edges,
        final_graph,
        edge_decisions,
        prior_audit,
        adjustment_sets,
        default_set,
        estimand_text,
        role_table,
        final_z,
        data_diagnostics,
    )

    result = {
        "config": config,
        "outputs": outputs,
        "default_adjustment_set": default_set,
        "all_adjustment_sets": adjustment_sets,
        "final_z": final_z,
        "role_table": role_table,
    }
    LOGGER.info("Final DAG: %d nodes, %d edges", final_graph.number_of_nodes(), final_graph.number_of_edges())
    LOGGER.info("Default backdoor set: %s", list(default_set))
    LOGGER.info("Outputs written to: %s", output_dir)
    return result


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PC + prior knowledge + DoWhy adjustment-set pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--season",
        required=True,
        choices=VALID_SEASONS,
        type=str.upper,
        help="Treatment season. Automatically selects treatment and candidate-Z filename.",
    )
    parser.add_argument("--data", default=str(DATA_DEFAULT), help="Merged study CSV.")
    parser.add_argument(
        "--z-union-dir",
        default=str(Z_UNION_DIR_DEFAULT),
        help="Directory containing season-specific candidate-Z CSV files.",
    )
    parser.add_argument(
        "--z-union-template",
        default=Z_UNION_TEMPLATE_DEFAULT,
        help="Candidate-Z filename template. Use {season} or {SEASON} placeholder.",
    )
    parser.add_argument(
        "--z-union-path",
        default=None,
        help="Optional explicit candidate-Z path; overrides directory/template resolution.",
    )
    parser.add_argument(
        "--output-root",
        default=str(OUTPUT_ROOT_DEFAULT),
        help="Root output directory; a season subdirectory is created automatically.",
    )
    parser.add_argument(
        "--treatment",
        default=None,
        help="Optional treatment-column override. Default: '{season} Water Def Excess'.",
    )
    parser.add_argument("--outcome", default=OUTCOME_DEFAULT, help="Outcome column.")
    parser.add_argument("--alpha", type=float, default=0.05, help="PC CI-test alpha.")
    parser.add_argument(
        "--independence-test",
        default="fisherz",
        choices=("fisherz", "kci", "fastkci", "rcit"),
        help="Conditional-independence test used inside PC.",
    )
    parser.add_argument(
        "--max-conditioning-set",
        type=int,
        default=None,
        help="Maximum PC conditioning-set size. None allows PC to stop naturally.",
    )
    parser.add_argument(
        "--missing-strategy",
        choices=("drop", "median"),
        default="drop",
        help="Treatment of missing values before PC.",
    )
    parser.add_argument(
        "--force-outcome-causes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force variables listed under 'outcome causes' to point to yield.",
    )
    parser.add_argument(
        "--render-png",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render DAG PNG when the Graphviz system executable is installed.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )
    try:
        run_pipeline(args)
    except Exception as exc:
        LOGGER.error("Pipeline failed: %s", exc)
        if args.log_level == "DEBUG":
            raise
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
