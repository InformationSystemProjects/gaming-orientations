from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import (
    DatasetBundle, ensure_progression_continuous_columns, match_columns,
    progression_continuous_column_names,
)
from .specs import ModelSpec


_SAFE = re.compile(r"[^A-Za-z0-9_]+")


def safe_name(name: str) -> str:
    cleaned = _SAFE.sub("_", name).strip("_")
    return cleaned or "var"


def is_binary(series: pd.Series) -> bool:
    values = set(pd.to_numeric(series, errors="coerce").dropna().unique().tolist())
    return len(values) <= 2 and values.issubset({0, 1, 0.0, 1.0})


@dataclass
class DesignTransform:
    predictor_names: List[str]
    predictor_means: Dict[str, float]
    predictor_scales: Dict[str, float]
    player_control_names: List[str]
    player_control_means: Dict[str, float]
    player_control_scales: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predictor_names": self.predictor_names,
            "predictor_means": self.predictor_means,
            "predictor_scales": self.predictor_scales,
            "player_control_names": self.player_control_names,
            "player_control_means": self.player_control_means,
            "player_control_scales": self.player_control_scales,
        }


@dataclass
class PreparedModelData:
    spec: ModelSpec
    frame: pd.DataFrame
    players: pd.DataFrame
    id_col: str
    outcome: np.ndarray
    group_index: np.ndarray
    predictor_names: List[str]
    x: np.ndarray
    player_control_names: List[str]
    x_player: np.ndarray
    transform: DesignTransform
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedJointData:
    spec: ModelSpec
    frame_all: pd.DataFrame
    players: pd.DataFrame
    id_col: str
    predictor_names: List[str]
    player_control_names: List[str]
    x_all: np.ndarray
    x_player: np.ndarray
    group_all: np.ndarray
    y_play: np.ndarray
    x_conversion: np.ndarray
    group_conversion: np.ndarray
    y_conversion: np.ndarray
    x_amount: np.ndarray
    group_amount: np.ndarray
    y_amount: np.ndarray
    transform: DesignTransform
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedSelectionData:
    spec: ModelSpec
    frame_all: pd.DataFrame
    players: pd.DataFrame
    id_col: str
    predictor_names: List[str]
    player_control_names: List[str]
    x_all: np.ndarray
    x_player: np.ndarray
    group_all: np.ndarray
    y_selection: np.ndarray
    selected_mask: np.ndarray
    y_log_amount_selected: np.ndarray
    transform: DesignTransform
    metadata: Dict[str, Any] = field(default_factory=dict)


def ensure_h3_multiplayer_measures(d: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    """Create pre-specified alternative multiplayer measures used by the H3 audit.

    Existing cached Parquet files from R5.x remain valid because these columns are
    derived lazily at model-preparation time. No completed result is changed.
    """
    id_col = config["data"]["id_col"]
    primary = config["columns"]["multiplayer"]

    # Primary same-day binary context: any party of at least two players.
    if primary in d.columns:
        any_today = pd.to_numeric(d[primary], errors="coerce").fillna(0.0)
        d["MP_AnyToday"] = (any_today > 0).astype("int8")
    elif "pve_party_max" in d.columns:
        party_max = pd.to_numeric(d["pve_party_max"], errors="coerce").fillna(0.0)
        d["MP_AnyToday"] = (party_max >= 2).astype("int8")
        d[primary] = d["MP_AnyToday"]

    # Continuous same-day dose: number of teammates, not total party size.
    if "pve_party_max" in d.columns:
        party_max = pd.to_numeric(d["pve_party_max"], errors="coerce").fillna(0.0).clip(lower=0.0)
        d["MP_TeammatesToday"] = (party_max - 1.0).clip(lower=0.0)

    # Any multiplayer exposure in the prior seven-day window. Prefer the historical
    # rolling maximum, then fall back to positive party-size/frequency aggregates.
    if "pve_party_max_7d" in d.columns:
        lag_max = pd.to_numeric(d["pve_party_max_7d"], errors="coerce").fillna(0.0)
        d["MP_AnyLag7"] = (lag_max >= 2).astype("int8")
    elif "pve_party_size_sum_7d" in d.columns:
        lag_sum = pd.to_numeric(d["pve_party_size_sum_7d"], errors="coerce").fillna(0.0)
        d["MP_AnyLag7"] = (lag_sum > 0).astype("int8")
    elif "team_n_7d" in d.columns:
        lag_n = pd.to_numeric(d["team_n_7d"], errors="coerce").fillna(0.0)
        d["MP_AnyLag7"] = (lag_n > 0).astype("int8")

    # Prior seven-day intensity and frequency. Logged source columns are retained as
    # supplied; raw counts are transformed with log1p.
    if "log_pve_party_size_sum_7d" in d.columns:
        d["MP_PartyIntensityLag7"] = pd.to_numeric(
            d["log_pve_party_size_sum_7d"], errors="coerce"
        ).fillna(0.0)
    elif "pve_party_size_sum_7d" in d.columns:
        raw = pd.to_numeric(d["pve_party_size_sum_7d"], errors="coerce").fillna(0.0).clip(lower=0.0)
        d["MP_PartyIntensityLag7"] = np.log1p(raw)

    if "log_team_n_7d" in d.columns:
        d["MP_TeamFrequencyLag7"] = pd.to_numeric(d["log_team_n_7d"], errors="coerce").fillna(0.0)
    elif "team_n_7d" in d.columns:
        raw = pd.to_numeric(d["team_n_7d"], errors="coerce").fillna(0.0).clip(lower=0.0)
        d["MP_TeamFrequencyLag7"] = np.log1p(raw)

    # Hybrid/Mundlak decomposition separates the situational within-player contrast
    # from stable player propensity to use multiplayer. This is descriptive rather
    # than a claim of causal identification.
    if "MP_AnyToday" in d.columns and id_col in d.columns:
        grouped = d.groupby(id_col, sort=False)["MP_AnyToday"]
        between = grouped.transform("mean")
        d["MP_BetweenPlayer"] = between.astype(float)
        d["MP_WithinPlayerToday"] = d["MP_AnyToday"].astype(float) - between.astype(float)
        # Exact historical Appendix-A2 eligibility rule: the player experienced
        # at least one multiplayer player-day during the observed panel. This is
        # a sample restriction, not a competing day-level moderator.
        d["MP_EverPlayer"] = grouped.transform("max").astype("int8")

    return d


# Backward-compatible private alias for code imported from R5.7-R5.9.
_ensure_h3_multiplayer_measures = ensure_h3_multiplayer_measures


def _add_derived_columns(
    frame: pd.DataFrame,
    spec: ModelSpec,
    config: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    d = frame.copy()
    cols = config["columns"]
    d = ensure_h3_multiplayer_measures(d, config)
    # Continuous progression controls are lazily aliased only for the two
    # progression robustness tasks, avoiding extra copies in every worker.
    z_col, z_sq_col = progression_continuous_column_names(config)
    referenced = set(spec.predictors) | set(spec.controls)
    if spec.moderator:
        referenced.add(spec.moderator)
    for left, right in spec.interactions:
        referenced.update((left, right))
    if referenced.intersection({z_col, z_sq_col}):
        d, _progression_audit = ensure_progression_continuous_columns(d, config, metadata)
    if "purchase_log1p" not in d.columns and "purchase_amount_raw" in d.columns:
        raw_purchase = pd.to_numeric(d["purchase_amount_raw"], errors="coerce").fillna(0.0).clip(lower=0.0)
        d["purchase_log1p"] = np.log1p(raw_purchase)
    elif "purchase_log1p" not in d.columns and "logPurchase" in d.columns:
        # Backward compatibility with prepared 2018 caches where the source already
        # contains the manuscript's transformed purchase measure.
        d["purchase_log1p"] = pd.to_numeric(d["logPurchase"], errors="coerce")
    if spec.feature_set == "relative_ac":
        a = cols["agentic_continuous"]
        c = cols["communal_continuous"]
        if a not in d.columns or c not in d.columns:
            raise ValueError(f"Relative A/C requires {a} and {c}")
        d["RCommunalBi"] = (pd.to_numeric(d[c], errors="coerce") > pd.to_numeric(d[a], errors="coerce")).astype("int8")

    if "Event" in spec.controls and "Event" not in d.columns:
        date_col = config["data"]["date_col"]
        if date_col not in d.columns:
            raise ValueError("Event control requires a date column")
        d["Event"] = (pd.to_datetime(d[date_col]) >= pd.Timestamp(config["analysis"]["event_cutoff"])).astype("int8")

    for left, right in spec.interactions:
        if left not in d.columns or right not in d.columns:
            raise ValueError(f"Interaction {left} x {right} requires both columns")
        interaction_name = f"{left}__X__{right}"
        d[interaction_name] = pd.to_numeric(d[left], errors="coerce") * pd.to_numeric(d[right], errors="coerce")
    return d


def resolve_predictors(frame: pd.DataFrame, spec: ModelSpec, config: Mapping[str, Any]) -> List[str]:
    pca_prefix = {
        "data_driven": "DD_PC",
        "data_driven_pca3": "DD3_PC",
        "data_driven_pca90": "DD90_PC",
    }.get(spec.feature_set)
    if pca_prefix is not None:
        pattern = rf"{re.escape(pca_prefix)}\d+"
        selected = sorted(
            [col for col in frame.columns if re.fullmatch(pattern, col)],
            key=lambda name: int(name.replace(pca_prefix, "")),
        )
        if not selected:
            raise ValueError(
                f"Data-driven benchmark {spec.feature_set} requested but {pca_prefix}* columns are absent"
            )
        return selected
    if spec.feature_set == "raw_behaviors":
        selected = match_columns(frame.columns.tolist(), config["columns"]["raw_action_patterns"])
        if not selected:
            raise ValueError("Raw-behavior benchmark requested but no action columns matched")
        return selected
    if spec.feature_set == "controls_only":
        return []
    return list(spec.predictors)


def _prepare_player_table(
    bundle: DatasetBundle,
    filtered: pd.DataFrame,
    player_controls: Sequence[str],
) -> pd.DataFrame:
    ids = filtered[[bundle.id_col]].drop_duplicates().copy()
    players = bundle.players.copy()
    missing = [col for col in player_controls if col not in players.columns]
    if missing:
        # Some panels already carry player controls. Use one observation per player as a fallback.
        panel_available = [col for col in missing if col in filtered.columns]
        if panel_available:
            fallback = filtered[[bundle.id_col] + panel_available].groupby(bundle.id_col, as_index=False).first()
            players = players.merge(fallback, on=bundle.id_col, how="left")
        still_missing = [col for col in player_controls if col not in players.columns]
        if still_missing:
            raise ValueError(f"Missing player-level controls: {still_missing}")
    players = ids.merge(players, on=bundle.id_col, how="left", validate="one_to_one")
    for col in player_controls:
        players[col] = pd.to_numeric(players[col], errors="coerce")
        players[col] = players[col].fillna(players[col].median())
    players = players.reset_index(drop=True)
    players["_group_index"] = np.arange(len(players), dtype="int32")
    return players


def _fit_transform(
    frame: pd.DataFrame,
    players: pd.DataFrame,
    predictors: Sequence[str],
    player_controls: Sequence[str],
    standardize: bool,
) -> DesignTransform:
    p_means: Dict[str, float] = {}
    p_scales: Dict[str, float] = {}
    for col in predictors:
        values = pd.to_numeric(frame[col], errors="coerce")
        if standardize and not is_binary(values):
            mean = float(values.mean())
            scale = float(values.std(ddof=0))
            if not np.isfinite(scale) or scale == 0:
                scale = 1.0
        else:
            mean, scale = 0.0, 1.0
        p_means[col] = mean
        p_scales[col] = scale

    pc_means: Dict[str, float] = {}
    pc_scales: Dict[str, float] = {}
    for col in player_controls:
        values = pd.to_numeric(players[col], errors="coerce")
        mean = float(values.mean())
        scale = float(values.std(ddof=0)) if standardize and not is_binary(values) else 1.0
        if not np.isfinite(scale) or scale == 0:
            scale = 1.0
        pc_means[col] = mean
        pc_scales[col] = scale

    return DesignTransform(
        predictor_names=list(predictors),
        predictor_means=p_means,
        predictor_scales=p_scales,
        player_control_names=list(player_controls),
        player_control_means=pc_means,
        player_control_scales=pc_scales,
    )


def _apply_transform_matrix(frame: pd.DataFrame, names: Sequence[str], means: Mapping[str, float], scales: Mapping[str, float]) -> np.ndarray:
    if not names:
        return np.zeros((len(frame), 0), dtype=float)
    columns = []
    for col in names:
        if col not in frame.columns:
            raise ValueError(f"Prediction/design frame is missing column {col}")
        values = pd.to_numeric(frame[col], errors="coerce").fillna(means[col]).to_numpy(dtype=float)
        columns.append((values - means[col]) / scales[col])
    return np.column_stack(columns)


def _filter_frame(frame: pd.DataFrame, expression: Optional[str]) -> pd.DataFrame:
    if not expression:
        return frame.copy()
    try:
        return frame.query(expression, engine="python").copy()
    except Exception as exc:
        raise ValueError(f"Invalid sample_filter {expression!r}: {exc}") from exc


def prepare_model_data(
    bundle: DatasetBundle,
    spec: ModelSpec,
    config: Mapping[str, Any],
    transform: Optional[DesignTransform] = None,
) -> PreparedModelData:
    if (
        spec.outcome in {"log_positive_amount", "purchase_amount_raw"}
        and bundle.metadata.get("raw_purchase_amount_available") is False
    ):
        raise ValueError(
            "Exact positive-amount model is unavailable because the source contains only an "
            "undocumented transformed purchase variable rather than raw monetary amounts."
        )
    d = _add_derived_columns(bundle.panel, spec, config, bundle.metadata)
    predictors = resolve_predictors(d, spec, config)
    interactions = [f"{left}__X__{right}" for left, right in spec.interactions]
    all_predictors = list(dict.fromkeys(predictors + list(spec.controls) + ([spec.moderator] if spec.moderator else []) + interactions))

    missing = [col for col in all_predictors + [spec.outcome] if col not in d.columns]
    if missing:
        raise ValueError(f"Model {spec.model_id} is missing columns: {missing}")

    d = _filter_frame(d, spec.sample_filter)
    d[spec.outcome] = pd.to_numeric(d[spec.outcome], errors="coerce")
    d = d.dropna(subset=[spec.outcome]).copy()
    if d.empty:
        raise ValueError(f"Model {spec.model_id} has no observations after filtering")

    players = _prepare_player_table(bundle, d, spec.player_controls)
    d = d.merge(players[[bundle.id_col, "_group_index"]], on=bundle.id_col, how="inner", validate="many_to_one")

    if transform is None:
        transform = _fit_transform(
            d,
            players,
            all_predictors,
            spec.player_controls,
            bool(config["analysis"]["standardize_continuous_predictors"]),
        )
    x = _apply_transform_matrix(d, transform.predictor_names, transform.predictor_means, transform.predictor_scales)
    x_player = _apply_transform_matrix(
        players,
        transform.player_control_names,
        transform.player_control_means,
        transform.player_control_scales,
    )
    binary_families = {"bernoulli", "random_slope_bernoulli"}
    y = d[spec.outcome].to_numpy(dtype=int if spec.family in binary_families else float)

    return PreparedModelData(
        spec=spec,
        frame=d,
        players=players,
        id_col=bundle.id_col,
        outcome=y,
        group_index=d["_group_index"].to_numpy(dtype="int32"),
        predictor_names=transform.predictor_names,
        x=x,
        player_control_names=transform.player_control_names,
        x_player=x_player,
        transform=transform,
        metadata={
            "n_observations": int(len(d)),
            "n_players": int(len(players)),
            "sample_filter": spec.sample_filter,
            "predictors": transform.predictor_names,
            "player_controls": transform.player_control_names,
        },
    )


def prepare_joint_data(
    bundle: DatasetBundle,
    spec: ModelSpec,
    config: Mapping[str, Any],
) -> PreparedJointData:
    if bundle.metadata.get("raw_purchase_amount_available") is False:
        raise ValueError("Joint hurdle requires identifiable raw purchase amounts")
    d = _add_derived_columns(bundle.panel, spec, config, bundle.metadata)
    predictors = resolve_predictors(d, spec, config)
    interaction_names = [f"{left}__X__{right}" for left, right in spec.interactions]
    all_predictors = list(dict.fromkeys(
        predictors + list(spec.controls) + ([spec.moderator] if spec.moderator else []) + interaction_names
    ))
    required = all_predictors + ["played", "conversion", "purchase_amount_raw"]
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError(f"Joint model is missing columns: {missing}")

    d = d.dropna(subset=["played"]).copy()
    players = _prepare_player_table(bundle, d, spec.player_controls)
    d = d.merge(players[[bundle.id_col, "_group_index"]], on=bundle.id_col, how="inner", validate="many_to_one")
    transform = _fit_transform(
        d,
        players,
        all_predictors,
        spec.player_controls,
        bool(config["analysis"]["standardize_continuous_predictors"]),
    )
    x_all = _apply_transform_matrix(d, all_predictors, transform.predictor_means, transform.predictor_scales)
    x_player = _apply_transform_matrix(players, spec.player_controls, transform.player_control_means, transform.player_control_scales)

    conversion_mask = d["played"].astype(int).to_numpy() == 1
    amount_mask = (d["played"].astype(int).to_numpy() == 1) & (d["conversion"].astype(int).to_numpy() == 1)
    return PreparedJointData(
        spec=spec,
        frame_all=d,
        players=players,
        id_col=bundle.id_col,
        predictor_names=all_predictors,
        player_control_names=list(spec.player_controls),
        x_all=x_all,
        x_player=x_player,
        group_all=d["_group_index"].to_numpy(dtype="int32"),
        y_play=d["played"].astype(int).to_numpy(),
        x_conversion=x_all[conversion_mask],
        group_conversion=d.loc[conversion_mask, "_group_index"].to_numpy(dtype="int32"),
        y_conversion=d.loc[conversion_mask, "conversion"].astype(int).to_numpy(),
        x_amount=x_all[amount_mask],
        group_amount=d.loc[amount_mask, "_group_index"].to_numpy(dtype="int32"),
        y_amount=d.loc[amount_mask, "purchase_amount_raw"].astype(float).to_numpy(),
        transform=transform,
        metadata={
            "n_observations_play": int(len(d)),
            "n_observations_conversion": int(conversion_mask.sum()),
            "n_observations_amount": int(amount_mask.sum()),
            "n_players": int(len(players)),
            "predictors": all_predictors,
            "player_controls": list(spec.player_controls),
        },
    )


def prepare_heckman_selection_data(
    bundle: DatasetBundle,
    spec: ModelSpec,
    config: Mapping[str, Any],
) -> PreparedSelectionData:
    """Prepare a Bayesian Heckman-type purchase-selection sensitivity model.

    The selection equation is conversion among engaged player-days. The outcome equation is
    log(raw RMB) among positive purchasers. Identification is distributional unless the user
    adds a defensible exclusion variable to spec.controls.
    """
    if bundle.metadata.get("raw_purchase_amount_available") is False:
        raise ValueError("Heckman selection sensitivity requires identifiable raw purchase amounts")
    d = _add_derived_columns(bundle.panel, spec, config, bundle.metadata)
    predictors = resolve_predictors(d, spec, config)
    all_predictors = list(dict.fromkeys(predictors + list(spec.controls)))
    required = all_predictors + ["played", "conversion", "purchase_amount_raw"]
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError(f"Selection model is missing columns: {missing}")
    d = d[pd.to_numeric(d["played"], errors="coerce").fillna(0).astype(int) == 1].copy()
    if d.empty:
        raise ValueError("Selection model has no engaged player-days")
    d["conversion"] = pd.to_numeric(d["conversion"], errors="coerce").fillna(0).astype(int)
    d["purchase_amount_raw"] = pd.to_numeric(d["purchase_amount_raw"], errors="coerce")
    players = _prepare_player_table(bundle, d, spec.player_controls)
    d = d.merge(players[[bundle.id_col, "_group_index"]], on=bundle.id_col, how="inner", validate="many_to_one")
    transform = _fit_transform(
        d, players, all_predictors, spec.player_controls,
        bool(config["analysis"]["standardize_continuous_predictors"]),
    )
    x_all = _apply_transform_matrix(d, all_predictors, transform.predictor_means, transform.predictor_scales)
    x_player = _apply_transform_matrix(
        players, spec.player_controls, transform.player_control_means, transform.player_control_scales
    )
    selected = (d["conversion"].to_numpy(dtype=int) == 1) & (d["purchase_amount_raw"].to_numpy(dtype=float) > 0)
    if selected.sum() < 10 or (~selected).sum() < 10:
        raise ValueError("Selection model requires both purchasers and non-purchasers")
    return PreparedSelectionData(
        spec=spec, frame_all=d, players=players, id_col=bundle.id_col,
        predictor_names=all_predictors, player_control_names=list(spec.player_controls),
        x_all=x_all, x_player=x_player,
        group_all=d["_group_index"].to_numpy(dtype="int32"),
        y_selection=d["conversion"].to_numpy(dtype="int8"),
        selected_mask=selected,
        y_log_amount_selected=np.log(d.loc[selected, "purchase_amount_raw"].to_numpy(dtype=float)),
        transform=transform,
        metadata={
            "n_observations_selection": int(len(d)),
            "n_observations_amount": int(selected.sum()),
            "n_nonpurchase": int((~selected).sum()),
            "n_players": int(len(players)),
            "predictors": all_predictors,
            "player_controls": list(spec.player_controls),
            "identification": "functional-form plus correlated player effects; no exclusion restriction unless configured",
        },
    )


def _linear_predictor(pm, pt, prepared: PreparedModelData, priors: Mapping[str, Any]):
    n_players = len(prepared.players)
    intercept = pm.Normal("intercept", mu=0.0, sigma=float(priors["intercept_sd"]))
    eta_player = intercept
    stored = ["intercept"]

    if prepared.player_control_names:
        gamma = pm.Normal(
            "gamma_player",
            mu=0.0,
            sigma=float(priors["coefficient_sd"]),
            shape=len(prepared.player_control_names),
        )
        eta_player = eta_player + pt.dot(prepared.x_player, gamma)
        stored.append("gamma_player")

    sigma_player = pm.HalfNormal("sigma_player", sigma=float(priors["random_effect_sd"]))
    z_player = pm.Normal("z_player", mu=0.0, sigma=1.0, shape=n_players)
    # Explicit sum-to-zero identification separates the population intercept from
    # the high-dimensional player effects and improves NUTS geometry.
    z_player_centered = z_player - pt.mean(z_player)
    player_intercept = eta_player + sigma_player * z_player_centered
    # Retain random effects only in memory so pointwise log likelihood, WAIC, and LOO
    # can be computed correctly. They are never written to disk.
    stored.extend(["sigma_player", "z_player"])

    if prepared.predictor_names:
        beta = pm.Normal(
            "beta",
            mu=0.0,
            sigma=float(priors["coefficient_sd"]),
            shape=len(prepared.predictor_names),
        )
        eta = player_intercept[prepared.group_index] + pt.dot(prepared.x, beta)
        stored.append("beta")
    else:
        eta = player_intercept[prepared.group_index]
    return eta, stored


def build_model(prepared: PreparedModelData, config: Mapping[str, Any]):
    import pymc as pm
    import pytensor.tensor as pt

    priors = config["priors"]
    model = pm.Model()
    with model:
        eta, stored_vars = _linear_predictor(pm, pt, prepared, priors)
        if prepared.spec.family == "bernoulli":
            pm.Bernoulli("obs", logit_p=eta, observed=prepared.outcome)
        elif prepared.spec.family == "student_t":
            sigma = pm.HalfNormal("sigma", sigma=float(priors["residual_sd"]))
            pm.StudentT(
                "obs",
                nu=float(priors["student_t_nu"]),
                mu=eta,
                sigma=sigma,
                observed=prepared.outcome,
            )
            stored_vars.append("sigma")
        elif prepared.spec.family == "lognormal":
            sigma = pm.HalfNormal("sigma", sigma=float(priors["residual_sd"]))
            pm.LogNormal("obs", mu=eta, sigma=sigma, observed=prepared.outcome)
            stored_vars.append("sigma")
        elif prepared.spec.family == "normal":
            sigma = pm.HalfNormal("sigma", sigma=float(priors["residual_sd"]))
            pm.Normal("obs", mu=eta, sigma=sigma, observed=prepared.outcome)
            stored_vars.append("sigma")
        else:
            raise ValueError(f"Unsupported family: {prepared.spec.family}")
    return model, stored_vars


def build_joint_hurdle_model(prepared: PreparedJointData, config: Mapping[str, Any]):
    import pymc as pm
    import pytensor.tensor as pt

    priors = config["priors"]
    n_players = len(prepared.players)
    n_predictors = len(prepared.predictor_names)
    n_player_controls = len(prepared.player_control_names)
    stages = ["play", "conversion", "amount"]

    model = pm.Model()
    with model:
        intercept = pm.Normal("intercept_stage", mu=0.0, sigma=float(priors["intercept_sd"]), shape=3)
        beta = pm.Normal("beta_stage", mu=0.0, sigma=float(priors["coefficient_sd"]), shape=(3, n_predictors))
        if n_player_controls:
            gamma = pm.Normal(
                "gamma_stage_player",
                mu=0.0,
                sigma=float(priors["coefficient_sd"]),
                shape=(3, n_player_controls),
            )
            player_mean = intercept[None, :] + pt.dot(prepared.x_player, gamma.T)
        else:
            player_mean = pt.repeat(intercept[None, :], n_players, axis=0)

        sd_dist = pm.HalfNormal.dist(sigma=float(priors["random_effect_sd"]), shape=3)
        chol, corr, re_scales = pm.LKJCholeskyCov(
            "player_re_chol",
            n=3,
            eta=float(priors["lkj_eta"]),
            sd_dist=sd_dist,
            compute_corr=True,
        )
        z_player = pm.Normal("z_player_joint", mu=0.0, sigma=1.0, shape=(n_players, 3))
        random_effect = pt.dot(z_player, chol.T)
        player_effect = player_mean + random_effect

        eta_play = player_effect[prepared.group_all, 0] + pt.dot(prepared.x_all, beta[0])
        pm.Bernoulli("played_obs", logit_p=eta_play, observed=prepared.y_play)

        eta_conversion = player_effect[prepared.group_conversion, 1] + pt.dot(prepared.x_conversion, beta[1])
        pm.Bernoulli("conversion_obs", logit_p=eta_conversion, observed=prepared.y_conversion)

        eta_amount = player_effect[prepared.group_amount, 2] + pt.dot(prepared.x_amount, beta[2])
        sigma_amount = pm.HalfNormal("sigma_amount", sigma=float(priors["residual_sd"]))
        pm.LogNormal(
            "amount_obs",
            mu=eta_amount,
            sigma=sigma_amount,
            observed=prepared.y_amount,
        )

    # Retain random effects in memory for pointwise likelihood calculations, but never
    # serialize the posterior trace to disk.
    stored_vars = [
        "intercept_stage", "beta_stage", "player_re_chol", "player_re_chol_corr",
        "player_re_chol_stds", "sigma_amount", "z_player_joint"
    ]
    if n_player_controls:
        stored_vars.append("gamma_stage_player")
    return model, stored_vars


def build_purchase_hurdle_moderation_model(prepared: PreparedJointData, config: Mapping[str, Any]):
    """Two-part purchase hurdle among engaged player-days for the H3 estimand."""
    import pymc as pm
    import pytensor.tensor as pt
    priors = config["priors"]
    n_players = len(prepared.players)
    n_predictors = len(prepared.predictor_names)
    n_pc = len(prepared.player_control_names)
    model = pm.Model()
    with model:
        intercept = pm.Normal("intercept_stage", 0.0, float(priors["intercept_sd"]), shape=2)
        beta = pm.Normal("beta_stage", 0.0, float(priors["coefficient_sd"]), shape=(2, n_predictors))
        if n_pc:
            gamma = pm.Normal("gamma_stage_player", 0.0, float(priors["coefficient_sd"]), shape=(2, n_pc))
            mean = intercept[None, :] + pt.dot(prepared.x_player, gamma.T)
        else:
            mean = pt.repeat(intercept[None, :], n_players, axis=0)
        sd_dist = pm.HalfNormal.dist(sigma=float(priors["random_effect_sd"]), shape=2)
        chol, corr, stds = pm.LKJCholeskyCov(
            "purchase_re_chol", n=2, eta=float(priors["lkj_eta"]),
            sd_dist=sd_dist, compute_corr=True,
        )
        z = pm.Normal("z_player_purchase", 0.0, 1.0, shape=(n_players, 2))
        zc = z - pt.mean(z, axis=0, keepdims=True)
        effects = mean + pt.dot(zc, chol.T)
        eta_c = effects[prepared.group_conversion, 0] + pt.dot(prepared.x_conversion, beta[0])
        pm.Bernoulli("conversion_obs", logit_p=eta_c, observed=prepared.y_conversion)
        eta_a = effects[prepared.group_amount, 1] + pt.dot(prepared.x_amount, beta[1])
        sigma = pm.HalfNormal("sigma_amount", sigma=float(priors["residual_sd"]))
        pm.LogNormal("amount_obs", mu=eta_a, sigma=sigma, observed=prepared.y_amount)
    stored = [
        "intercept_stage", "beta_stage", "purchase_re_chol_corr",
        "purchase_re_chol_stds", "sigma_amount", "z_player_purchase",
    ]
    if n_pc:
        stored.append("gamma_stage_player")
    return model, stored


def purchase_hurdle_moderation_effects(
    prepared: PreparedJointData, posterior: Any, *, focal_names: Sequence[str], moderator_name: str,
    max_rows: int = 5000, max_draws: int = 1000, random_seed: int = 124, include_difference: bool = False,
) -> pd.DataFrame:
    """Posterior H3 effects in original RMB among engaged player-days.

    For each A/C focal variable, reports its effect at solo and multiplayer and
    the multiplayer-minus-solo difference-in-differences for conversion, positive
    amount, and expected spend.
    """
    required = {"intercept_stage", "beta_stage", "sigma_amount"}
    if not required.issubset(set(posterior.data_vars)):
        return pd.DataFrame()
    idx = {name: i for i, name in enumerate(prepared.predictor_names)}
    if moderator_name not in idx:
        return pd.DataFrame()
    focals = [f for f in focal_names if f in idx and f"{f}__X__{moderator_name}" in idx]
    if not focals:
        return pd.DataFrame()
    rng = np.random.default_rng(random_seed)
    n = len(prepared.x_conversion)
    rows_idx = np.arange(n)
    if n > max_rows:
        rows_idx = np.sort(rng.choice(rows_idx, max_rows, replace=False))
    xbase = prepared.x_conversion[rows_idx].copy()
    groups = prepared.group_conversion[rows_idx]
    intercept = np.asarray(posterior["intercept_stage"]).reshape(-1, 2)
    beta = np.asarray(posterior["beta_stage"]).reshape(-1, 2, len(prepared.predictor_names))
    sigma = np.asarray(posterior["sigma_amount"]).reshape(-1)
    gamma = None
    if "gamma_stage_player" in posterior and prepared.x_player.shape[1]:
        gamma = np.asarray(posterior["gamma_stage_player"]).reshape(-1, 2, prepared.x_player.shape[1])
    draw_idx = np.arange(len(intercept))
    if len(draw_idx) > max_draws:
        draw_idx = np.sort(rng.choice(draw_idx, max_draws, replace=False))
    player_x = prepared.x_player[groups] if prepared.x_player.shape[1] else None

    def calc(x, d):
        pterm = np.zeros((len(x), 2))
        if gamma is not None and player_x is not None:
            pterm = player_x @ gamma[d].T
        eta = intercept[d][None, :] + pterm + x @ beta[d].T
        pc = 1/(1+np.exp(-np.clip(eta[:,0], -35, 35)))
        amt = np.exp(np.clip(eta[:,1] + .5*sigma[d]**2, -30, 30))
        return pc, amt

    out=[]
    estimands=["conversion_probability", "positive_amount_rmb", "expected_spend_rmb",
               "conversion_component_rmb", "positive_amount_component_rmb"]
    contexts = _moderator_contexts(prepared.frame_all, moderator_name)
    if len(contexts) != 2:
        return pd.DataFrame()
    # Changing the moderator changes every product involving it, even when
    # the other orientation is held at its observed value.
    context_products = []
    for interaction_name, column in idx.items():
        parts = interaction_name.split("__X__")
        if len(parts) != 2 or moderator_name not in parts:
            continue
        other = parts[1] if parts[0] == moderator_name else parts[0]
        observed_other = (
            xbase[:, idx[other]] * prepared.transform.predictor_scales.get(other, 1.0)
            + prepared.transform.predictor_means.get(other, 0.0)
        )
        context_products.append((column, interaction_name, observed_other))
    conversion_did = []
    for focal in focals:
        interaction_name = f"{focal}__X__{moderator_name}"
        fj, mj, ij = idx[focal], idx[moderator_name], idx[interaction_name]
        effects = {i: [[] for _ in estimands] for i in range(2)}
        for d in draw_idx:
            for context_index, (m_raw, _label) in enumerate(contexts):
                x0=xbase.copy(); x1=xbase.copy()
                x0[:,fj]=_transformed_value(prepared.transform, focal, 0.0)
                x1[:,fj]=_transformed_value(prepared.transform, focal, 1.0)
                mod_t=_transformed_value(prepared.transform, moderator_name, m_raw)
                x0[:,mj]=mod_t; x1[:,mj]=mod_t
                for column, name, observed_other in context_products:
                    product_t = (
                        observed_other * m_raw - prepared.transform.predictor_means.get(name, 0.0)
                    ) / prepared.transform.predictor_scales.get(name, 1.0)
                    x0[:, column] = product_t
                    x1[:, column] = product_t
                x0[:,ij]=_transformed_value(prepared.transform, interaction_name, 0.0)
                x1[:,ij]=_transformed_value(prepared.transform, interaction_name, m_raw)
                p0, m0 = calc(x0, d)
                p1, m1 = calc(x1, d)
                conversion_part = (p1-p0)*(m0+m1)/2
                amount_part = (m1-m0)*(p0+p1)/2
                # Two symmetric contributions sum to the change in expected spend.
                contrasts = (p1-p0, m1-m0, p1*m1-p0*m0, conversion_part, amount_part)
                for values, effect in zip(contrasts, effects[context_index]):
                    effect.append(values.mean())
        for k, estimand in enumerate(estimands):
            low=np.asarray(effects[0][k]); high=np.asarray(effects[1][k]); did=high-low
            if include_difference and k == 0:
                conversion_did.append(did)
            contrasts=(
                ("focal_effect_low_context", low, contexts[0]),
                ("focal_effect_high_context", high, contexts[1]),
                ("higher_minus_lower_context_did", did, (contexts[1][0]-contexts[0][0], f"{contexts[1][1]} minus {contexts[0][1]}")),
            )
            for contrast, vals, context in contrasts:
                lo,hi=np.quantile(vals,[.025,.975])
                out.append({
                    "focal": focal, "moderator": moderator_name, "estimand": estimand, "contrast": contrast,
                    "context_value": float(context[0]), "context_label": context[1],
                    "mean": float(vals.mean()), "hdi_2.5%": float(lo), "hdi_97.5%": float(hi),
                    "prob_positive": float((vals>0).mean()),
                    "posterior_draws_used": int(len(draw_idx)), "rows_used": int(len(rows_idx)),
                })
    if include_difference and len(conversion_did) == 2:
        difference = conversion_did[1] - conversion_did[0]
        lo, hi = np.quantile(difference, [.025, .975])
        out.append({"focal": "Communal minus Agentic", "moderator": moderator_name,
                    "estimand": "conversion_probability", "contrast": "higher_minus_lower_context_did",
                    "mean": float(difference.mean()), "hdi_2.5%": float(lo), "hdi_97.5%": float(hi),
                    "prob_positive": float((difference > 0).mean()), "posterior_draws_used": len(draw_idx),
                    "rows_used": len(rows_idx)})
    return pd.DataFrame(out)


def purchase_hurdle_counterfactual_effects(
    prepared: PreparedJointData,
    posterior: Any,
    *,
    focal_names: Sequence[str],
    max_rows: int = 5000,
    max_draws: int = 1000,
    random_seed: int = 124,
) -> pd.DataFrame:
    """Posterior effects from a two-part purchase hurdle among engaged days.

    Conversion is Bernoulli. Positive purchase amount is modeled in raw RMB by a
    LogNormal likelihood, so the intensive-margin expectation is transformed back
    to original RMB analytically. Expected spend equals purchase probability times
    expected positive amount. Random effects are integrated at their population
    mean while observed player/day controls remain at realized values.
    """
    required = {"intercept_stage", "beta_stage", "sigma_amount"}
    if not required.issubset(set(posterior.data_vars)):
        return pd.DataFrame()
    index = {name: i for i, name in enumerate(prepared.predictor_names)}
    focals = [name for name in focal_names if name in index]
    if not focals:
        return pd.DataFrame()

    rng = np.random.default_rng(random_seed)
    n_rows = len(prepared.x_conversion)
    row_idx = np.arange(n_rows)
    if n_rows > max_rows:
        row_idx = np.sort(rng.choice(row_idx, size=max_rows, replace=False))
    x_base = prepared.x_conversion[row_idx].copy()
    groups = prepared.group_conversion[row_idx]

    intercept = np.asarray(posterior["intercept_stage"]).reshape(-1, 2)
    beta = np.asarray(posterior["beta_stage"]).reshape(-1, 2, len(prepared.predictor_names))
    sigma = np.asarray(posterior["sigma_amount"]).reshape(-1)
    gamma = None
    if "gamma_stage_player" in posterior and prepared.x_player.shape[1]:
        gamma = np.asarray(posterior["gamma_stage_player"]).reshape(
            -1, 2, prepared.x_player.shape[1]
        )
    draw_idx = np.arange(len(intercept))
    if len(draw_idx) > max_draws:
        draw_idx = np.sort(rng.choice(draw_idx, size=max_draws, replace=False))
    player_x = prepared.x_player[groups] if prepared.x_player.shape[1] else None

    def summarize(values: np.ndarray) -> tuple[float, float, float, float]:
        values = np.asarray(values, dtype=float)
        lo, hi = np.quantile(values, [0.025, 0.975])
        return float(values.mean()), float(lo), float(hi), float((values > 0).mean())

    rows: list[dict[str, Any]] = []
    for focal in focals:
        j = index[focal]
        x0 = x_base.copy()
        x1 = x_base.copy()
        x0[:, j] = _transformed_value(prepared.transform, focal, 0.0)
        x1[:, j] = _transformed_value(prepared.transform, focal, 1.0)
        estimands = {
            "conversion_probability": [[], []],
            "positive_amount_rmb": [[], []],
            "expected_spend_rmb": [[], []],
        }
        for d in draw_idx:
            pterm = np.zeros((len(row_idx), 2), dtype=float)
            if gamma is not None and player_x is not None:
                pterm = player_x @ gamma[d].T
            for level, x in enumerate((x0, x1)):
                eta = intercept[d][None, :] + pterm + x @ beta[d].T
                p_conv = 1.0 / (1.0 + np.exp(-np.clip(eta[:, 0], -35, 35)))
                positive_amount = np.exp(np.clip(eta[:, 1] + 0.5 * sigma[d] ** 2, -30, 30))
                estimands["conversion_probability"][level].append(float(p_conv.mean()))
                estimands["positive_amount_rmb"][level].append(float(positive_amount.mean()))
                estimands["expected_spend_rmb"][level].append(float((p_conv * positive_amount).mean()))
        for estimand, levels in estimands.items():
            base = np.asarray(levels[0], dtype=float)
            counter = np.asarray(levels[1], dtype=float)
            diff = counter - base
            bmean, blo, bhi, _ = summarize(base)
            cmean, clo, chi, _ = summarize(counter)
            dmean, dlo, dhi, ppos = summarize(diff)
            rows.append({
                "focal": focal,
                "estimand": estimand,
                "level0_mean": bmean,
                "level0_hdi_2.5%": blo,
                "level0_hdi_97.5%": bhi,
                "level1_mean": cmean,
                "level1_hdi_2.5%": clo,
                "level1_hdi_97.5%": chi,
                "difference_mean": dmean,
                "difference_hdi_2.5%": dlo,
                "difference_hdi_97.5%": dhi,
                "prob_difference_positive": ppos,
                "posterior_draws_used": int(len(draw_idx)),
                "rows_used": int(len(row_idx)),
            })
    return pd.DataFrame(rows)


def build_heckman_selection_model(prepared: PreparedSelectionData, config: Mapping[str, Any]):
    import pymc as pm
    import pytensor.tensor as pt

    priors = config["priors"]
    n_players = len(prepared.players)
    n_predictors = len(prepared.predictor_names)
    n_player_controls = len(prepared.player_control_names)
    selected = prepared.selected_mask
    nonselected = ~selected

    model = pm.Model()
    with model:
        intercept = pm.Normal("intercept_stage", 0.0, float(priors["intercept_sd"]), shape=2)
        beta = pm.Normal("beta_stage", 0.0, float(priors["coefficient_sd"]), shape=(2, n_predictors))
        if n_player_controls:
            gamma = pm.Normal(
                "gamma_stage_player", 0.0, float(priors["coefficient_sd"]),
                shape=(2, n_player_controls),
            )
            player_mean = intercept[None, :] + pt.dot(prepared.x_player, gamma.T)
        else:
            player_mean = pt.repeat(intercept[None, :], n_players, axis=0)

        sd_dist = pm.HalfNormal.dist(sigma=float(priors["random_effect_sd"]), shape=2)
        chol, corr, re_scales = pm.LKJCholeskyCov(
            "selection_re_chol", n=2, eta=float(priors["lkj_eta"]),
            sd_dist=sd_dist, compute_corr=True,
        )
        z_player = pm.Normal("z_player_selection", 0.0, 1.0, shape=(n_players, 2))
        player_effect = player_mean + pt.dot(z_player, chol.T)

        eta_s = player_effect[prepared.group_all, 0] + pt.dot(prepared.x_all, beta[0])
        mu_y = player_effect[prepared.group_all[selected], 1] + pt.dot(prepared.x_all[selected], beta[1])
        sigma = pm.HalfNormal("sigma_amount", sigma=float(priors["residual_sd"]))
        rho_raw = pm.Normal("rho_residual_raw", 0.0, 1.0)
        rho = pm.Deterministic("rho_residual", pt.tanh(rho_raw))

        std_normal = pm.Normal.dist(0.0, 1.0)
        if int(nonselected.sum()) > 0:
            pm.Potential("selection_nonpurchase", pm.logcdf(std_normal, -eta_s[nonselected]).sum())
        residual = (prepared.y_log_amount_selected - mu_y) / sigma
        adjustment = (eta_s[selected] + rho * residual) / pt.sqrt(1.0 - rho ** 2 + 1e-9)
        outcome_logp = pm.logp(
            pm.Normal.dist(mu=mu_y, sigma=sigma), prepared.y_log_amount_selected
        )
        pm.Potential(
            "selection_purchase",
            (outcome_logp + pm.logcdf(std_normal, adjustment)).sum(),
        )

    stored = [
        "intercept_stage", "beta_stage", "selection_re_chol_corr",
        "selection_re_chol_stds", "sigma_amount", "rho_residual",
        "z_player_selection",
    ]
    if n_player_controls:
        stored.append("gamma_stage_player")
    return model, stored


def population_prediction(
    prepared: PreparedModelData,
    posterior: Any,
) -> np.ndarray:
    intercept = np.asarray(posterior["intercept"].mean(dim=("chain", "draw"))).item()
    eta_player = np.full(len(prepared.players), intercept, dtype=float)
    if prepared.player_control_names and "gamma_player" in posterior:
        gamma = np.asarray(posterior["gamma_player"].mean(dim=("chain", "draw")))
        eta_player += prepared.x_player @ gamma
    eta = eta_player[prepared.group_index]
    if prepared.predictor_names and "beta" in posterior:
        beta = np.asarray(posterior["beta"].mean(dim=("chain", "draw")))
        eta += prepared.x @ beta
    if prepared.spec.family == "bernoulli":
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
    if prepared.spec.family == "lognormal":
        sigma = float(np.asarray(posterior["sigma"].mean(dim=("chain", "draw"))))
        return np.exp(np.clip(eta + 0.5 * sigma ** 2, -30, 30))
    return eta


def _moderator_contexts(frame: pd.DataFrame, moderator: str) -> List[Tuple[float, str]]:
    values = pd.to_numeric(frame[moderator], errors="coerce").dropna() if moderator in frame.columns else pd.Series(dtype=float)
    if values.empty:
        return [(0.0, f"{moderator}=0"), (1.0, f"{moderator}=1")]
    if is_binary(values):
        labels = {
            "pve_group": ("solo", "multiplayer"),
            "MP_AnyToday": ("solo today", "multiplayer today"),
            "MP_AnyLag7": ("no multiplayer in prior 7 days", "multiplayer in prior 7 days"),
            "daily_level_top50q": ("novice", "veteran"),
        }.get(moderator, (f"{moderator}=0", f"{moderator}=1"))
        return [(0.0, labels[0]), (1.0, labels[1])]
    if moderator == "MP_TeammatesToday":
        positive = values[values > 0]
        high = float(positive.median()) if not positive.empty else float(values.quantile(0.75))
        if not np.isfinite(high) or high <= 0:
            high = 1.0
        return [(0.0, "solo today"), (high, f"multiplayer today ({high:g} teammate(s))")]
    if moderator == "MP_WithinPlayerToday":
        low, high = [float(v) for v in values.quantile([0.25, 0.75]).tolist()]
        if not np.isfinite(low): low = float(values.min())
        if not np.isfinite(high): high = float(values.max())
        return [(low, "lower within-player multiplayer context"), (high, "higher within-player multiplayer context")]
    positive = values[values > 0]
    high = float(positive.median()) if not positive.empty else float(values.quantile(0.75))
    if not np.isfinite(high) or high == 0:
        high = float(values.max()) if np.isfinite(values.max()) and values.max() != 0 else 1.0
    return [(0.0, f"low {moderator}"), (high, f"higher {moderator} ({high:.3g})")]


def _transformed_value(transform: DesignTransform, name: str, raw_value: float) -> float:
    return (float(raw_value) - float(transform.predictor_means.get(name, 0.0))) / float(transform.predictor_scales.get(name, 1.0))


def posterior_linear_combinations(
    prepared: PreparedModelData,
    posterior: Any,
) -> pd.DataFrame:
    if "beta" not in posterior or not prepared.spec.interactions:
        return pd.DataFrame()
    beta = posterior["beta"]
    index = {name: idx for idx, name in enumerate(prepared.predictor_names)}
    rows = []
    for focal, moderator in prepared.spec.interactions:
        interaction = f"{focal}__X__{moderator}"
        if focal not in index or interaction not in index:
            continue
        base = beta.isel(beta_dim_0=index[focal])
        inter = beta.isel(beta_dim_0=index[interaction])
        focal_scale = float(prepared.transform.predictor_scales.get(focal, 1.0))
        interaction_scale = float(prepared.transform.predictor_scales.get(interaction, 1.0))
        contexts = _moderator_contexts(prepared.frame, moderator)
        for moderator_value, label in contexts:
            # Difference between focal=1 and focal=0 on the linear-predictor scale.
            # This remains correct when continuous moderators/interactions are standardized.
            draws = base / focal_scale + moderator_value * inter / interaction_scale
            values = np.asarray(draws).reshape(-1)
            lo, hi = np.quantile(values, [0.025, 0.975])
            rows.append({
                "focal": focal,
                "moderator": moderator,
                "context": label,
                "moderator_value": moderator_value,
                "mean": float(values.mean()),
                "hdi_2.5%": float(lo),
                "hdi_97.5%": float(hi),
                "prob_positive": float((values > 0).mean()),
            })
    return pd.DataFrame(rows)


def build_random_slope_model(prepared: PreparedModelData, config: Mapping[str, Any]):
    """Sum-to-zero player intercept and A/C random slopes.

    The default restores the original server's independent varying-coefficient
    distributions. A correlated LKJ option remains available through
    ``analysis.heterogeneity_covariance='correlated'`` for explicit sensitivity
    analysis, but is not the primary specification because it was weakly identified
    for sparse purchase outcomes.
    """
    import pymc as pm
    import pytensor.tensor as pt

    if len(prepared.predictor_names) < 2:
        raise ValueError("Random-slope model requires the two A/C predictors first in the design matrix")
    priors = config["priors"]
    n_players = len(prepared.players)
    n_player_controls = len(prepared.player_control_names)
    n_fixed = len(prepared.predictor_names) - 2

    model = pm.Model()
    with model:
        intercept = pm.Normal("intercept", 0.0, float(priors["intercept_sd"]))
        slope_intercept = pm.Normal("slope_intercept", 0.0, float(priors["coefficient_sd"]), shape=2)
        if n_player_controls:
            gamma_player = pm.Normal("gamma_player", 0.0, float(priors["coefficient_sd"]), shape=n_player_controls)
            slope_gamma = pm.Normal("slope_gamma", 0.0, float(priors["coefficient_sd"]), shape=(2, n_player_controls))
            mean_intercept = intercept + pt.dot(prepared.x_player, gamma_player)
            mean_slopes = slope_intercept[None, :] + pt.dot(prepared.x_player, slope_gamma.T)
        else:
            mean_intercept = pt.repeat(intercept[None], n_players)
            mean_slopes = pt.repeat(slope_intercept[None, :], n_players, axis=0)

        covariance = str(
            config.get("analysis", {}).get("heterogeneity_covariance", "independent")
        ).strip().lower()
        z_re = pm.Normal("z_player_heterogeneity", 0.0, 1.0, shape=(n_players, 3))
        z_centered = z_re - pt.mean(z_re, axis=0, keepdims=True)
        if covariance == "independent":
            # The original server model estimated independent player-varying
            # intercept, Agentic slope, and Communal slope distributions.  The
            # later correlated LKJ extension pushed purchase correlations to the
            # boundary and generated severe divergences/low ESS.
            sigma_player = pm.HalfNormal(
                "sigma_player",
                sigma=float(priors.get("heterogeneity_intercept_sd", priors["random_effect_sd"])),
            )
            slope_sigma = pm.HalfNormal(
                "slope_sigma",
                sigma=float(priors.get("heterogeneity_slope_sd", priors["random_effect_sd"])),
                shape=2,
            )
            deviations = pt.stack([
                sigma_player * z_centered[:, 0],
                slope_sigma[0] * z_centered[:, 1],
                slope_sigma[1] * z_centered[:, 2],
            ], axis=1)
            covariance_vars = []
        elif covariance == "correlated":
            sd_dist = pm.HalfNormal.dist(sigma=float(priors["random_effect_sd"]), shape=3)
            chol, corr, re_stds = pm.LKJCholeskyCov(
                "heterogeneity_re_chol", n=3, eta=float(priors["lkj_eta"]),
                sd_dist=sd_dist, compute_corr=True,
            )
            deviations = pt.dot(z_centered, chol.T)
            sigma_player = pm.Deterministic("sigma_player", re_stds[0])
            slope_sigma = pm.Deterministic("slope_sigma", re_stds[1:])
            covariance_vars = ["heterogeneity_re_chol_corr"]
        else:
            raise ValueError(
                "analysis.heterogeneity_covariance must be 'independent' or 'correlated'"
            )
        player_intercept = mean_intercept + deviations[:, 0]
        slopes = mean_slopes + deviations[:, 1:]

        eta = player_intercept[prepared.group_index]
        eta = eta + slopes[prepared.group_index, 0] * prepared.x[:, 0]
        eta = eta + slopes[prepared.group_index, 1] * prepared.x[:, 1]
        if n_fixed:
            beta_fixed = pm.Normal("beta_fixed", 0.0, float(priors["coefficient_sd"]), shape=n_fixed)
            eta = eta + pt.dot(prepared.x[:, 2:], beta_fixed)

        stored = [
            "intercept", "sigma_player", "slope_intercept", "slope_sigma",
            "z_player_heterogeneity",
        ] + covariance_vars
        if n_player_controls:
            stored.extend(["gamma_player", "slope_gamma"])
        if n_fixed:
            stored.append("beta_fixed")
        if prepared.spec.family == "random_slope_bernoulli":
            pm.Bernoulli("obs", logit_p=eta, observed=prepared.outcome)
        elif prepared.spec.family == "random_slope_normal":
            sigma = pm.HalfNormal("sigma", sigma=float(priors["residual_sd"]))
            pm.Normal("obs", mu=eta, sigma=sigma, observed=prepared.outcome)
            stored.append("sigma")
        elif prepared.spec.family == "random_slope_student_t":
            sigma = pm.HalfNormal("sigma", sigma=float(priors["residual_sd"]))
            pm.StudentT("obs", nu=float(priors["student_t_nu"]), mu=eta, sigma=sigma, observed=prepared.outcome)
            stored.append("sigma")
        elif prepared.spec.family == "random_slope_lognormal":
            sigma = pm.HalfNormal("sigma", sigma=float(priors["residual_sd"]))
            pm.LogNormal("obs", mu=eta, sigma=sigma, observed=prepared.outcome)
            stored.append("sigma")
        else:
            raise ValueError(f"Unsupported random slope family {prepared.spec.family}")
    return model, stored

def fixed_effect_design_diagnostics(x: np.ndarray, predictor_names: Sequence[str]) -> Dict[str, Any]:
    """Compact multicollinearity diagnostics for the realized fixed-effect design."""
    if x.ndim != 2 or x.shape[1] < 2:
        return {"available": False, "reason": "Fewer than two fixed-effect predictors"}
    finite = np.asarray(x, dtype=float)
    finite = np.where(np.isfinite(finite), finite, 0.0)
    scales = finite.std(axis=0, ddof=0)
    kept = np.where(scales > 1e-12)[0]
    if len(kept) < 2:
        return {"available": False, "reason": "Fewer than two nonconstant predictors"}
    z = (finite[:, kept] - finite[:, kept].mean(axis=0)) / scales[kept]
    corr = np.corrcoef(z, rowvar=False)
    off = corr.copy()
    np.fill_diagonal(off, np.nan)
    try:
        inv = np.linalg.pinv(corr)
        vif_values = np.diag(inv)
    except Exception:
        vif_values = np.full(len(kept), np.nan)
    names = [predictor_names[i] for i in kept]
    vif = {name: float(value) for name, value in zip(names, vif_values)}
    max_pair = float(np.nanmax(np.abs(off))) if np.isfinite(off).any() else 0.0
    return {
        "available": True,
        "n_predictors": len(names),
        "condition_number": float(np.linalg.cond(z)),
        "max_abs_pairwise_correlation": max_pair,
        "max_vif": float(np.nanmax(vif_values)) if np.isfinite(vif_values).any() else None,
        "vif": vif,
    }


def joint_hurdle_counterfactual_effects(
    prepared: PreparedJointData,
    posterior: Any,
    *,
    focal_names: Sequence[str],
    max_rows: int = 5000,
    max_draws: int = 1000,
    random_seed: int = 124,
) -> pd.DataFrame:
    """Posterior counterfactual spending effects from the joint hurdle model.

    Reports both spend conditional on engagement and unconditional spend per player-day in
    original RMB units. Random effects are integrated at their population mean; observed player
    controls and day-level controls are retained. The positive-amount stage is lognormal.
    """
    required = {"intercept_stage", "beta_stage", "sigma_amount"}
    if not required.issubset(set(posterior.data_vars)):
        return pd.DataFrame()
    index = {name: i for i, name in enumerate(prepared.predictor_names)}
    focals = [name for name in focal_names if name in index]
    if not focals:
        return pd.DataFrame()

    rng = np.random.default_rng(random_seed)
    n_rows = len(prepared.x_all)
    row_idx = np.arange(n_rows)
    if n_rows > max_rows:
        row_idx = np.sort(rng.choice(row_idx, size=max_rows, replace=False))
    x_base = prepared.x_all[row_idx].copy()
    group = prepared.group_all[row_idx]

    intercept = np.asarray(posterior["intercept_stage"]).reshape(-1, 3)
    beta = np.asarray(posterior["beta_stage"]).reshape(-1, 3, len(prepared.predictor_names))
    sigma = np.asarray(posterior["sigma_amount"]).reshape(-1)
    if "gamma_stage_player" in posterior and prepared.x_player.shape[1]:
        gamma = np.asarray(posterior["gamma_stage_player"]).reshape(
            -1, 3, prepared.x_player.shape[1]
        )
    else:
        gamma = None
    n_draws = len(intercept)
    draw_idx = np.arange(n_draws)
    if n_draws > max_draws:
        draw_idx = np.sort(rng.choice(draw_idx, size=max_draws, replace=False))

    def summarize(values: np.ndarray) -> tuple[float, float, float]:
        lo, hi = np.quantile(values, [0.025, 0.975])
        return float(values.mean()), float(lo), float(hi)

    rows = []
    player_x_rows = prepared.x_player[group] if prepared.x_player.shape[1] else None
    for focal in focals:
        j = index[focal]
        estimates = {
            "conditional_spend_rmb": [[], []],
            "unconditional_spend_rmb": [[], []],
            "conversion_probability": [[], []],
            "play_probability": [[], []],
            "positive_amount_rmb": [[], []],
        }
        x0 = x_base.copy()
        x1 = x_base.copy()
        # A/C binary predictors are not standardized by DesignTransform.
        x0[:, j] = 0.0
        x1[:, j] = 1.0
        for d in draw_idx:
            player_term = np.zeros((len(row_idx), 3), dtype=float)
            if gamma is not None and player_x_rows is not None:
                player_term = player_x_rows @ gamma[d].T
            for level, x in enumerate((x0, x1)):
                eta = intercept[d][None, :] + player_term + x @ beta[d].T
                p_play = 1.0 / (1.0 + np.exp(-np.clip(eta[:, 0], -35, 35)))
                p_conv = 1.0 / (1.0 + np.exp(-np.clip(eta[:, 1], -35, 35)))
                positive_amount = np.exp(np.clip(eta[:, 2] + 0.5 * sigma[d] ** 2, -30, 30))
                conditional = p_conv * positive_amount
                unconditional = p_play * conditional
                estimates["play_probability"][level].append(float(p_play.mean()))
                estimates["conversion_probability"][level].append(float(p_conv.mean()))
                estimates["positive_amount_rmb"][level].append(float(positive_amount.mean()))
                estimates["conditional_spend_rmb"][level].append(float(conditional.mean()))
                estimates["unconditional_spend_rmb"][level].append(float(unconditional.mean()))

        for estimand, levels in estimates.items():
            base = np.asarray(levels[0], dtype=float)
            counter = np.asarray(levels[1], dtype=float)
            diff = counter - base
            pct = np.where(np.abs(base) > 1e-12, 100.0 * diff / base, np.nan)
            bmean, blo, bhi = summarize(base)
            cmean, clo, chi = summarize(counter)
            dmean, dlo, dhi = summarize(diff)
            pmean, plo, phi = summarize(pct[np.isfinite(pct)]) if np.isfinite(pct).any() else (np.nan, np.nan, np.nan)
            rows.append({
                "focal": focal,
                "estimand": estimand,
                "level0_mean": bmean,
                "level0_hdi_2.5%": blo,
                "level0_hdi_97.5%": bhi,
                "level1_mean": cmean,
                "level1_hdi_2.5%": clo,
                "level1_hdi_97.5%": chi,
                "difference_mean": dmean,
                "difference_hdi_2.5%": dlo,
                "difference_hdi_97.5%": dhi,
                "percent_change_mean": pmean,
                "percent_change_hdi_2.5%": plo,
                "percent_change_hdi_97.5%": phi,
                "prob_difference_positive": float((diff > 0).mean()),
                "posterior_draws_used": int(len(draw_idx)),
                "rows_used": int(len(row_idx)),
            })
    return pd.DataFrame(rows)
