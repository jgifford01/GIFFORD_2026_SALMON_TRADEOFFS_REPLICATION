"""Habitat capacity, life cycle steady state N* and its derivatives.

See Sections 2.2-2.3 (Eqs. 5-16), Section 3.3 and Appendix A.1.
"""

import numpy as np
import pandas as pd


REDD_AREA_FT2 = 14.1 * 10.7639  # mean Chinook redd area (Beechie et al. 2006), m2 to ft2


class HabitatValuationModel_1000ft:
    """Chinook habitat valuation under the multistage steady-state model."""

    N_WEEKS = 52
    DAYS_PER_YEAR = 365
    SPECIES = "Chinook"

    LIFE_STAGES = ("Spawning", "Egg_to_Fry", "Rearing", "Overwinter")
    FLOW_DEPENDENT_STAGES = ("Spawning", "Rearing")

    def __init__(self, *, stage_survival=None):
        self.life_stage_vector = list(self.LIFE_STAGES)

        # Fixed, exogenous low-density survival parameters. Marine survival is
        # spawners per redd below Tumwater (1.75) over the Chiwawa median of
        # 150 smolts per redd (Hillman et al. 2021, Tables 5.23 and 5.28).
        self.fecundity = 2500.0
        self.marine_survival = 1.75 / 150.0

        self.stage_survival = {
            "Spawning": 1.0,
            "Egg_to_Fry": 0.94,
            "Rearing": 1.0,  # based on Honea <17.8 C water temps
            "Overwinter": 0.332,  # based on honea
        }
        if stage_survival is not None:
            unknown = set(stage_survival) - set(self.stage_survival)
            if unknown:
                raise ValueError(f"Unknown life stages: {sorted(unknown)}")
            self.stage_survival.update({stage: float(value) for stage, value in stage_survival.items()})

        # WUA-to-capacity multipliers. The unit multipliers preserve
        # the 1e20 WUA sentinel as effectively nonbinding capacity.
        # Spawning: one redd of two spawners per 14.1 m2 of WUA (Beechie et al.
        # 2006, as in Bond et al. 2023). Rearing: parr per ft2 of WUA, set so
        # steady-state abundance matches Icicle and Peshastin spawner counts
        # (Hillman et al. 2021, Table 5.29a); 1.00 per m2, within the parr
        # densities of Bond et al. (2023, Table 3).
        self.density_by_stage = {
            "Spawning": self.fecundity * 2.0 / REDD_AREA_FT2,
            "Egg_to_Fry": 1.0,
            "Rearing": 0.093,
            "Overwinter": 1.0,
        }

        # Basinwide pooling: effective habitat capacity is summed across
        # reaches within each life stage and week before density dependence
        # is applied, giving a single basinwide steady state (Eq. 12). A reach
        # contributes capacity to a stage-week only where its occupancy
        # indicator is positive.
        # Mainstem reaches carry no capacity: spawning does not occur there and
        # Icicle and Peshastin juveniles are modeled as rearing in their natal
        # tributaries.
        self.mainstem_capacity_share = 0.0

        self.stage_column_map = {stage: f"Chinook_{stage}" for stage in self.life_stage_vector}

        from paths import INPUTS as lookup_dir

        # reach -> (periodicity file, WUA file, WUA parameter location)
        reach_sources = {
            "RW1": ("main", "RW1", "RW1"),
            "RW2-1": ("main", "RW2", "RW2"),
            "RW2-2": ("main", "RW2", "RW2"),
            "RW3-1": ("main", "RW3", "RW3"),
            "RW3-2": ("main", "RW3", "RW3"),
            "RW3-3": ("main", "RW3", "RW3"),
            "RI": ("icicle", "ICICLE", "RI"),
            "RI1-1": ("icicle", "ICICLE", "RI"),
            "RI1-2": ("icicle", "ICICLE", "RI"),
            "RI1-3": ("icicle", "ICICLE", "RI"),
            "RHC": ("icicle", "ICICLE_HC", "RIHC"),  # historical channel: 2013 USFWS 2-D curve shape
            "RI1-4": ("icicle", "ICICLE", "RI"),
            "RP": ("peshastin", "PESHASTIN", "RP"),
        }
        self.mainstem_reaches = frozenset(reach for reach, (per, _, _) in reach_sources.items() if per == "main")
        self.periodicity_files = {
            reach: str(lookup_dir / f"periodicity_{per}.csv") for reach, (per, _, _) in reach_sources.items()
        }
        self.wua_files = {reach: str(lookup_dir / f"wua_{wua.lower()}.csv") for reach, (_, wua, _) in reach_sources.items()}
        self.wua_parameter_file = str(lookup_dir / "wua_param.csv")
        self.wua_parameter_locations = {reach: loc for reach, (_, _, loc) in reach_sources.items()}

        self._validate_parameters()
        self._periodicity = self._load_periodicity_tables()
        self._wua = self._load_wua_tables()
        self._model_week_doys = np.array(
            [self._wrap_doy(1 + 7 * week) for week in range(self.N_WEEKS)], dtype=int
        )
        self._build_stage_calendar()
        self._build_pooled_calendar()

    # Input loading and validation

    def _validate_parameters(self):
        for stage in self.life_stage_vector:
            survival = float(self.stage_survival[stage])
            density = float(self.density_by_stage[stage])

            if not 0.0 < survival <= 1.0:
                raise ValueError(f"Survival for {stage} must be in (0, 1].")
            if not np.isfinite(density) or density <= 0.0:
                raise ValueError(f"Density for {stage} must be finite and positive.")

        if not (0.0 < self.marine_survival <= 1.0):
            raise ValueError("Marine survival must be in (0, 1].")
        if not np.isfinite(self.fecundity) or self.fecundity <= 0.0:
            raise ValueError("Fecundity must be finite and positive.")

    @staticmethod
    def _numeric_column(df, column, path):
        values = pd.to_numeric(df[column].astype(str).str.replace(",", "", regex=False), errors="coerce").to_numpy(
            dtype=float
        )

        if not np.all(np.isfinite(values)):
            raise ValueError(f"{path} contains nonnumeric values in {column}.")
        return values

    def _load_periodicity_tables(self):
        required = {"DAY_MONTH", *self.stage_column_map.values()}
        table_cache = {}
        out = {}

        for reach, path in self.periodicity_files.items():
            if path not in table_cache:
                df = pd.read_csv(path, encoding="utf-8-sig")

                missing = sorted(required - set(df.columns))
                if missing:
                    raise ValueError(f"{path} is missing required columns: {missing}")

                doy = pd.to_datetime(df["DAY_MONTH"], format="%d-%b", errors="raise").dt.dayofyear.to_numpy(dtype=int)

                if len(np.unique(doy)) != len(doy):
                    raise ValueError(f"{path} contains duplicate periodicity dates.")

                gamma = {}
                for stage, column in self.stage_column_map.items():
                    values = self._numeric_column(df, column, path)
                    if not np.all(np.isin(values, (0.0, 0.5, 1.0))):
                        raise ValueError(f"{path} column {column} " "must contain only 0, 0.5, or 1.")
                    gamma[stage] = values

                order = np.argsort(doy)
                table_cache[path] = {"doy": doy[order], "gamma": {s: v[order] for s, v in gamma.items()}}

            out[reach] = table_cache[path]

        return out

    def _load_wua_tables(self):
        """Load WUA parameters and validate them against source tables."""

        required = {"CFS", *self.stage_column_map.values()}
        param_file = self.wua_parameter_file
        parameter_table = pd.read_csv(param_file, encoding="utf-8-sig")

        if "parameter" not in parameter_table.columns:
            raise ValueError(f"{param_file} is missing required column 'parameter'.")
        if parameter_table["parameter"].duplicated().any():
            raise ValueError(f"{param_file} contains duplicate parameter rows.")

        parameter_table = parameter_table.set_index("parameter")

        required_parameter_rows = {
            f"Chinook_{stage}_{parameter}"
            for stage in self.FLOW_DEPENDENT_STAGES
            for parameter in ("p", "W_max", "q_sat")
        }
        missing_parameter_rows = sorted(required_parameter_rows - set(parameter_table.index))
        required_locations = set(self.wua_parameter_locations.values())
        missing_locations = sorted(required_locations - set(parameter_table.columns))
        if missing_parameter_rows or missing_locations:
            raise ValueError(
                f"{param_file} is missing parameter rows " f"{missing_parameter_rows} or locations {missing_locations}."
            )

        for location in required_locations:
            parameter_table[location] = pd.to_numeric(
                parameter_table[location].astype(str).str.replace(",", "", regex=False), errors="coerce"
            )
            if not np.all(np.isfinite(parameter_table[location])):
                raise ValueError(f"{param_file} contains nonnumeric values " f"for location {location}.")

        table_cache = {}
        out = {}

        for reach, path in self.wua_files.items():
            if path not in table_cache:
                df = pd.read_csv(path, encoding="utf-8-sig")

                missing = sorted(required - set(df.columns))
                if missing:
                    raise ValueError(f"{path} is missing required columns: {missing}")

                cfs = self._numeric_column(df, "CFS", path)
                order = np.argsort(cfs)
                cfs = cfs[order]

                if cfs.size < 2 or np.any(np.diff(cfs) <= 0.0):
                    raise ValueError(f"{path} must contain at least two unique, " "increasing CFS values.")

                records = {}
                for stage, column in self.stage_column_map.items():
                    values = self._numeric_column(df, column, path)[order]

                    if np.any(values < 0.0):
                        raise ValueError(f"{path} contains negative WUA in {column}.")

                    if stage in self.FLOW_DEPENDENT_STAGES:
                        location = self.wua_parameter_locations[reach]
                        p, W_max, q_sat = (
                            float(parameter_table.loc[f"{column}_{name}", location]) for name in ("p", "W_max", "q_sat")
                        )

                        # np.argmax returns the first
                        # occurrence of the global maximum.
                        argmax = int(np.argmax(values))
                        observed_max = float(values[argmax])
                        observed_q_sat = float(cfs[argmax])

                        where = f"{location} {column}"
                        if p <= 1.0:
                            raise ValueError(f"{param_file} requires p > 1 for {where}.")
                        if W_max <= 0.0:
                            raise ValueError(f"{param_file} requires positive W_max " f"for {where}.")
                        if q_sat <= 0.0:
                            raise ValueError(f"{param_file} requires positive q_sat " f"for {where}.")
                        if not np.isclose(W_max, observed_max, rtol=1e-12, atol=1e-9):
                            raise ValueError(
                                f"{param_file} has W_max={W_max} for "
                                f"{where}, but the observed maximum in "
                                f"{path} is {observed_max}. "
                                "Run data_prep/s3_3_wua_params.py."
                            )
                        if not np.isclose(q_sat, observed_q_sat, rtol=1e-12, atol=1e-9):
                            raise ValueError(
                                f"{param_file} has q_sat={q_sat} for "
                                f"{where}, but the first observed maximum "
                                f"in {path} occurs at CFS={observed_q_sat}. "
                                "Run data_prep/s3_3_wua_params.py."
                            )

                        records[stage] = {"kind": "bounded_concave", "p": p, "W_max": W_max, "q_sat": q_sat}

                    else:
                        constant = float(values[0])
                        if not np.allclose(values, constant, rtol=0.0, atol=0.0):
                            raise ValueError(
                                f"{path} column {column} needs "
                                "bounded-concave parameters because it "
                                "is not constant."
                            )
                        records[stage] = {"kind": "constant", "value": constant}

                table_cache[path] = records

            out[reach] = table_cache[path]

        return out

    # Stage calendar

    @classmethod
    def _wrap_doy(cls, doy):
        return int(((int(doy) - 1) % cls.DAYS_PER_YEAR) + 1)

    def _occupancy_lookup(self, doy, reach, stage):
        table = self._periodicity[reach]
        distance = np.abs(table["doy"] - int(doy))
        circular_distance = np.minimum(distance, self.DAYS_PER_YEAR - distance)
        index = int(np.argmin(circular_distance))
        return float(table["gamma"][stage][index])

    @staticmethod
    def _active_stage_start(gamma, reach, stage):
        active = np.asarray(gamma) > 0.0

        if not np.any(active):
            return None
        if np.all(active):
            return 0

        starts = np.flatnonzero(active & ~np.roll(active, 1))
        if starts.size != 1:
            raise ValueError(f"{reach} {stage} periodicity must form " "one contiguous annual window.")
        return int(starts[0])

    def _build_stage_calendar(self):
        self._weekly_gamma = {}
        self._raw_gamma = {}
        self._stage_duration = {}
        self._stage_start_week = {}
        self._elapsed_stage_weeks = {}
        self._hazard = {}

        calendar_weeks = np.arange(self.N_WEEKS, dtype=float)

        for reach in self.periodicity_files:
            for stage in self.life_stage_vector:
                gamma = np.array(
                    [self._occupancy_lookup(doy, reach, stage) for doy in self._model_week_doys], dtype=float
                )
                duration = int(np.count_nonzero(gamma > 0.0))
                start_week = self._active_stage_start(gamma, reach, stage)

                if start_week is None:
                    elapsed = np.zeros(self.N_WEEKS, dtype=float)
                    hazard = 0.0
                else:
                    elapsed = np.mod(calendar_weeks - start_week, self.N_WEEKS)
                    hazard = -np.log(self.stage_survival[stage]) / duration

                # Normalize occupancy so weights sum to one within the stage:
                # gamma_t = gamma~_t / sum_s gamma~_s. Under constant habitat and
                # unit survival this gives Theta = 1/K (stage-level capacity) and
                # makes Theta independent of the model time step.
                self._raw_gamma[(reach, stage)] = gamma.copy()
                total = float(gamma.sum())
                if total > 0.0:
                    gamma = gamma / total

                key = (reach, stage)
                self._weekly_gamma[key] = gamma
                self._stage_duration[key] = duration
                self._stage_start_week[key] = start_week
                self._elapsed_stage_weeks[key] = elapsed
                self._hazard[key] = float(hazard)

    # WUA and capacity

    def _validate_reach_stage_species(self, reach, species, stage):
        if species != self.SPECIES:
            raise ValueError(f"Only {self.SPECIES} is modeled; got {species!r}.")
        if reach not in self.wua_files:
            raise ValueError(f"Unknown modeled reach: {reach!r}.")
        if stage not in self.life_stage_vector:
            raise ValueError(f"Unknown life stage: {stage!r}.")

    def _validate_flows(self, reach, weekly_flows):
        flows = np.asarray(weekly_flows, dtype=float)

        if flows.shape != (self.N_WEEKS,):
            raise ValueError("Expected a one-dimensional 52-week flow path for " f"{reach}; got shape {flows.shape}.")
        if not np.all(np.isfinite(flows)) or np.any(flows < 0.0):
            raise ValueError(f"Weekly flows for {reach} must be finite and nonnegative.")
        return flows

    def _weekly_wua_from_flows(self, reach, stage, flows):
        """Evaluate weekly WUA from the fitted stage-specific curve."""

        record = self._wua[reach][stage]
        flows = np.asarray(flows, dtype=float)

        if record["kind"] == "constant":
            return np.full(flows.shape, record["value"], dtype=float)

        p, W_max, q_sat = record["p"], record["W_max"], record["q_sat"]

        # Normalized flow is restricted to [0, 1].
        # This produces the fitted concave curve below q_sat
        # and an exact plateau at W_max at and above q_sat.
        normalized_flow = np.clip(flows / q_sat, 0.0, 1.0)
        # Eq. 6
        return W_max * (1.0 - np.power(1.0 - normalized_flow, p))

    # Analytical derivatives

    @staticmethod
    def _bounded_wua_derivatives(flows, p, W_max, q_sat):
        """Return a bounded-power WUA curve (Eq. 6) and its first two derivatives."""
        flows = np.asarray(flows, dtype=float)
        p = np.broadcast_to(np.asarray(p, dtype=float), flows.shape)
        W_max = np.broadcast_to(np.asarray(W_max, dtype=float), flows.shape)
        q_sat = np.broadcast_to(np.asarray(q_sat, dtype=float), flows.shape)

        normalized = np.clip(flows / q_sat, 0.0, 1.0)
        remaining = 1.0 - normalized
        wua = W_max * (1.0 - np.power(remaining, p))

        increasing = (flows >= 0.0) & (flows < q_sat)
        first = np.zeros_like(flows)
        second = np.zeros_like(flows)
        first[increasing] = (
            W_max[increasing] * p[increasing] / q_sat[increasing] * np.power(remaining[increasing], p[increasing] - 1.0)
        )
        second[increasing] = (
            -W_max[increasing]
            * p[increasing]
            * (p[increasing] - 1.0)
            / (q_sat[increasing] ** 2)
            * np.power(remaining[increasing], p[increasing] - 2.0)
        )
        return wua, first, second

    # Steady-state abundance and benefit

    def _phi(self):
        return float(self.marine_survival * np.prod([self.stage_survival[s] for s in self.life_stage_vector]))

    def reach_pressure_spec(self, reach):
        """Return the coefficients needed to model a reach's abundance."""

        self._validate_reach_stage_species(reach, self.SPECIES, self.life_stage_vector[0])

        flow_terms = []
        constant_pressure = 0.0
        prior_stage_survival = 1.0

        for stage in self.life_stage_vector:
            key = (reach, stage)
            gamma = self._weekly_gamma[key]
            elapsed = self._elapsed_stage_weeks[key]
            hazard = self._hazard[key]

            # Survival to week t within the stage (Eqs. 5, 8).
            survival_weight = prior_stage_survival * np.exp(-hazard * elapsed)
            alpha = gamma * survival_weight
            active_weeks = np.flatnonzero(gamma > 0.0)

            density = float(self.density_by_stage[stage])
            record = self._wua[reach][stage]

            if record["kind"] == "constant":
                capacity = density * float(record["value"])
                constant_pressure += float(np.sum(alpha[active_weeks] / capacity))
            else:
                for week in active_weeks:
                    flow_terms.append(
                        {
                            "stage": stage,
                            "week": int(week),
                            "alpha": float(alpha[week]),
                            "delta": density,
                            "p": float(record["p"]),
                            "W_max": float(record["W_max"]),
                            "q_sat": float(record["q_sat"]),
                        }
                    )

            prior_stage_survival *= float(self.stage_survival[stage])

        # Replacement rate and N* scale (Eq. 12).
        phi = self._phi()
        replacement = float(phi * self.fecundity)
        nstar_scale = float((replacement - 1.0) / self.fecundity)

        return {
            "reach": reach,
            "species": self.SPECIES,
            "n_weeks": self.N_WEEKS,
            "flow_dependent_terms": flow_terms,
            "constant_pressure": float(constant_pressure),
            "phi": phi,
            "fecundity": float(self.fecundity),
            "replacement": replacement,
            "nstar_scale": nstar_scale,
        }

    # Basinwide pooled abundance

    def _build_pooled_calendar(self):
        """Basin stage calendar and survival weights for the pooled model."""
        self._pooled_alpha = {}
        self._pooled_elapsed = {}
        self._pooled_duration = {}
        calendar_weeks = np.arange(self.N_WEEKS, dtype=float)
        prior_stage_survival = 1.0

        for stage in self.life_stage_vector:
            gamma = np.max([self._raw_gamma[(reach, stage)] for reach in self.periodicity_files], axis=0)
            start_week = self._active_stage_start(gamma, "basin", stage)
            self._pooled_elapsed[stage] = np.zeros(self.N_WEEKS, dtype=float)
            self._pooled_duration[stage] = int(np.count_nonzero(gamma > 0.0))
            if start_week is None:
                alpha = np.zeros(self.N_WEEKS, dtype=float)
            else:
                duration = int(np.count_nonzero(gamma > 0.0))
                elapsed = np.mod(calendar_weeks - start_week, self.N_WEEKS)
                self._pooled_elapsed[stage] = elapsed
                hazard = -np.log(self.stage_survival[stage]) / duration
                alpha = gamma / float(gamma.sum()) * prior_stage_survival * np.exp(-hazard * elapsed)
            self._pooled_alpha[stage] = alpha
            prior_stage_survival *= float(self.stage_survival[stage])

    def _capacity_share(self, reach):
        """Share of a reach's habitat available to the modeled population."""
        if reach in self.mainstem_reaches:
            return float(self.mainstem_capacity_share)
        return 1.0

    def pooled_capacity_weights(self, reach_lengths):
        """Weekly capacity multipliers c[(reach, stage)].

        Reach capacity in a stage-week is ``c * WUA(flow)`` with
        ``c = share * length * density * 1{occupancy > 0}``.
        """
        weights = {}
        for reach in self.wua_files:
            length = float(reach_lengths.get(reach, 0.0) or 0.0)
            if length <= 0.0:
                continue
            for stage in self.life_stage_vector:
                indicator = (self._raw_gamma[(reach, stage)] > 0.0).astype(float)
                weights[(reach, stage)] = (
                    self._capacity_share(reach) * length * float(self.density_by_stage[stage]) * indicator
                )
        return weights

    def _replacement_terms(self):
        phi = self._phi()
        replacement = float(phi * self.fecundity)
        return {
            "phi": phi,
            "fecundity": float(self.fecundity),
            "replacement": replacement,
            "nstar_scale": float((replacement - 1.0) / self.fecundity),
        }

    def pooled_pressure_spec(self, reach_lengths):
        """Coefficients of the pooled seasonal pressure Theta(K) (Eqs. 7-8, 12)."""
        weights = self.pooled_capacity_weights(reach_lengths)
        reaches = sorted({reach for reach, _ in weights})
        terms = []
        constant_pressure = 0.0

        for stage in self.life_stage_vector:
            alpha = self._pooled_alpha[stage]
            for week in np.flatnonzero(alpha > 0.0):
                constant_capacity = 0.0
                components = []
                for reach in reaches:
                    c = float(weights[(reach, stage)][week])
                    if c <= 0.0:
                        continue
                    record = self._wua[reach][stage]
                    # Pooled stage-week capacity, summed over reaches (Eq. 7).
                    if record["kind"] == "constant":
                        constant_capacity += c * float(record["value"])
                    else:
                        components.append(
                            {
                                "reach": reach,
                                "c": c,
                                "p": float(record["p"]),
                                "W_max": float(record["W_max"]),
                                "q_sat": float(record["q_sat"]),
                            }
                        )
                if components and constant_capacity > 0.0:
                    raise ValueError(f"{stage} week {week} mixes constant and flow-dependent WUA.")
                if components:
                    terms.append(
                        {"stage": stage, "week": int(week), "alpha": float(alpha[week]), "components": components}
                    )
                elif constant_capacity > 0.0:
                    constant_pressure += float(alpha[week]) / constant_capacity
                else:
                    raise ValueError(f"{stage} week {week} is occupied but no reach has habitat.")

        return {
            "flow_dependent_terms": terms,
            "constant_pressure": float(constant_pressure),
            **self._replacement_terms(),
        }

    def evaluate_pooled_season(self, reach_flow_path, reach_lengths):
        """Basinwide abundance and its exact attribution to reaches."""
        weights = self.pooled_capacity_weights(reach_lengths)
        reaches = sorted({reach for reach, _ in weights})
        capacity = {}
        for reach in reaches:
            flows = self._validate_flows(reach, reach_flow_path[reach])
            for stage in self.life_stage_vector:
                capacity[(reach, stage)] = weights[(reach, stage)] * (self._weekly_wua_from_flows(reach, stage, flows))

        rep = self._replacement_terms()
        pressure = {}
        theta = 0.0
        for stage in self.life_stage_vector:
            alpha = self._pooled_alpha[stage]
            pooled = np.sum([capacity[(r, stage)] for r in reaches], axis=0)
            term = np.zeros(self.N_WEEKS, dtype=float)
            active = alpha > 0.0
            positive = pooled > 0.0
            term[active & positive] = alpha[active & positive] / pooled[active & positive]
            term[active & ~positive] = np.inf
            pressure[stage] = (term, pooled)
            theta += float(np.sum(term))

        if rep["replacement"] <= 1.0:
            nstar = 0.0
        elif not np.isfinite(theta):
            nstar = 0.0
        else:
            nstar = float(rep["nstar_scale"] / theta)

        reach_nstar = {reach: 0.0 for reach in reaches}
        if nstar > 0.0:
            for stage, (term, pooled) in pressure.items():
                use = term > 0.0
                for reach in reaches:
                    share = capacity[(reach, stage)][use] / pooled[use]
                    reach_nstar[reach] += float(nstar * np.sum(term[use] * share) / theta)

        return {
            "nstar": nstar,
            "theta": float(theta),
            "reach_nstar": reach_nstar,
            "stage_theta_share": {
                stage: (float(np.sum(term)) / theta if theta > 0.0 else 0.0) for stage, (term, _) in pressure.items()
            },
            **rep,
        }

    def _pooled_derivative_arrays(self, reach_lengths):
        """Cached component arrays of the pooled pressure for derivatives."""
        key = tuple(sorted((r, float(v or 0.0)) for r, v in reach_lengths.items()))
        cache = self.__dict__.setdefault("_pooled_derivative_cache", {})
        if key not in cache:
            spec = self.pooled_pressure_spec(reach_lengths)
            terms = spec["flow_dependent_terms"]
            reaches = sorted({c["reach"] for t in terms for c in t["components"]})
            rows = [
                (i, reaches.index(c["reach"]), t["week"], c["c"], c["p"], c["W_max"], c["q_sat"])
                for i, t in enumerate(terms)
                for c in t["components"]
            ]
            term, reach_k, week, c, p, W_max, q_sat = (np.array(x) for x in zip(*rows))
            var = reach_k.astype(int) * self.N_WEEKS + week.astype(int)
            cache[key] = {
                "spec": spec,
                "reaches": reaches,
                "alpha": np.array([t["alpha"] for t in terms], dtype=float),
                "term": term.astype(int),
                "reach_k": reach_k.astype(int),
                "week": week.astype(int),
                "var": var,
                "c": c.astype(float),
                "p": p.astype(float),
                "W_max": W_max.astype(float),
                "q_sat": q_sat.astype(float),
                "groups": [np.flatnonzero(term == i) for i in range(len(terms))],
            }
        return cache[key]

    def pooled_abundance_derivatives(self, reach_flow_path, reach_lengths, include_hessian=True):
        """Pooled seasonal abundance with its analytic gradient and Hessian (Eqs. 13-14)."""
        A = self._pooled_derivative_arrays(reach_lengths)
        spec, reaches = A["spec"], A["reaches"]
        index = {
            (reach, week): k * self.N_WEEKS + week for k, reach in enumerate(reaches) for week in range(self.N_WEEKS)
        }
        flow_matrix = np.vstack([self._validate_flows(r, reach_flow_path[r]) for r in reaches])
        n_vars = len(reaches) * self.N_WEEKS
        wua, d1, d2 = self._bounded_wua_derivatives(
            flow_matrix[A["reach_k"], A["week"]], A["p"], A["W_max"], A["q_sat"]
        )
        alpha = A["alpha"]
        capacity = np.bincount(A["term"], weights=A["c"] * wua, minlength=len(alpha))
        if np.any(capacity <= 0.0):
            raise ValueError("Pooled capacity is zero in an occupied stage-week.")
        first, second = A["c"] * d1, A["c"] * d2
        K = capacity[A["term"]]
        a = alpha[A["term"]]

        theta = float(spec["constant_pressure"] + np.sum(alpha / capacity))
        theta_gradient = np.zeros(n_vars, dtype=float)
        np.add.at(theta_gradient, A["var"], -a * first / K**2)
        theta_hessian = None
        if include_hessian:
            theta_hessian = np.zeros((n_vars, n_vars), dtype=float)
            for i, g in enumerate(A["groups"]):
                cols = A["var"][g]
                theta_hessian[np.ix_(cols, cols)] += 2.0 * alpha[i] * np.outer(first[g], first[g]) / capacity[i] ** 3
            np.add.at(theta_hessian, (A["var"], A["var"]), -a * second / K**2)

        scale = float(spec["nstar_scale"])
        if scale <= 0.0:
            nstar, gradient = 0.0, np.zeros(n_vars)
            hessian = np.zeros((n_vars, n_vars)) if include_hessian else None
        else:
            nstar = scale / theta
            gradient = -scale * theta_gradient / theta**2
            hessian = None
            if include_hessian:
                hessian = scale * (2.0 * np.outer(theta_gradient, theta_gradient) / theta**3 - theta_hessian / theta**2)
        return {
            "nstar": float(nstar),
            "gradient": gradient,
            "hessian": hessian,
            "theta": float(theta),
            "reaches": reaches,
            "index": index,
            "derivative_method": "analytic_bounded_power_pooled_steady_state",
        }

    def pooled_directional_derivatives(self, reach_flow_path, reach_direction, volumes, reach_lengths):
        """Pooled abundance and directional derivative over an array of augmentation volumes."""
        A = self._pooled_derivative_arrays(reach_lengths)
        spec, reaches = A["spec"], A["reaches"]
        volumes = np.asarray(volumes, dtype=float)
        base = np.vstack([self._validate_flows(r, reach_flow_path[r]) for r in reaches])
        step = np.vstack([np.asarray(reach_direction.get(r, np.zeros(self.N_WEEKS)), dtype=float) for r in reaches])
        q0 = base[A["reach_k"], A["week"]]
        dq = step[A["reach_k"], A["week"]]
        flows = q0[None, :] + volumes[:, None] * dq[None, :]  # volume x component
        if not np.all(np.isfinite(flows)) or np.any(flows < 0.0):
            raise ValueError("Flows along the ray must be finite and nonnegative.")

        wua, d1, _ = self._bounded_wua_derivatives(flows, A["p"], A["W_max"], A["q_sat"])
        alpha = A["alpha"]
        membership = np.zeros((len(A["term"]), len(alpha)))
        membership[np.arange(len(A["term"])), A["term"]] = 1.0
        capacity = (A["c"] * wua) @ membership  # volume x term
        if np.any(capacity <= 0.0):
            raise ValueError("Pooled capacity is zero in an occupied stage-week.")
        K = capacity[:, A["term"]]
        theta = spec["constant_pressure"] + np.sum(alpha / capacity, axis=1)
        theta_slope = np.sum(-alpha[A["term"]] * A["c"] * d1 * dq / K**2, axis=1)

        scale = float(spec["nstar_scale"])
        if scale <= 0.0:
            return np.zeros_like(volumes), np.zeros_like(volumes)
        return scale / theta, -scale * theta_slope / theta**2
