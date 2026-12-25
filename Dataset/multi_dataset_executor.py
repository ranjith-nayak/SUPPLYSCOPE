import pandas as pd


class MultiDatasetExecutor:

    def __init__(self, data, relationships):
        self.data = data
        self.relationships = relationships
        self.datasets = data.get_datasets()

    # =========================================================
    # LOAD DATASET
    # =========================================================

    def _refresh_datasets(self):
        """Refresh references in case data was reloaded or cleaned."""
        self.datasets = self.data.get_datasets()

    @staticmethod
    def _add_derived_columns(df):
        """Add safe, transparent derived fields when source columns exist."""
        result = df.copy()
        if {"Stock_Level", "Reorder_Point"}.issubset(result.columns):
            stock = pd.to_numeric(result["Stock_Level"], errors="coerce")
            reorder = pd.to_numeric(result["Reorder_Point"], errors="coerce")
            result["Below_Reorder_Point"] = stock.lt(reorder) & stock.notna() & reorder.notna()
        if {"Ship_Date", "Delivery_Date"}.issubset(result.columns):
            shipped = pd.to_datetime(result["Ship_Date"], errors="coerce")
            delivered = pd.to_datetime(result["Delivery_Date"], errors="coerce")
            result["Transit_Time_Days"] = (delivered - shipped).dt.total_seconds() / 86400
            result.loc[result["Transit_Time_Days"] < 0, "Transit_Time_Days"] = pd.NA
        return result

    def _get_dataset(self, name):
        self._refresh_datasets()
        normalized = str(name).strip().lower().replace(" ", "_")
        aliases = {"demandforecast": "demand_forecast", "demand_forecast": "demand_forecast"}
        normalized = aliases.get(normalized, normalized)
        for key, df in self.datasets.items():
            if str(key).strip().lower().replace(" ", "_") == normalized:
                if df is None:
                    raise ValueError(f"Dataset is not loaded: {name}")
                return self._add_derived_columns(df)
        raise ValueError(f"Dataset not found: {name}. Available datasets: {', '.join(self.datasets)}")

    # =========================================================
    # JOIN DATASETS
    # =========================================================

    def _join(self, current_df, current_dataset, join):
        required = {"right_dataset", "left_key", "right_key"}
        missing = required - set(join)
        if missing:
            raise ValueError(f"Join definition is missing: {', '.join(sorted(missing))}")
        left_key, right_key = join["left_key"], join["right_key"]
        right_dataset = join["right_dataset"]
        if left_key not in current_df.columns:
            raise ValueError(f"Join left key '{left_key}' is not available after joining {current_dataset}. Check the join order.")
        right_df = self._get_dataset(right_dataset)
        if right_key not in right_df.columns:
            raise ValueError(f"Join right key '{right_key}' not found in dataset '{right_dataset}'.")

        # Keep the join key and only columns not already present on the left.
        payload_columns = [c for c in right_df.columns if c == right_key or c not in current_df.columns]
        right_df = right_df[payload_columns].copy()
        merge_key = right_key
        if right_key in current_df.columns and right_key != left_key:
            merge_key = "__supply_scope_join_key__"
            while merge_key in current_df.columns or merge_key in right_df.columns:
                merge_key += "_"
            right_df = right_df.rename(columns={right_key: merge_key})
        result = current_df.merge(right_df, left_on=left_key, right_on=merge_key, how="left")
        if merge_key != right_key and merge_key in result.columns:
            result = result.drop(columns=[merge_key])
        return result

    # =========================================================
    # FILTERS
    # =========================================================

    def _apply_filters(self, df, filters):

        result = df.copy()

        for condition in filters:

            column = condition["column"]
            operator = str(
                condition.get("operator", "equals")
            ).strip().lower()

            # Normalize common model-generated operator variants.
            operator_aliases = {
                "equal": "equals",
                "==": "equals",
                "=": "equals",
                "not equal": "not_equals",
                "!=": "not_equals",
                "greater_than_or_equal_to": "greater_than_or_equal",
                "greater than or equal": "greater_than_or_equal",
                "greater than or equal to": "greater_than_or_equal",
                "gte": "greater_than_or_equal",
                "less_than_or_equal_to": "less_than_or_equal",
                "less than or equal": "less_than_or_equal",
                "less than or equal to": "less_than_or_equal",
                "lte": "less_than_or_equal",
                "gt": "greater_than",
                "lt": "less_than",
                "not in": "not_in",
            }
            operator = operator_aliases.get(operator, operator)

            value = condition.get("value")

            if column not in result.columns:
                raise ValueError(
                    f"Filter column not found: {column}"
                )

            series = result[column]

            # If the data column is date-like but was not parsed during
            # loading, compare normalized datetime values safely.
            date_column = (
                pd.api.types.is_datetime64_any_dtype(series)
                or column.lower().endswith(("_date", "_month"))
            )
            if date_column and operator in {
                "equals", "not_equals",
                "greater_than_or_equal", "less_than_or_equal",
                "greater_than", "less_than"
            }:
                parsed_series = pd.to_datetime(series, errors="coerce")
                if parsed_series.notna().any():
                    series = parsed_series

            # A plan may compare two columns, such as Stock_Level < Reorder_Point,
            # or send a number as text.
            if isinstance(value, str) and operator not in {"contains", "in", "not_in"}:
                if value in result.columns:
                    value = result[value]
                elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                    try:
                        value = float(value.replace(",", ""))
                    except ValueError:
                        raise ValueError(
                            f"Filter value for {column} is not a number or a column: {value}"
                        )

            if operator == "equals":

                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)
                mask = series == value

            elif operator == "not_equals":

                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)
                mask = series != value

            elif operator == "contains":

                mask = (
                    series.astype(str)
                    .str.contains(
                        str(value),
                        case=False,
                        na=False
                    )
                )

            elif operator in ("greater_than_or_equal", ">="):

                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)

                mask = series >= value

            elif operator in ("less_than_or_equal", "<="):

                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)

                mask = series <= value

            elif operator in ("greater_than", ">"):

                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)

                mask = series > value

            elif operator in ("less_than", "<"):

                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)

                mask = series < value

            elif operator in ("in", "not_in"):

                values = (
                    value
                    if isinstance(
                        value,
                        list
                    )
                    else [value]
                )

                if operator == "not_in":
                    mask = ~series.isin(values)
                else:
                    mask = series.isin(values)

            else:

                raise ValueError(
                    f"Unsupported filter operator: {operator}"
                )

            result = result.loc[mask].copy()

        return result

    # =========================================================
    # METRIC
    # =========================================================

    def _calculate_metric(
        self,
        df,
        column,
        aggregation,
        metric=None
    ):

        if aggregation == "count":
            # Count rows for explicit row-count tokens; otherwise count non-null values.
            if column is None or str(column).strip().lower() in {"*", "rows", "row", "records", "all"}:
                return int(len(df))
            if column not in df.columns:
                raise ValueError(f"Count column not found: {column}")
            return int(df[column].count())

        if aggregation == "count_if":
            condition_column = metric.get("condition_column")
            condition_operator = str(metric.get("condition_operator", "in")).lower()
            condition_values = metric.get("condition_values", [])
            if condition_column not in df.columns:
                raise ValueError(f"Conditional count column not found: {condition_column}")
            series = df[condition_column].astype(str).str.strip().str.casefold()
            values = [str(value).strip().casefold() for value in (condition_values if isinstance(condition_values, list) else [condition_values])]
            if condition_operator == "in":
                mask = series.isin(values)
            elif condition_operator == "equals":
                mask = series.eq(values[0] if values else "")
            else:
                raise ValueError(f"Unsupported count_if operator: {condition_operator}")
            return int(mask.sum())

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if aggregation == "sum":

            return series.sum()

        if aggregation == "average":

            return series.mean()

        if aggregation == "min":

            return series.min()

        if aggregation == "max":

            return series.max()

        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )

    # =========================================================
    # TIME-AWARE GROUPING
    # =========================================================

    def _prepare_grouping(self, df, group_by):
        """
        Supports explicit time grouping tokens such as:
        Order_Date__month, Order_Date__quarter, Order_Date__year.

        The planner must use these tokens only when the user asks
        for a time-based grouping. Ordinary columns remain unchanged.
        """
        if not group_by:
            return df, [], {}

        if isinstance(group_by, str):
            group_by = [group_by]

        prepared = df.copy()
        resolved_columns = []
        display_names = {}

        for item in group_by:
            if not isinstance(item, str):
                raise ValueError(
                    f"Invalid group_by entry: {item!r}"
                )

            if "__" not in item:
                if item not in prepared.columns:
                    raise ValueError(
                        f"Grouping column not found: {item}"
                    )
                resolved_columns.append(item)
                continue

            source_column, grain = item.rsplit("__", 1)
            grain = grain.lower()

            if source_column not in prepared.columns:
                raise ValueError(
                    f"Date grouping column not found: {source_column}"
                )

            if grain not in {"month", "quarter", "year"}:
                raise ValueError(
                    f"Unsupported time grouping: {item}. "
                    "Use __month, __quarter, or __year."
                )

            dates = pd.to_datetime(
                prepared[source_column],
                errors="coerce"
            )

            if grain == "month":
                key = f"__time_{source_column}_month"
                prepared[key] = dates.dt.to_period("M").astype("string")
                display_names[key] = f"{source_column.rsplit('_', 1)[0]}_Month"
            elif grain == "quarter":
                key = f"__time_{source_column}_quarter"
                prepared[key] = dates.dt.to_period("Q").astype("string")
                display_names[key] = f"{source_column.rsplit('_', 1)[0]}_Quarter"
            else:
                key = f"__time_{source_column}_year"
                prepared[key] = dates.dt.year.astype("Int64")
                display_names[key] = f"{source_column.rsplit('_', 1)[0]}_Year"

            resolved_columns.append(key)

        return prepared, resolved_columns, display_names

    # =========================================================
    # GROUP + MULTIPLE METRICS
    # =========================================================

    def _group_and_calculate(
        self,
        df,
        group_by,
        metrics
    ):

        grouped = df.groupby(
            group_by,
            dropna=False
        )

        result = grouped.size().reset_index(
            name="_row_count"
        )

        result = result.drop(
            columns=["_row_count"]
        )

        for metric in metrics:

            column = metric["column"]
            aggregation = metric["aggregation"]
            name = metric["name"]

            if aggregation == "count":
                if column is None or str(column).strip().lower() in {"*", "rows", "row", "records", "all"}:
                    values = grouped.size().reset_index(name=name)
                else:
                    if column not in df.columns:
                        raise ValueError(f"Count column not found: {column}")
                    values = grouped[column].count().reset_index(name=name)

            elif aggregation == "count_if":
                condition_column = metric.get("condition_column")
                condition_operator = str(metric.get("condition_operator", "in")).lower()
                condition_values = metric.get("condition_values", [])
                if condition_column not in df.columns:
                    raise ValueError(f"Conditional count column not found: {condition_column}")
                values_list = condition_values if isinstance(condition_values, list) else [condition_values]
                normalized_series = df[condition_column].astype(str).str.strip().str.casefold()
                normalized_values = [str(value).strip().casefold() for value in values_list]
                if condition_operator == "in":
                    mask = normalized_series.isin(normalized_values)
                elif condition_operator == "equals":
                    mask = normalized_series.eq(normalized_values[0] if normalized_values else "")
                else:
                    raise ValueError(f"Unsupported count_if operator: {condition_operator}")
                conditional = df.loc[mask].copy()
                # Conditional count means matching rows, not non-null values in a metric column.
                values = conditional.groupby(group_by, dropna=False).size().reset_index(name=name)

            else:

                numeric = df.copy()

                numeric[column] = pd.to_numeric(
                    numeric[column],
                    errors="coerce"
                )

                grouped_numeric = numeric.groupby(
                    group_by,
                    dropna=False
                )

                if aggregation == "sum":

                    values = (
                        grouped_numeric[column]
                        .sum()
                        .reset_index(
                            name=name
                        )
                    )

                elif aggregation == "average":

                    values = (
                        grouped_numeric[column]
                        .mean()
                        .reset_index(
                            name=name
                        )
                    )

                elif aggregation == "min":

                    values = (
                        grouped_numeric[column]
                        .min()
                        .reset_index(
                            name=name
                        )
                    )

                elif aggregation == "max":

                    values = (
                        grouped_numeric[column]
                        .max()
                        .reset_index(
                            name=name
                        )
                    )

                else:

                    raise ValueError(
                        f"Unsupported aggregation: {aggregation}"
                    )

            result = result.merge(
                values,
                on=group_by,
                how="left"
            )
            if aggregation == "count_if":
                result[name] = result[name].fillna(0).astype("int64")

        return result
        # =========================================================
    # CALCULATIONS
    # =========================================================

    @staticmethod
    def _is_share_of_total(calculation, metrics):
        """True when a percentage means "part of the overall total".

        Dividing a metric by itself row by row always gives 100%, so a plan
        that names the same metric twice is asking for each row's share.
        """
        if calculation.get("type") == "percentage_of_total":
            return True
        numerator = calculation.get("numerator")
        denominator = calculation.get("denominator")
        if numerator == denominator:
            return True

        def definition(name):
            for metric in metrics or []:
                if metric.get("name") == name:
                    return {k: v for k, v in metric.items() if k != "name"}
            return None

        first, second = definition(numerator), definition(denominator)
        return first is not None and first == second

    def _apply_calculations(self, result, calculations, metrics=None):

        if not calculations:
            return result

        result = result.copy()

        for calculation in calculations:

            calculation_type = calculation.get("type")
            name = calculation.get("name")

            # -------------------------------------------------
            # SHARE OF TOTAL
            # -------------------------------------------------

            if calculation_type in {"percentage", "percentage_of_total"} and (
                self._is_share_of_total(calculation, metrics)
            ):

                numerator = calculation.get("numerator")
                if numerator not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {numerator}"
                    )

                aggregation = next(
                    (m.get("aggregation") for m in metrics or [] if m.get("name") == numerator),
                    None,
                )
                if aggregation not in {None, "sum", "count", "count_if"}:
                    raise ValueError(
                        f"A share of the total can't be calculated from an {aggregation}."
                    )

                # Runs before the row limit, so the total covers every group.
                values = pd.to_numeric(result[numerator], errors="coerce")
                total = values.sum()
                result[name] = (values / total * 100) if total else float("nan")

            # -------------------------------------------------
            # PERCENTAGE
            # -------------------------------------------------

            elif calculation_type == "percentage":

                numerator = calculation.get("numerator")
                denominator = calculation.get("denominator")

                if numerator not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {numerator}"
                    )

                if denominator not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {denominator}"
                    )

                result[name] = (
                    pd.to_numeric(
                        result[numerator],
                        errors="coerce"
                    )
                    /
                    pd.to_numeric(
                        result[denominator],
                        errors="coerce"
                    )
                    * 100
                )

            # -------------------------------------------------
            # RATIO
            # -------------------------------------------------

            elif calculation_type == "ratio":

                numerator = calculation.get("numerator")
                denominator = calculation.get("denominator")

                if numerator not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {numerator}"
                    )

                if denominator not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {denominator}"
                    )

                denominator_values = pd.to_numeric(
                    result[denominator],
                    errors="coerce"
                )

                numerator_values = pd.to_numeric(
                    result[numerator],
                    errors="coerce"
                )

                result[name] = (
                    numerator_values /
                    denominator_values.replace(0, pd.NA)
                )

            # -------------------------------------------------
            # DIFFERENCE
            # -------------------------------------------------

            elif calculation_type == "difference":

                first = calculation.get("first")
                second = calculation.get("second")

                if first not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {first}"
                    )

                if second not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {second}"
                    )

                result[name] = (
                    pd.to_numeric(
                        result[first],
                        errors="coerce"
                    )
                    -
                    pd.to_numeric(
                        result[second],
                        errors="coerce"
                    )
                )

            # -------------------------------------------------
            # ADDITION
            # -------------------------------------------------

            elif calculation_type == "sum":

                first = calculation.get("first")
                second = calculation.get("second")

                if first not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {first}"
                    )

                if second not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {second}"
                    )

                result[name] = (
                    pd.to_numeric(
                        result[first],
                        errors="coerce"
                    )
                    +
                    pd.to_numeric(
                        result[second],
                        errors="coerce"
                    )
                )

            # -------------------------------------------------
            # MULTIPLICATION
            # -------------------------------------------------

            elif calculation_type == "multiply":

                first = calculation.get("first")
                second = calculation.get("second")

                if first not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {first}"
                    )

                if second not in result.columns:
                    raise ValueError(
                        f"Calculation column not found: {second}"
                    )

                result[name] = (
                    pd.to_numeric(
                        result[first],
                        errors="coerce"
                    )
                    *
                    pd.to_numeric(
                        result[second],
                        errors="coerce"
                    )
                )

            else:

                raise ValueError(
                    f"Unsupported calculation type: "
                    f"{calculation_type}"
                )

        return result

    # =========================================================
    # EXECUTE
    # =========================================================

    def execute(self, plan):

        datasets = plan["datasets"]

        if not datasets:
            raise ValueError(
                "No datasets specified."
            )

        # Start with first dataset
        base_dataset = datasets[0]

        df = self._get_dataset(
            base_dataset
        )

        # -----------------------------------------------------
        # JOINS
        # -----------------------------------------------------

        for join in plan.get(
            "joins",
            []
        ):

            df = self._join(
                df,
                base_dataset,
                join
            )

        # -----------------------------------------------------
        # FILTERS
        # -----------------------------------------------------

        df = self._apply_filters(
            df,
            plan.get(
                "filters",
                []
            )
        )

        # -----------------------------------------------------
        # RAW RECORD / DETAIL MODE
        # -----------------------------------------------------
        operation = str(plan.get("operation", "group_by")).strip().lower()
        result_mode = str(plan.get("result_mode", "")).strip().lower()
        raw_modes = {"raw_rows", "rows", "records", "details", "list", "raw", "show_rows"}
        if operation in raw_modes or result_mode in raw_modes or plan.get("return_rows") is True:
            requested_columns = plan.get("columns") or plan.get("select_columns")
            if requested_columns:
                missing_columns = [c for c in requested_columns if c not in df.columns]
                if missing_columns:
                    raise ValueError(f"Requested output columns not found: {', '.join(missing_columns)}")
                result = df[requested_columns].copy()
            else:
                result = df.copy()
            sort_by = plan.get("sort_by")
            if sort_by:
                if sort_by not in result.columns:
                    raise ValueError(f"Sort column not found: {sort_by}")
                result = result.sort_values(sort_by, ascending=str(plan.get("sort_order", "desc")).lower() == "asc")
            limit = plan.get("limit")
            if limit is not None:
                try:
                    limit = max(0, min(int(limit), 500))
                except (TypeError, ValueError):
                    raise ValueError("Row limit must be a whole number.")
                result = result.head(limit)
            result = result.reset_index(drop=True)
            return {"type": "table", "result_mode": "raw_rows", "row_count": len(result), "source_row_count": len(df), "data": result}

        # -----------------------------------------------------
        # GROUPING
        # -----------------------------------------------------

        group_by = plan.get(
            "group_by",
            []
        )

        metrics = plan.get("metrics", [])
        if not metrics:
            raise ValueError("The analysis plan contains no metrics. Try rephrasing the question.")

        df, resolved_group_by, group_display_names = self._prepare_grouping(
            df,
            group_by
        )

        if resolved_group_by:

            result = self._group_and_calculate(
                df,
                resolved_group_by,
                metrics
            )

            # Keep internal helper names out of the user-facing result.
            result = result.rename(columns=group_display_names)

        else:

            result = {}

            for metric in metrics:

                result[
                    metric["name"]
                ] = self._calculate_metric(
                    df,
                    metric["column"],
                    metric["aggregation"],
                    metric=metric
                )

            result = pd.DataFrame(
                [result]
            )
        
        # -----------------------------------------------------
        # CALCULATIONS
        # -----------------------------------------------------

        result = self._apply_calculations(
            result,
            plan.get("calculations", []),
            metrics
        )

        # -----------------------------------------------------
        # SORT
        # -----------------------------------------------------

        sort_by = plan.get(
            "sort_by"
        )

        sort_order = plan.get(
            "sort_order",
            "desc"
        )

        if sort_by and sort_by in result.columns:

            result = result.sort_values(
                by=sort_by,
                ascending=(
                    sort_order == "asc"
                )
            )

        # -----------------------------------------------------
        # LIMIT
        # -----------------------------------------------------

        limit = plan.get(
            "limit"
        )

        if limit:

            result = result.head(
                limit
            )

        result = result.reset_index(
            drop=True
        )

        return {
            "type": "table",
            "data": result
        }