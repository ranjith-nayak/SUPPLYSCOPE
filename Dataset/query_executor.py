import pandas as pd

from .analytics_engine import SupplyScopeAnalytics
from .relationship_engine import SupplyScopeRelationships
from .query_planner import QueryPlanner


class SupplyScopeQueryExecutor:
    """
    Executes SupplyScope query plans using Pandas.

    Important design rule:
    - Orders is the fact table for order count, quantity and revenue.
    - Products, Suppliers, Warehouses and Regions provide dimensions.
    - Related dimension columns are joined only when required.
    - SQL is not used.
    """

    def __init__(self, data):
        self.data = data
        self.analytics = SupplyScopeAnalytics(data)
        self.relationships = SupplyScopeRelationships(data)
        self.planner = QueryPlanner()

    # =========================================================
    # DATASET HELPERS
    # =========================================================

    def _datasets(self):
        return self.data.get_datasets()

    def _dataset_has_column(self, dataset, column):
        if not column:
            return False

        df = self.analytics.get_dataset(dataset)
        return column in df.columns

    def _find_column_dataset(self, column):
        matches = self.relationships.find_column_datasets(column)

        if not matches:
            return None

        return matches[0]["dataset"]

    def _resolve_base_dataset(self, query):
        dataset = query["dataset"]
        column = query.get("column")
        group_by = query.get("group_by")

        # Revenue and Quantity are order-level facts.
        if column in {"Revenue", "Quantity", "Order_ID", "Order_Date"}:
            return "orders"

        # If the selected dataset cannot supply the metric,
        # move to the dataset that actually contains it.
        if column and not self._dataset_has_column(dataset, column):
            found = self._find_column_dataset(column)
            if found:
                return found

        # Grouped entity questions should normally start from Orders
        # when the user is asking about orders.
        if (
            group_by
            and not self._dataset_has_column(dataset, group_by)
            and dataset in {
                "products", "suppliers", "warehouses", "regions"
            }
        ):
            return "orders"

        return dataset

    # =========================================================
    # JOIN ENGINE
    # =========================================================

    def _prepare_joined_dataframe(
        self,
        dataset,
        filters,
        group_by=None,
        sort_by=None,
        column=None
    ):
        """
        Join only the dimension datasets required by the query.

        Unlike the old implementation, this never joins a full dimension
        blindly and therefore avoids duplicate-column insertion errors.
        """

        current_df = self.analytics.get_dataset(dataset).copy()

        required_columns = []

        if column:
            required_columns.append(column)

        for condition in filters:
            if condition.get("column"):
                required_columns.append(condition["column"])

        if group_by:
            required_columns.append(group_by)

        generated_columns = {
            "Count", "Total", "Average", "Minimum", "Maximum",
            "count", "total", "average", "minimum", "maximum"
        }

        if sort_by and sort_by not in generated_columns:
            required_columns.append(sort_by)

        # Remove duplicates while preserving order.
        required_columns = list(dict.fromkeys(required_columns))

        base_dataset = dataset
        required_datasets = []

        for required_column in required_columns:
            if required_column in current_df.columns:
                continue

            matches = self.relationships.find_column_datasets(
                required_column
            )

            if not matches:
                raise ValueError(
                    f"Column not found: {required_column}"
                )

            target_dataset = None

            for match in matches:
                candidate = match["dataset"]

                try:
                    self.relationships.find_path(
                        base_dataset,
                        candidate
                    )
                    target_dataset = candidate
                    break
                except ValueError:
                    continue

            if target_dataset is None:
                raise ValueError(
                    f"No relationship from '{base_dataset}' "
                    f"to column '{required_column}'."
                )

            if target_dataset != base_dataset:
                required_datasets.append(target_dataset)

        required_datasets = list(dict.fromkeys(required_datasets))

        # Join each required dimension directly to the original fact table.
        # The relationship engine keeps the original fact keys, so multiple
        # dimension joins remain valid.
        for target_dataset in required_datasets:
            current_df = self.relationships.join_dataframe(
                current_df,
                base_dataset,
                target_dataset
            )

        # Remove accidental suffixed duplicate columns if the same logical
        # column already existed. Keep the unsuffixed/original column.
        duplicate_suffixes = tuple(
            f"_{name}" for name in required_datasets
        )

        for col in list(current_df.columns):
            if col.endswith(duplicate_suffixes):
                original = col.rsplit("_", 1)[0]
                if original in current_df.columns:
                    current_df.drop(columns=[col], inplace=True)

        return current_df

    # =========================================================
    # FILTER ENGINE
    # =========================================================

    def _apply_filters(self, df, filters):
        result = df.copy()

        for condition in filters:
            column = condition["column"]
            operator = condition.get("operator", "equals")
            value = condition.get("value")

            if column not in result.columns:
                raise ValueError(
                    f"Column not found while filtering: {column}"
                )

            series = result[column]

            # Date-aware comparison.
            if pd.api.types.is_datetime64_any_dtype(series):
                try:
                    value = pd.to_datetime(value)
                except Exception:
                    pass

            if operator == "equals":
                mask = series == value

            elif operator == "not_equals":
                mask = series != value

            elif operator == "contains":
                mask = series.astype(str).str.contains(
                    str(value),
                    case=False,
                    na=False
                )

            elif operator == "greater_than":
                mask = series > value

            elif operator == "less_than":
                mask = series < value

            elif operator == "greater_equal":
                mask = series >= value

            elif operator == "less_equal":
                mask = series <= value

            elif operator == "in":
                values = value if isinstance(value, (list, tuple, set)) else [value]
                mask = series.isin(values)

            else:
                raise ValueError(
                    f"Unsupported filter operator: {operator}"
                )

            result = result.loc[mask].copy()

        return result

    # =========================================================
    # EXECUTE QUERY
    # =========================================================

    def execute(self, query):
        valid, message = self.planner.validate(query)

        if not valid:
            raise ValueError(f"Invalid query: {message}")

        original_dataset = query["dataset"]
        dataset = self._resolve_base_dataset(query)

        # Work on a copy of the query so we never mutate the planner result.
        query = dict(query)
        query["dataset"] = dataset

        operation = query["operation"]
        column = query.get("column")
        filters = query.get("filters", [])
        group_by = query.get("group_by")
        sort_by = query.get("sort_by")
        descending = query.get("descending", True)
        limit = query.get("limit")

        # Generated aggregation columns are not source columns.
        generated_columns = {
            "Count", "Total", "Average", "Minimum", "Maximum",
            "count", "total", "average", "minimum", "maximum"
        }

        needs_join = False

        for condition in filters:
            if condition["column"] not in self.analytics.get_dataset(dataset).columns:
                needs_join = True
                break

        if group_by and group_by not in self.analytics.get_dataset(dataset).columns:
            needs_join = True

        if (
            column
            and column not in self.analytics.get_dataset(dataset).columns
        ):
            needs_join = True

        if (
            sort_by
            and sort_by not in self.analytics.get_dataset(dataset).columns
            and sort_by not in generated_columns
        ):
            needs_join = True

        if needs_join:
            working_df = self._prepare_joined_dataframe(
                dataset=dataset,
                filters=filters,
                group_by=group_by,
                sort_by=sort_by,
                column=column
            )
        else:
            working_df = self.analytics.get_dataset(dataset).copy()

        working_df = self._apply_filters(
            working_df,
            filters
        )

        return self._execute_operation(
            working_df,
            operation,
            column,
            group_by,
            sort_by,
            descending,
            limit,
            query
        )

    # =========================================================
    # ANALYTICAL OPERATIONS
    # =========================================================

    def _execute_operation(
        self,
        df,
        operation,
        column=None,
        group_by=None,
        sort_by=None,
        descending=True,
        limit=None,
        query=None
    ):
        # -----------------------------------------------------
        # COUNT
        # -----------------------------------------------------
        if operation == "count":
            value = len(df)

            return {
                "type": "scalar",
                "operation": "count",
                "value": int(value)
            }

        # -----------------------------------------------------
        # SUM
        # -----------------------------------------------------
        if operation == "sum":
            if not column:
                raise ValueError("SUM requires a column.")

            value = pd.to_numeric(
                df[column],
                errors="coerce"
            ).sum()

            return {
                "type": "scalar",
                "operation": "sum",
                "column": column,
                "value": float(value)
            }

        # -----------------------------------------------------
        # AVERAGE
        # -----------------------------------------------------
        if operation == "average":
            if not column:
                raise ValueError("AVERAGE requires a column.")

            value = pd.to_numeric(
                df[column],
                errors="coerce"
            ).mean()

            return {
                "type": "scalar",
                "operation": "average",
                "column": column,
                "value": float(value)
            }

        # -----------------------------------------------------
        # MIN
        # -----------------------------------------------------
        if operation == "min":
            if not column:
                raise ValueError("MIN requires a column.")

            value = pd.to_numeric(
                df[column],
                errors="coerce"
            ).min()

            return {
                "type": "scalar",
                "operation": "min",
                "column": column,
                "value": value
            }

        # -----------------------------------------------------
        # MAX
        # -----------------------------------------------------
        if operation == "max":
            if not column:
                raise ValueError("MAX requires a column.")

            value = pd.to_numeric(
                df[column],
                errors="coerce"
            ).max()

            return {
                "type": "scalar",
                "operation": "max",
                "column": column,
                "value": value
            }

        # -----------------------------------------------------
        # GROUP BY
        # -----------------------------------------------------
        if operation == "group_by":
            if not group_by:
                raise ValueError(
                    "GROUP BY requires a group_by column."
                )

            if group_by not in df.columns:
                raise ValueError(
                    f"Column not found: {group_by}"
                )

            # A dimension name used as both column and group means
            # "count records by that dimension".
            is_count_group = (
                column is None
                or column == group_by
                or not pd.api.types.is_numeric_dtype(df[column])
            )

            if is_count_group:
                grouped = (
                    df.groupby(group_by, dropna=False)
                    .size()
                    .reset_index(name="Count")
                )
                default_sort = "Count"

            else:
                numeric_series = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

                temp = df[[group_by]].copy()
                temp["_metric"] = numeric_series

                grouped = (
                    temp.groupby(group_by, dropna=False)["_metric"]
                    .sum()
                    .reset_index(name="Total")
                )
                default_sort = "Total"

            effective_sort = sort_by

            if effective_sort not in grouped.columns:
                effective_sort = default_sort

            grouped = grouped.sort_values(
                effective_sort,
                ascending=not descending
            ).reset_index(drop=True)

            if limit:
                grouped = grouped.head(limit).reset_index(drop=True)

            return {
                "type": "table",
                "operation": "group_by",
                "data": grouped
            }

                # -----------------------------------------------------
        # TOP N / BOTTOM N
        # -----------------------------------------------------
        if operation in {"top_n", "bottom_n"}:

            limit = query.get("limit", 5)
            ascending = operation == "bottom_n"

            # -------------------------------------------------
            # TOP/BOTTOM N BY GROUP
            # Example:
            # "Which region has the highest revenue?"
            #
            # Region_ID -> SUM(Revenue) -> sort -> top 1
            # -------------------------------------------------
            if group_by:

                if not column:
                    raise ValueError(
                        "TOP/BOTTOM N with group_by requires a metric column."
                    )

                if group_by not in df.columns:
                    raise ValueError(
                        f"Column not found: {group_by}"
                    )

                if column not in df.columns:
                    raise ValueError(
                        f"Column not found: {column}"
                    )

                numeric_series = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

                temp = df[[group_by]].copy()
                temp["_metric"] = numeric_series

                aggregation = query.get("aggregation", "sum")

                if aggregation == "sum":

                    grouped = (
                        temp.groupby(
                            group_by,
                            dropna=False
                        )["_metric"]
                        .sum()
                        .reset_index(name="Total")
                    )

                elif aggregation == "average":

                    grouped = (
                        temp.groupby(
                            group_by,
                            dropna=False
                        )["_metric"]
                        .mean()
                        .reset_index(name="Total")
                    )

                elif aggregation == "min":

                    grouped = (
                        temp.groupby(
                            group_by,
                            dropna=False
                        )["_metric"]
                        .min()
                        .reset_index(name="Total")
                    )

                elif aggregation == "max":

                    grouped = (
                        temp.groupby(
                            group_by,
                            dropna=False
                        )["_metric"]
                        .max()
                        .reset_index(name="Total")
                    )

                elif aggregation == "count":

                    grouped = (
                        temp.groupby(
                            group_by,
                            dropna=False
                        )["_metric"]
                        .count()
                        .reset_index(name="Total")
                    )

                else:
                    raise ValueError(
                        f"Unsupported aggregation for TOP/BOTTOM N: {aggregation}"
                    )

                grouped = (
                    grouped
                    .sort_values(
                        by="Total",
                        ascending=ascending
                    )
                    .head(limit)
                    .reset_index(drop=True)
                )

                return {
                    "type": "table",
                    "operation": operation,
                    "group_by": group_by,
                    "column": column,
                    "aggregation": aggregation,
                    "data": grouped
                }

            # -------------------------------------------------
            # NORMAL ROW-LEVEL TOP/BOTTOM N
            # Example:
            # "Show the top 5 orders by revenue"
            # -------------------------------------------------
            if not column:
                raise ValueError(
                    "TOP/BOTTOM N requires a column."
                )

            result = (
                df
                .sort_values(
                    by=column,
                    ascending=ascending
                )
                .head(limit)
                .reset_index(drop=True)
            )

            return {
                "type": "table",
                "operation": operation,
                "data": result
            }
        # -----------------------------------------------------
        # PERCENTAGE
        # -----------------------------------------------------
        if operation == "percentage":
            total = len(
                self.analytics.get_dataset(
                    query.get("dataset", "orders")
                    if query else "orders"
                )
            )

            value = (
                (len(df) / total) * 100
                if total
                else 0.0
            )

            return {
                "type": "scalar",
                "operation": "percentage",
                "value": float(value)
            }

        # -----------------------------------------------------
        # COMPARE
        # -----------------------------------------------------
        if operation == "compare":
            if group_by:
                grouped = (
                    df.groupby(group_by, dropna=False)
                    .size()
                    .reset_index(name="Count")
                    .sort_values(
                        "Count",
                        ascending=not descending
                    )
                    .reset_index(drop=True)
                )

                return {
                    "type": "comparison",
                    "operation": "compare",
                    "group_by": group_by,
                    "data": grouped
                }

            return {
                "type": "comparison",
                "operation": "compare",
                "data": []
            }

        # -----------------------------------------------------
        # MONTHLY
        # -----------------------------------------------------
        if operation == "monthly":
            if "Order_Date" not in df.columns:
                raise ValueError(
                    "MONTHLY requires Order_Date."
                )

            aggregation = (
                query.get("aggregation", "count")
                if query
                else "count"
            )

            date_series = pd.to_datetime(
                df["Order_Date"],
                errors="coerce"
            )

            temp = df.copy()
            temp["_Month"] = date_series.dt.to_period("M").astype(str)

            # Critical fix:
            # monthly orders = COUNT(Order_ID), never SUM(Order_ID).
            if (
                aggregation == "count"
                or column is None
                or column == "Order_ID"
            ):
                result = (
                    temp.groupby("_Month")
                    .size()
                    .reset_index(name="Total")
                )

            else:
                temp["_metric"] = pd.to_numeric(
                    temp[column],
                    errors="coerce"
                )

                result = (
                    temp.groupby("_Month")["_metric"]
                    .sum()
                    .reset_index(name="Total")
                )

            return {
                "type": "table",
                "operation": "monthly",
                "date_column": "Order_Date",
                "value_column": column,
                "data": result
            }

        raise ValueError(
            f"Operation '{operation}' is not implemented."
        )
