import pandas as pd
from .data_manager import SupplyScopeData


class SupplyScopeAnalytics:

    def __init__(self, data):

        self.data = data
        self.datasets = data.get_datasets()

    # =========================================================
    # GET DATASET
    # =========================================================

    def get_dataset(self, dataset_name):

        dataset_name = dataset_name.lower().strip()

        if dataset_name not in self.datasets:
            raise ValueError(
                f"Unknown dataset: {dataset_name}"
            )

        return self.datasets[dataset_name].copy()

    # =========================================================
    # SHOW AVAILABLE DATASETS
    # =========================================================

    def available_datasets(self):

        return list(self.datasets.keys())

    # =========================================================
    # APPLY FILTERS
    # =========================================================

    def filter_data(
        self,
        dataset_name,
        filters=None
    ):

        df = self.get_dataset(dataset_name)

        if not filters:
            return df

        for condition in filters:

            column = condition["column"]
            operator = condition["operator"]
            value = condition["value"]

            if column not in df.columns:

                raise ValueError(
                    f"Column '{column}' not found in "
                    f"dataset '{dataset_name}'"
                )

            if operator == "equals":

                df = df[
                    df[column].astype(str).str.lower()
                    == str(value).lower()
                ]

            elif operator == "not_equals":

                df = df[
                    df[column].astype(str).str.lower()
                    != str(value).lower()
                ]

            elif operator == "contains":

                df = df[
                    df[column]
                    .astype(str)
                    .str.contains(
                        str(value),
                        case=False,
                        na=False
                    )
                ]

            elif operator == "greater_than":

                df = df[df[column] > value]

            elif operator == "less_than":

                df = df[df[column] < value]

            elif operator == "greater_equal":

                df = df[df[column] >= value]

            elif operator == "less_equal":

                df = df[df[column] <= value]

            elif operator == "in":

                values = [
                    str(v).lower()
                    for v in value
                ]

                df = df[
                    df[column]
                    .astype(str)
                    .str.lower()
                    .isin(values)
                ]

            else:

                raise ValueError(
                    f"Unsupported operator: {operator}"
                )

        return df

    # =========================================================
    # COUNT
    # =========================================================

    def count(
        self,
        dataset_name,
        column=None,
        filters=None,
        distinct=False
    ):

        df = self.filter_data(
            dataset_name,
            filters
        )

        if column is None:

            return len(df)

        if column not in df.columns:

            raise ValueError(
                f"Column '{column}' not found"
            )

        if distinct:

            return df[column].nunique()

        return df[column].count()

    # =========================================================
    # SUM
    # =========================================================

    def total(
        self,
        dataset_name,
        column,
        filters=None
    ):

        df = self.filter_data(
            dataset_name,
            filters
        )

        if column not in df.columns:

            raise ValueError(
                f"Column '{column}' not found"
            )

        return df[column].sum()

    # =========================================================
    # AVERAGE
    # =========================================================

    def average(
        self,
        dataset_name,
        column,
        filters=None
    ):

        df = self.filter_data(
            dataset_name,
            filters
        )

        if column not in df.columns:

            raise ValueError(
                f"Column '{column}' not found"
            )

        return df[column].mean()

    # =========================================================
    # MINIMUM
    # =========================================================

    def minimum(
        self,
        dataset_name,
        column,
        filters=None
    ):

        df = self.filter_data(
            dataset_name,
            filters
        )

        return df[column].min()

    # =========================================================
    # MAXIMUM
    # =========================================================

    def maximum(
        self,
        dataset_name,
        column,
        filters=None
    ):

        df = self.filter_data(
            dataset_name,
            filters
        )

        return df[column].max()

    # =========================================================
    # GROUP BY
    # =========================================================

    def group_by(
        self,
        dataset_name,
        group_column,
        metric_column=None,
        aggregation="count",
        filters=None
    ):

        df = self.filter_data(
            dataset_name,
            filters
        )

        if group_column not in df.columns:

            raise ValueError(
                f"Group column '{group_column}' "
                f"not found"
            )

        # Count rows in each group

        if aggregation == "count":

            result = (
                df.groupby(group_column)
                .size()
                .reset_index(name="Count")
            )

        # Sum

        elif aggregation == "sum":

            result = (
                df.groupby(group_column)[metric_column]
                .sum()
                .reset_index(name="Total")
            )

        # Average

        elif aggregation == "average":

            result = (
                df.groupby(group_column)[metric_column]
                .mean()
                .reset_index(name="Average")
            )

        # Minimum

        elif aggregation == "min":

            result = (
                df.groupby(group_column)[metric_column]
                .min()
                .reset_index(name="Minimum")
            )

        # Maximum

        elif aggregation == "max":

            result = (
                df.groupby(group_column)[metric_column]
                .max()
                .reset_index(name="Maximum")
            )

        else:

            raise ValueError(
                f"Unsupported aggregation: {aggregation}"
            )

        return result

    # =========================================================
    # SORT
    # =========================================================

    def sort(
        self,
        df,
        column,
        descending=True
    ):

        if column not in df.columns:

            raise ValueError(
                f"Column '{column}' not found"
            )

        return df.sort_values(
            by=column,
            ascending=not descending
        )

    def group_by_month(self, df, date_column, aggregation="count", value_column=None):
        """
        Group data by month using a date column.
        """

        if date_column not in df.columns:
            raise ValueError(
                f"Column '{date_column}' not found in dataframe."
            )

        data = df.copy()

        # Make sure the column is datetime
        data[date_column] = pd.to_datetime(
            data[date_column],
            errors="coerce"
        )

        # Remove invalid dates
        data = data.dropna(subset=[date_column])

        # Create monthly period
        data["_Month"] = data[date_column].dt.to_period("M")

        if aggregation == "count":
            result = (
                data.groupby("_Month")
                .size()
                .reset_index(name="Count")
            )

        elif aggregation == "sum":
            if not value_column:
                raise ValueError(
                    "value_column is required for monthly sum."
                )

            result = (
                data.groupby("_Month")[value_column]
                .sum()
                .reset_index(name="Total")
            )

        elif aggregation == "average":
            if not value_column:
                raise ValueError(
                    "value_column is required for monthly average."
                )

            result = (
                data.groupby("_Month")[value_column]
                .mean()
                .reset_index(name="Average")
            )

        else:
            raise ValueError(
                f"Unsupported monthly aggregation: {aggregation}"
            )

        # Convert Period back to string
        result["_Month"] = result["_Month"].astype(str)

        return result

    # =========================================================
    # TOP N
    # =========================================================

    def top_n(
        self,
        df,
        column,
        n=10,
        descending=True
    ):

        sorted_df = self.sort(
            df,
            column,
            descending
        )

        return sorted_df.head(n)

    # =========================================================
    # PERCENTAGE
    # =========================================================

    def percentage(
        self,
        numerator,
        denominator
    ):

        if denominator is None:
            raise ValueError(
                "Denominator is required "
                "for percentage calculation."
            )

        if denominator == 0:
            return 0.0

        return (
            (numerator / denominator) * 100
        )

    # =========================================================
    # FILTERED PERCENTAGE
    # =========================================================

    def filtered_percentage(
        self,
        dataset_name,
        numerator_filters,
        denominator_filters=None
    ):

        numerator = self.count(
            dataset_name,
            filters=numerator_filters
        )

        if denominator_filters is None:

            denominator = self.count(
                dataset_name
            )

        else:

            denominator = self.count(
                dataset_name,
                filters=denominator_filters
            )

        return self.percentage(
            numerator,
            denominator
        )

    # =========================================================
    # COMPARE TWO FILTERED RESULTS
    # =========================================================

    def compare(
        self,
        dataset_name,
        column,
        value_a,
        value_b,
        metric="count"
    ):

        filter_a = [
            {
                "column": column,
                "operator": "equals",
                "value": value_a
            }
        ]

        filter_b = [
            {
                "column": column,
                "operator": "equals",
                "value": value_b
            }
        ]

        if metric == "count":

            result_a = self.count(
                dataset_name,
                filters=filter_a
            )

            result_b = self.count(
                dataset_name,
                filters=filter_b
            )

        else:

            raise ValueError(
                "Only count comparison is supported currently."
            )

        return {
            str(value_a): result_a,
            str(value_b): result_b,
            "difference": result_a - result_b
        }

    # =========================================================
    # DATAFRAME JOIN
    # =========================================================

    def join(
        self,
        left_dataset,
        right_dataset,
        left_on,
        right_on,
        how="left"
    ):

        left_df = self.get_dataset(
            left_dataset
        )

        right_df = self.get_dataset(
            right_dataset
        )

        return pd.merge(
            left_df,
            right_df,
            left_on=left_on,
            right_on=right_on,
            how=how
        )

    # =========================================================
    # DATASET INFO
    # =========================================================

    def info(self, dataset_name):

        df = self.get_dataset(
            dataset_name
        )

        return {

            "rows": len(df),

            "columns": list(
                df.columns
            ),

            "missing_values": int(
                df.isna()
                .sum()
                .sum()
            ),

            "duplicates": int(
                df.duplicated()
                .sum()
            )
        }


# =============================================================
# TEST THE ANALYTICAL ENGINE
# =============================================================

if __name__ == "__main__":

    # Load SupplyScope data

    data = SupplyScopeData()

    data.load_all()

    data.clean_all()

    # Create analytical engine

    analytics = SupplyScopeAnalytics(data)

    print("\n")
    print("=" * 70)
    print("SUPPLYSCOPE ANALYTICAL ENGINE")
    print("=" * 70)

    # ---------------------------------------------------------
    # TEST 1: TOTAL ORDERS
    # ---------------------------------------------------------

    total_orders = analytics.count(
        "orders"
    )

    print(
        f"\n1. Total Orders: "
        f"{total_orders:,}"
    )

    # ---------------------------------------------------------
    # TEST 2: FULFILLED ORDERS
    # ---------------------------------------------------------

    fulfilled_orders = analytics.count(
        "orders",
        filters=[
            {
                "column": "Fulfillment_Status",
                "operator": "equals",
                "value": "Fulfilled"
            }
        ]
    )

    print(
        f"2. Fulfilled Orders: "
        f"{fulfilled_orders:,}"
    )

    # ---------------------------------------------------------
    # TEST 3: FULFILLMENT RATE
    # ---------------------------------------------------------

    fulfillment_rate = analytics.percentage(
        fulfilled_orders,
        total_orders
    )

    print(
        f"3. Fulfillment Rate: "
        f"{fulfillment_rate:.2f}%"
    )

    # ---------------------------------------------------------
    # TEST 4: TOTAL REVENUE
    # ---------------------------------------------------------

    total_revenue = analytics.total(
        "orders",
        "Revenue"
    )

    print(
        f"4. Total Revenue: "
        f"{total_revenue:,.2f}"
    )

    # ---------------------------------------------------------
    # TEST 5: AVERAGE REVENUE
    # ---------------------------------------------------------

    average_revenue = analytics.average(
        "orders",
        "Revenue"
    )

    print(
        f"5. Average Order Revenue: "
        f"{average_revenue:,.2f}"
    )

    # ---------------------------------------------------------
    # TEST 6: ORDERS BY FULFILLMENT STATUS
    # ---------------------------------------------------------

    status_result = analytics.group_by(
        "orders",
        "Fulfillment_Status",
        aggregation="count"
    )

    print("\n6. Orders by Fulfillment Status:")
    print(status_result.to_string(index=False))

    # ---------------------------------------------------------
    # TEST 7: TOP PRODUCTS BY REVENUE
    # ---------------------------------------------------------

    product_revenue = analytics.group_by(
        "orders",
        "Product_ID",
        metric_column="Revenue",
        aggregation="sum"
    )

    product_revenue = analytics.top_n(
        product_revenue,
        "Total",
        n=10
    )

    print("\n7. Top 10 Products by Revenue:")
    print(product_revenue.to_string(index=False))

    # ---------------------------------------------------------
    # TEST 8: ORDER DATASET INFO
    # ---------------------------------------------------------

    order_info = analytics.info(
        "orders"
    )

    print("\n8. Orders Dataset Info:")
    print(order_info)

        # =========================================================
    # TEST 8
    # FULFILLED ORDER PERCENTAGE
    # =========================================================

    query8 = {

        "dataset": "orders",

        "operation": "percentage",

        "column": None,

        "filters": [

            {
                "column":
                    "Fulfillment_Status",

                "operator":
                    "equals",

                "value":
                    "Fulfilled"
            }
        ]
    }

    

    print("\nMONTHLY ORDER COUNT")

