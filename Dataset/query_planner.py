import json


class QueryPlanner:

    def __init__(self):

        # =====================================================
        # SUPPORTED OPERATIONS
        # =====================================================

        self.supported_operations = {

            "count",
            "sum",
            "average",
            "min",
            "max",
            "group_by",
            "top_n",
            "bottom_n",
            "percentage",
            "compare",
            "monthly"
        }

    # =========================================================
    # CREATE BASIC QUERY
    # =========================================================

    def create_query(
        self,
        dataset,
        operation,
        column=None,
        filters=None,
        group_by=None,
        sort_by=None,
        descending=True,
        limit=None
    ):

        if operation not in self.supported_operations:

            raise ValueError(
                f"Unsupported operation: {operation}"
            )

        query = {

            "dataset": dataset,

            "operation": operation,

            "column": column,

            "filters": filters or [],

            "group_by": group_by,

            "sort_by": sort_by,

            "descending": descending,

            "limit": limit
        }

        return query

    # =========================================================
    # ADD FILTER
    # =========================================================

    def add_filter(
        self,
        query,
        column,
        operator,
        value
    ):

        query["filters"].append({

            "column": column,

            "operator": operator,

            "value": value
        })

        return query

    # =========================================================
    # ADD MULTIPLE FILTERS
    # =========================================================

    def add_filters(
        self,
        query,
        filters
    ):

        for condition in filters:

            self.add_filter(
                query,
                condition["column"],
                condition["operator"],
                condition["value"]
            )

        return query

    # =========================================================
    # SET GROUP BY
    # =========================================================

    def set_group_by(
        self,
        query,
        column
    ):

        query["group_by"] = column

        return query

    # =========================================================
    # SET SORT
    # =========================================================

    def set_sort(
        self,
        query,
        column,
        descending=True
    ):

        query["sort_by"] = column

        query["descending"] = descending

        return query

    # =========================================================
    # SET LIMIT
    # =========================================================

    def set_limit(
        self,
        query,
        limit
    ):

        query["limit"] = limit

        return query

    # =========================================================
    # VALIDATE QUERY
    # =========================================================

    def validate(
        self,
        query
    ):

        required_fields = [

            "dataset",

            "operation"
        ]

        for field in required_fields:

            if field not in query:

                return False, (
                    f"Missing required field: {field}"
                )

        if query["operation"] not in self.supported_operations:

            return False, (
                f"Unsupported operation: "
                f"{query['operation']}"
            )

        if not isinstance(
            query.get("filters", []),
            list
        ):

            return False, (
                "Filters must be a list."
            )

        for condition in query.get(
            "filters",
            []
        ):

            required_filter_fields = [

                "column",

                "operator",

                "value"
            ]

            for field in required_filter_fields:

                if field not in condition:

                    return False, (
                        f"Filter missing field: "
                        f"{field}"
                    )

        return True, "Query is valid."

    # =========================================================
    # CONVERT QUERY TO JSON
    # =========================================================

    def to_json(
        self,
        query
    ):

        return json.dumps(
            query,
            indent=4
        )

    # =========================================================
    # CREATE HUMAN-READABLE DESCRIPTION
    # =========================================================

    def describe(
        self,
        query
    ):

        description = []

        description.append(
            f"Dataset: {query['dataset']}"
        )

        description.append(
            f"Operation: {query['operation']}"
        )

        if query.get("column"):

            description.append(
                f"Column: {query['column']}"
            )

        filters = query.get(
            "filters",
            []
        )

        if filters:

            description.append(
                "Filters:"
            )

            for condition in filters:

                description.append(
                    f"  - "
                    f"{condition['column']} "
                    f"{condition['operator']} "
                    f"{condition['value']}"
                )

        if query.get("group_by"):

            description.append(
                f"Group By: "
                f"{query['group_by']}"
            )

        if query.get("sort_by"):

            direction = (
                "descending"
                if query.get("descending", True)
                else "ascending"
            )

            description.append(
                f"Sort: "
                f"{query['sort_by']} "
                f"({direction})"
            )

        if query.get("limit"):

            description.append(
                f"Limit: {query['limit']}"
            )

        return "\n".join(
            description
        )


# =============================================================
# TEST QUERY PLANNER
# =============================================================

if __name__ == "__main__":

    planner = QueryPlanner()

    # =========================================================
    # TEST 1
    # TOTAL ORDERS
    # =========================================================

    query1 = planner.create_query(
        dataset="orders",
        operation="count"
    )

    print("\n")
    print("=" * 70)
    print("TEST 1: TOTAL ORDERS")
    print("=" * 70)

    print(
        planner.to_json(query1)
    )

    print(
        "\n" +
        planner.describe(query1)
    )

    # =========================================================
    # TEST 2
    # FULFILLED ORDERS
    # =========================================================

    query2 = planner.create_query(
        dataset="orders",
        operation="count"
    )

    planner.add_filter(
        query2,
        column="Fulfillment_Status",
        operator="equals",
        value="Fulfilled"
    )

    print("\n")
    print("=" * 70)
    print("TEST 2: FULFILLED ORDERS")
    print("=" * 70)

    print(
        planner.to_json(query2)
    )

    print(
        "\n" +
        planner.describe(query2)
    )

    # =========================================================
    # TEST 3
    # MULTIPLE FILTERS
    # =========================================================

    query3 = planner.create_query(
        dataset="orders",
        operation="count"
    )

    planner.add_filters(
        query3,
        [

            {
                "column":
                    "Fulfillment_Status",

                "operator":
                    "equals",

                "value":
                    "Fulfilled"
            },

            {
                "column":
                    "Region_Name",

                "operator":
                    "equals",

                "value":
                    "East"
            }
        ]
    )

    print("\n")
    print("=" * 70)
    print("TEST 3: MULTIPLE FILTERS")
    print("=" * 70)

    print(
        planner.to_json(query3)
    )

    print(
        "\n" +
        planner.describe(query3)
    )

    # =========================================================
    # TEST 4
    # GROUP BY
    # =========================================================

    query4 = planner.create_query(
        dataset="orders",
        operation="group_by",
        column="Revenue"
    )

    planner.set_group_by(
        query4,
        "Product_ID"
    )

    planner.set_sort(
        query4,
        "Revenue",
        descending=True
    )

    planner.set_limit(
        query4,
        10
    )

    print("\n")
    print("=" * 70)
    print("TEST 4: TOP PRODUCTS")
    print("=" * 70)

    print(
        planner.to_json(query4)
    )

    print(
        "\n" +
        planner.describe(query4)
    )

    # =========================================================
    # VALIDATION
    # =========================================================

    print("\n")
    print("=" * 70)
    print("VALIDATION")
    print("=" * 70)

    for number, query in enumerate(
        [
            query1,
            query2,
            query3,
            query4
        ],
        start=1
    ):

        valid, message = planner.validate(
            query
        )

        print(
            f"Query {number}: "
            f"{'✓' if valid else '✗'} "
            f"{message}"
        )
