import re


class NaturalLanguageQueryPlanner:
    """
    Free, rule-based natural-language planner for SupplyScope.

    It converts natural-language questions into structured query plans.
    No API, LLM, or SQL is required.
    """

    def __init__(self, data=None):
        self.data = data

        self.dataset_keywords = {
            "orders": ["order", "orders", "sales order", "sales orders"],
            "products": ["product", "products", "item", "items", "sku", "skus"],
            "suppliers": ["supplier", "suppliers", "vendor", "vendors"],
            "inventory": ["inventory", "stock", "stocks"],
            "shipments": ["shipment", "shipments", "shipping", "delivery", "deliveries"],
            "warehouses": [
                "warehouse", "warehouses",
                "distribution center", "distribution centers",
                "distribution centre", "distribution centres"
            ],
            "regions": ["region", "regions", "area", "areas", "zone", "zones"],
            "demand_forecast": [
                "forecast", "forecasting", "demand forecast", "demand"
            ],
        }

        self.column_aliases = {
            "Revenue": [
                "revenue", "sales", "sales value", "sales amount",
                "turnover", "income", "revenue generated", "sales generated"
            ],
            "Quantity": [
                "quantity", "quantities", "units", "unit",
                "items sold", "units sold", "volume"
            ],
            "Order_ID": [
                "order id", "order_id", "order number", "order no"
            ],
            "Order_Date": [
                "order date", "order_date", "date ordered",
                "date of order", "when ordered"
            ],
            "Product_ID": [
                "product id", "product_id", "product number", "sku id"
            ],
            "Product_Name": [
                "product name", "item name", "sku name"
            ],
            "Supplier_ID": [
                "supplier id", "supplier_id", "vendor id", "vendor number"
            ],
            "Supplier_Name": [
                "supplier name", "vendor name"
            ],
            "Supplier_Type": [
                "supplier type", "vendor type"
            ],
            "Warehouse_ID": [
                "warehouse id", "warehouse_id", "warehouse number"
            ],
            "Warehouse_Name": [
                "warehouse name", "distribution center", "distribution centre"
            ],
            "Region_ID": ["region id", "region_id"],
            "Region_Name": ["region name"],
            "Fulfillment_Status": [
                "fulfillment status", "order status", "fulfilment status"
            ],
        }

        self.group_aliases = {
            "region": "Region_Name",
            "regions": "Region_Name",
            "area": "Region_Name",
            "areas": "Region_Name",
            "zone": "Region_Name",
            "zones": "Region_Name",

            "product": "Product_Name",
            "products": "Product_Name",
            "item": "Product_Name",
            "items": "Product_Name",
            "sku": "Product_Name",

            "supplier": "Supplier_Name",
            "suppliers": "Supplier_Name",
            "vendor": "Supplier_Name",
            "vendors": "Supplier_Name",

            "warehouse": "Warehouse_Name",
            "warehouses": "Warehouse_Name",
            "distribution center": "Warehouse_Name",
            "distribution centers": "Warehouse_Name",
            "distribution centre": "Warehouse_Name",
            "distribution centres": "Warehouse_Name",

            "status": "Fulfillment_Status",
            "fulfillment status": "Fulfillment_Status",
            "fulfilment status": "Fulfillment_Status",
            "order status": "Fulfillment_Status",

            "supplier type": "Supplier_Type",
            "category": "Category",
        }

        # Metrics that are physically stored in Orders.
        self.metric_dataset = {
            "Revenue": "orders",
            "Quantity": "orders",
            "Order_ID": "orders",
            "Order_Date": "orders",
        }

    # ---------------------------------------------------------
    # NORMALIZATION
    # ---------------------------------------------------------

    def normalize(self, question):
        return re.sub(r"\s+", " ", str(question).strip().lower())

    # ---------------------------------------------------------
    # DATASET DETECTION
    # ---------------------------------------------------------

    def detect_dataset(self, question):
        q = self.normalize(question)

        # Metrics such as revenue and quantity are order facts.
        if self.detect_metric_column(q) in {"Revenue", "Quantity"}:
            return "orders"

        # Explicit order wording wins for order questions.
        if re.search(r"\borders?\b|\bsales orders?\b", q):
            return "orders"

        # Explicit dataset/entity wording.
        priority = [
            "shipments",
            "inventory",
            "demand_forecast",
            "warehouses",
            "suppliers",
            "products",
            "regions",
        ]

        for dataset in priority:
            for keyword in self.dataset_keywords[dataset]:
                if keyword in q:
                    return dataset

        return "orders"

    # ---------------------------------------------------------
    # METRIC / COLUMN DETECTION
    # ---------------------------------------------------------

    def detect_metric_column(self, question):
        q = self.normalize(question)

        # Revenue before generic sales/order words.
        revenue_terms = self.column_aliases["Revenue"]
        quantity_terms = self.column_aliases["Quantity"]

        if any(re.search(rf"\b{re.escape(term)}\b", q)
               for term in revenue_terms):
            return "Revenue"

        if any(re.search(rf"\b{re.escape(term)}\b", q)
               for term in quantity_terms):
            return "Quantity"

        return None

    def detect_column(self, question):
        q = self.normalize(question)

        # Metrics have priority.
        metric = self.detect_metric_column(q)
        if metric:
            return metric

        # Do not interpret plain "order" as Order_ID.
        # Only explicit ID/number wording means Order_ID.
        if re.search(
            r"\b(order id|order_id|order number|order no)\b",
            q
        ):
            return "Order_ID"

        # Explicit date wording.
        if "order date" in q or "date ordered" in q or "date of order" in q:
            return "Order_Date"

        # Other explicit columns.
        aliases = []
        for column, values in self.column_aliases.items():
            if column in {"Revenue", "Quantity", "Order_ID", "Order_Date"}:
                continue
            for value in values:
                aliases.append((len(value), value, column))

        for _, alias, column in sorted(aliases, reverse=True):
            if re.search(rf"\b{re.escape(alias)}\b", q):
                return column

        return None

    # ---------------------------------------------------------
    # OPERATION DETECTION
    # ---------------------------------------------------------

    def detect_operation(self, question):
        q = self.normalize(question)

        if any(word in q for word in [
            "monthly", "month by month", "monthly trend",
            "monthly revenue", "monthly orders", "monthly sales"
        ]):
            return "monthly"

        if any(word in q for word in [
            "compare", "comparison", "versus", " vs ", "against"
        ]):
            return "compare"

        # Numbered rankings must be checked before scalar max/min.
        numbered_rank = re.search(
            r"\b(?:top|bottom|first|last|highest|lowest|largest|smallest|best|worst)\s+\d+\b",
            q
        )
        if numbered_rank:
            if re.search(r"\b(?:bottom|last|lowest|smallest|worst)\s+\d+\b", q):
                return "bottom_n"
            return "top_n"

        # Scalar maximum/minimum requests without a requested result count.
        if re.search(r"\b(maximum|max|highest|largest|greatest)\b", q):
            return "max"

        if re.search(r"\b(minimum|min|lowest|smallest|least)\b", q):
            return "min"

        # Ranking requests without an explicit count.
        if re.search(r"\b(top|highest|largest|best|most)\b", q):
            return "top_n"

        if re.search(r"\b(bottom|lowest|smallest|least|worst)\b", q):
            return "bottom_n"

        if any(term in q for term in [
            "percentage", "percent", "%", "rate", "ratio", "share"
        ]):
            return "percentage"

        if any(term in q for term in ["average", "avg", "mean"]):
            return "average"

        if any(term in q for term in [
            "total revenue", "total sales", "revenue generated",
            "sales generated", "sum of revenue", "sum revenue",
            "total quantity", "total units", "total items"
        ]):
            return "sum"

        if any(term in q for term in [
            "how many", "number of", "count", "how much",
            "total orders", "number"
        ]):
            return "count"

        if re.search(r"\bby\b|\bper\b|\beach\b", q):
            return "group_by"

        return "count"

    # ---------------------------------------------------------
    # GROUP DETECTION
    # ---------------------------------------------------------

    def detect_group_by(self, question):
        q = self.normalize(question)

        # Prefer longer aliases first.
        aliases = sorted(
            self.group_aliases.items(),
            key=lambda x: len(x[0]),
            reverse=True
        )

        for alias, column in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", q):
                return column

        return None

    # ---------------------------------------------------------
    # FILTERS
    # ---------------------------------------------------------

    def detect_region_filter(self, question):
        q = self.normalize(question)

        for region in ["north", "south", "east", "west", "central"]:
            if re.search(rf"\b{region}\b", q):
                return {
                    "column": "Region_Name",
                    "operator": "equals",
                    "value": region.title()
                }

        return None

    def detect_fulfillment_filter(self, question):
        q = self.normalize(question)

        # Unfulfilled must be checked before fulfilled because the word
        # "unfulfilled" contains "fulfilled".
        if any(term in q for term in [
            "unfulfilled", "not fulfilled", "non fulfilled"
        ]):
            return {
                "column": "Fulfillment_Status",
                "operator": "not_equals",
                "value": "Fulfilled"
            }

        # Delayed orders
        if any(term in q for term in ["delayed", "delay"]):
            return {
                "column": "Fulfillment_Status",
                "operator": "equals",
                "value": "Delayed"
            }

        # Fulfilled orders
        if "fulfilled" in q or "fulfilling" in q:
            return {
                "column": "Fulfillment_Status",
                "operator": "equals",
                "value": "Fulfilled"
            }

        # Pending orders
        if "pending" in q:
            return {
                "column": "Fulfillment_Status",
                "operator": "equals",
                "value": "Pending"
            }

        return None

    def detect_limit(self, question):
        q = self.normalize(question)

        match = re.search(
            r"\b(?:top|bottom|first|last|highest|lowest|largest|smallest|best|worst)\s+(\d+)\b",
            q
        )

        return int(match.group(1)) if match else None

    def detect_sort_direction(self, question):
        q = self.normalize(question)

        if re.search(
            r"\b(bottom|lowest|smallest|least|ascending)\b",
            q
        ):
            return False

        return True

    def detect_numeric_filters(self, question):
        q = self.normalize(question)
        filters = []

        metric_map = {
            "Revenue": [
                "revenue", "sales", "sales value",
                "sales amount", "turnover"
            ],
            "Quantity": [
                "quantity", "units", "items", "volume"
            ],
        }

        operator_patterns = [
            ("greater_than", r"(?:greater than|more than|above|over)\s*([\d,.]+)"),
            ("less_than", r"(?:less than|below|under)\s*([\d,.]+)"),
            ("greater_equal", r"(?:at least|minimum of)\s*([\d,.]+)"),
            ("less_equal", r"(?:at most|maximum of)\s*([\d,.]+)"),
        ]

        for column, terms in metric_map.items():
            for term in terms:
                for operator, pattern in operator_patterns:
                    if re.search(rf"\b{re.escape(term)}\b", q):
                        match = re.search(pattern, q)
                        if match:
                            value = float(match.group(1).replace(",", ""))
                            filters.append({
                                "column": column,
                                "operator": operator,
                                "value": value
                            })
                            break

        return filters

    def detect_entity_filters(self, question):
        if self.data is None:
            return []

        q = self.normalize(question)
        filters = []

        datasets = self.data.get_datasets()

        lookup_columns = {
            "products": [
                "Product_Name",
                "Category",
                "Demand_Type",
            ],
            "suppliers": [
                "Supplier_Name",
                "Country",
                "Supplier_Type",
            ],
            "warehouses": [
                "Warehouse_Name",
                "Warehouse_Type",
            ],
        }

        # Region filters are handled separately by detect_region_filter().
        # Do not detect the warehouse "Region" column here, because that
        # can add a second, conflicting filter to order-level questions.
        for dataset_name, columns in lookup_columns.items():
            df = datasets.get(dataset_name)

            if df is None:
                continue

            for column in columns:
                if column not in df.columns:
                    continue

                values = (
                    df[column]
                    .dropna()
                    .astype(str)
                    .drop_duplicates()
                    .tolist()
                )

                for value in sorted(
                    values,
                    key=len,
                    reverse=True,
                ):
                    if re.search(
                        rf"(?<!\\w){re.escape(value.lower())}(?!\\w)",
                        q,
                    ):
                        filters.append({
                            "column": column,
                            "operator": "equals",
                            "value": value,
                        })
                        break

        return filters

    def detect_order_id(self, question):
        if self.data is None:
            return None

        q = self.normalize(question)
        orders = self.data.get_datasets().get("orders")

        if orders is None or "Order_ID" not in orders.columns:
            return None

        # Exact O000000-style IDs.
        match = re.search(r"\bo\d{6}\b", q)
        if not match:
            return None

        requested = match.group(0).upper()

        for value in orders["Order_ID"].astype(str):
            if value.upper() == requested:
                return value

        return None

    # ---------------------------------------------------------
    # QUERY BUILDING
    # ---------------------------------------------------------

    def build_query(
        self,
        dataset,
        operation,
        column=None,
        filters=None,
        group_by=None,
        limit=None,
        descending=True
    ):
        filters = filters or []

        query = {
            "dataset": dataset,
            "operation": operation,
            "column": column,
            "filters": filters,
            "group_by": group_by,
            "sort_by": None,
            "descending": descending,
            "limit": limit,
        }

        # Grouped metric questions.
        if group_by and operation in {"count", "top_n", "bottom_n"}:
            query["operation"] = "group_by"

            # A grouped count does not need a source column.
            if operation == "count":
                query["column"] = None

            if operation in {"top_n", "bottom_n"}:
                query["column"] = column or "Revenue"

        # Grouped questions with an explicit metric.
        if group_by and operation in {
            "sum", "average", "min", "max"
        }:
            query["operation"] = "group_by"

        if query["operation"] == "group_by":
            query["sort_by"] = (
                "Total" if query["column"] else "Count"
            )

        # Monthly aggregation.
        if operation == "monthly":
            query["group_by"] = None

            if column in {"Revenue", "Quantity"}:
                query["aggregation"] = "sum"
            else:
                query["column"] = None
                query["aggregation"] = "count"

        return query

    # ---------------------------------------------------------
    # MAIN PLANNER
    # ---------------------------------------------------------

    def plan(self, question):
        q = self.normalize(question)

        operation = self.detect_operation(q)
        metric = self.detect_metric_column(q)
        column = metric or self.detect_column(q)
        group_by = self.detect_group_by(q)
        limit = self.detect_limit(q)
        descending = self.detect_sort_direction(q)

        # Revenue/quantity questions must be evaluated from Orders.
        dataset = self.detect_dataset(q)

        if metric in {"Revenue", "Quantity"}:
            dataset = "orders"

        # Grouped order questions are also order facts.
        if group_by and any(
            term in q for term in [
                "orders", "order", "sales"
            ]
        ):
            dataset = "orders"

        # Revenue by entity is always based on order facts.
        if metric == "Revenue":
            dataset = "orders"

        filters = []

        region_filter = self.detect_region_filter(q)
        if region_filter:
            filters.append(region_filter)

        fulfillment_filter = self.detect_fulfillment_filter(q)
        if fulfillment_filter:
            filters.append(fulfillment_filter)

        filters.extend(self.detect_numeric_filters(q))
        filters.extend(self.detect_entity_filters(q))

        order_id = self.detect_order_id(q)
        if order_id:
            filters.append({
                "column": "Order_ID",
                "operator": "equals",
                "value": order_id
            })

        # Do not allow duplicate identical filters.
        unique_filters = []
        seen = set()

        for condition in filters:
            key = (
                condition["column"],
                condition["operator"],
                str(condition["value"])
            )
            if key not in seen:
                seen.add(key)
                unique_filters.append(condition)

        filters = unique_filters

        # Plain grouped order question:
        # "show orders by supplier"
        if group_by and operation == "count":
            column = None
            dataset = "orders"

        # Top/bottom grouped entity question.
        if operation in {"top_n", "bottom_n"} and group_by:
            dataset = "orders"
            if column not in {"Revenue", "Quantity"}:
                column = "Revenue"

        # Monthly orders must count rows, not sum Order_ID strings.
        if operation == "monthly":
            dataset = "orders"

            if metric in {"Revenue", "Quantity"}:
                column = metric
            else:
                column = None

        # A scalar count should not carry a dimension column.
        if operation == "count":
            column = None

        # Maximum/minimum needs a numeric metric.
        if operation in {"max", "min"} and column is None:
            column = "Revenue"

        # Percentage defaults to order count.
        if operation == "percentage" and column is None:
            dataset = "orders"

        query = self.build_query(
            dataset=dataset,
            operation=operation,
            column=column,
            filters=filters,
            group_by=group_by,
            limit=limit,
            descending=descending
        )

        return {
            "question": question,
            "query": query
        }


if __name__ == "__main__":
    planner = NaturalLanguageQueryPlanner()

    examples = [
        "How many orders are there?",
        "Show revenue by product",
        "Show orders by supplier",
        "Show revenue by supplier",
        "Show orders by warehouse",
        "Show revenue by warehouse",
        "Show orders by fulfillment status",
        "What are the top 5 products by revenue?",
        "What are the bottom 5 products by revenue?",
        "Show monthly revenue",
        "Show monthly orders",
        "What is the highest revenue?",
        "What is the lowest revenue?",
    ]

    for question in examples:
        print(question)
        print(planner.plan(question))
        print("-" * 70)
