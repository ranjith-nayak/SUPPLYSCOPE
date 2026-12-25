from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from google import genai


class AnalysisPlan(BaseModel):

    # Datasets required for the analysis
    datasets: List[str] = Field(default_factory=list)

    # Relationships between datasets
    joins: List[Dict[str, Any]] = Field(default_factory=list)

    # Filters
    filters: List[Dict[str, Any]] = Field(default_factory=list)

    # Grouping dimensions
    group_by: List[str] = Field(default_factory=list)

    # Metrics to calculate
    metrics: List[Dict[str, Any]] = Field(default_factory=list)

    # Optional calculations / derived metrics
    calculations: List[Dict[str, Any]] = Field(default_factory=list)

    # Sorting
    sort_by: Optional[str] = None
    sort_order: Optional[str] = "desc"

    # Number of rows
    limit: Optional[int] = None

    # What kind of analysis is required
    operation: str = "group_by"

    # Optional raw-record output controls
    columns: Optional[List[str]] = None
    result_mode: Optional[str] = None
    return_rows: bool = False


class GeminiPlanner:

    def __init__(self):
        self.client = genai.Client()

    def create_plan(self, question: str, schema: str):

        prompt = f"""
You are SUPPLYSCOPE's analytical query planner.

Your job is to convert a user's natural-language supply-chain
question into a structured JSON analysis plan.

The actual data exists in local CSV files.

Python/Pandas will perform ALL calculations.

You only create the analytical plan.

AVAILABLE DATA SCHEMA:
{schema}

USER QUESTION:
{question}


==================================================
AVAILABLE OPERATIONS
==================================================

count
sum
average
min
max
group_by
top_n
bottom_n
percentage
compare
monthly
raw_rows


==================================================
RAW ROWS AND DERIVED FIELDS (CRITICAL)
==================================================

A. If the user asks to show/list/display/return actual records, individual rows,
   examples, or the first/last N orders/shipments/products, use operation="raw_rows".
   Do NOT aggregate these requests. Set datasets to the relevant dataset(s),
   filters to the requested filters, group_by=[], metrics=[], calculations=[],
   and limit to the requested number. For "first N" without a sort request, keep
   source order and do not invent a sort column. Use columns only when the user
   requests specific fields.

B. For "show me the first 10 orders", return a plan equivalent to:
   {{
    "datasets": ["Orders"],
    "joins": [],
    "filters": [],
    "group_by": [],
    "metrics": [],
    "calculations": [],
    "sort_by": null,
    "sort_order": "asc",
    "limit": 10,
    "operation": "raw_rows"
}}

C. Inventory below reorder point means Stock_Level < Reorder_Point.
   The executor can provide a derived boolean column named Below_Reorder_Point.
   For a count, use Inventory and count matching rows, not Inventory_Status text.

D. Average transit time means the average of (Delivery_Date - Ship_Date),
   in days, from Shipments, using Transit_Time_Days. Exclude invalid/missing dates.

E. Count rows with column="*" or column="rows" when the user asks for a total
   number of records. For conditional counts, use aggregation="count_if" and
   include condition_column, condition_operator, and condition_values.

F. Warehouse unfulfilled-order rate must use Orders as the fact table joined to
   Warehouses on Warehouse_ID. Keep all order statuses in the input. Calculate
   total orders with count and unfulfilled orders with count_if where
   Fulfillment_Status IN ["Delayed", "Pending"], then calculate percentage.
   Never filter the full input to only delayed/pending when calculating a rate.

==================================================
RULES
==================================================

1. Return ONLY valid JSON.

2. Do NOT return explanations.

3. Never invent dataset names.

4. Never invent column names.

5. Use only columns present in the supplied schema.

6. If the question requires multiple datasets,
   include every required dataset in "datasets".

7. If datasets need to be connected,
   describe the relationship in "joins".

8. Orders is the main fact table for:
   - order count
   - quantity
   - revenue
   - fulfillment

   8(a). IMPORTANT:
    Orders.Fulfillment_Status has ONLY these values:

    - Fulfilled
    - Delayed
    - Pending

    There is NO "Unfulfilled" value.

    When the user says:
    "unfulfilled orders"

    interpret this as orders where:
    Fulfillment_Status is either:
    - Delayed
    - Pending

9. Suppliers contains:
   - Supplier_Name
   - Reliability_Score
   - Lead_Time_Days
   - Supplier_Type

10. Products contains:
    - Product_Name
    - Category
    - Unit_Cost
    - Unit_Price
    - Demand_Type

11. Warehouses contains:
    - Warehouse_Name
    - Region
    - Capacity
    - Utilization
    - Warehouse_Type

12. Regions contains:
    - Region_Name

13. Inventory contains:
    - Stock_Level
    - Reorder_Point
    - Inventory_Status

14. Shipments contains:
    - Transport_Mode
    - Shipping_Cost
    - Ship_Date
    - Delivery_Date
    - Delivery_Status, Transit_Time_Days

15. Demand_Forecast contains:
    - Actual_Demand
    - Forecast_Demand
    - Forecast_Accuracy
    - Safety_Stock
    - Stock_Gap
    - Demand_Priority

16. Revenue must normally use:
    aggregation = "sum"

17. Order counts must use:
    aggregation = "count"

18. Do not calculate numbers yourself.

19. If the user asks for highest/best/top:
    sort_order = "desc"

20. If the user asks for lowest/worst/bottom:
    sort_order = "asc"

21. Use "limit": 1 for "highest" or "lowest".
    Use "limit": 5 or 10 when the user explicitly asks
    for several results.

22. Metrics must use this format:

    {{
        "column": "Revenue",
        "aggregation": "sum",
        "name": "Total Revenue"
    }}

23. For order count:

    {{
        "column": "Order_ID",
        "aggregation": "count",
        "name": "Order Count"
    }}

24. Filters must use this format:

    {{
        "column": "Fulfillment_Status",
        "operator": "in",
        "value": ["Delayed", "Pending"]
    }}

    Never filter Fulfillment_Status using the literal value
    "Unfulfilled"; that value does not exist in the data.

25. Joins must use this format:

    {{
        "left_dataset": "Orders",
        "right_dataset": "Suppliers",
        "left_key": "Supplier_ID",
        "right_key": "Supplier_ID"
    }}

26. group_by must contain actual columns.

27. If the user asks a question requiring a comparison
    between multiple metrics, include all required metrics.

28. If the question asks "how does X compare with Y",
    include both X and Y as metrics.

29. Keep the plan minimal.
    Do not add unnecessary datasets, joins, metrics or filters.

30. IMPORTANT FILTER RULE:

    When multiple possible values are alternatives for the
    SAME column, use ONE "in" filter.

    Example:

    WRONG:
    Two separate equals filters on Fulfillment_Status
    would incorrectly mean:
    Fulfillment_Status = Delayed AND Fulfillment_Status = Pending

    CORRECT:
    Use one "in" filter with:
    operator = "in"
    value = ["Delayed", "Pending"]

    Multiple filters on the same column are otherwise treated
    as AND conditions.

31. When the user says "unfulfilled", "not fulfilled",
    or "outstanding orders", and Fulfillment_Status contains:

    Fulfilled
    Delayed
    Pending

    interpret unfulfilled as:

    Fulfillment_Status IN ["Delayed", "Pending"]


31(a). CRITICAL DISTINCTION: COUNTS VS RATES

- If the user asks for the NUMBER or COUNT of unfulfilled orders,
  filter Fulfillment_Status IN ["Delayed", "Pending"] and count Order_ID.
- If the user asks for an unfulfilled RATE, PERCENTAGE, or asks which
  region/supplier/warehouse has the highest unfulfilled-order rate,
  DO NOT put Fulfillment_Status in the plan-level filters. That would
  remove fulfilled orders from the denominator.
- For a rate analysis, include BOTH metrics:
  1. Total Orders: column Order_ID, aggregation count.
  2. Unfulfilled Orders: column Order_ID, aggregation count_if,
     condition_column Fulfillment_Status,
     condition_operator in,
     condition_values ["Delayed", "Pending"].
- Then add a percentage calculation with numerator "Unfulfilled Orders",
  denominator "Total Orders".
- For grouped rates, group by the requested dimension and retain all order
  statuses in the input data. Never calculate a rate using only filtered rows.

Metric format for conditional counts:
{{
  "column": "Order_ID",
  "aggregation": "count_if",
  "name": "Unfulfilled Orders",
  "condition_column": "Fulfillment_Status",
  "condition_operator": "in",
  "condition_values": ["Delayed", "Pending"]
}}

32. DATE FILTERING AND TIME GROUPING:

    A. For a specific month, filter the relevant date column using
       an inclusive start date and an exclusive start date of the
       following month. Example: November 2025 means
       Order_Date >= "2025-11-01" AND Order_Date < "2025-12-01".
       Use "greater_than_or_equal" for the first filter and
       "less_than" for the second filter.

    B. For "monthly revenue", "orders by month", or similar trends,
       do NOT group by the raw date column. Use the time-group token
       "Order_Date__month" in group_by for Orders.Order_Date.
       For Demand_Forecast.Forecast_Month use
       "Forecast_Month__month".

    C. For quarterly analysis, use "__quarter"; for yearly analysis,
       use "__year". Examples: "Order_Date__quarter",
       "Order_Date__year".

    D. For a comparison between named months, use explicit date
       filters that cover the requested periods and group by the
       appropriate month token when a month-by-month result is needed.

    E. Always select the date column that matches the requested
       business event:
       - order trends/revenue: Orders.Order_Date
       - shipping trends: Shipments.Ship_Date or Delivery_Date,
         depending on the wording
       - forecast trends: Demand_Forecast.Forecast_Month

    F. If the year is missing and the data contains multiple years,
       do not silently invent a year. Use the most recent matching
       year only when context makes that interpretation reasonable;
       otherwise ask for clarification.

Calculations:

Use the calculations field when the user asks for a derived metric
that cannot be obtained directly from a single aggregation.

Supported calculation types:

1. percentage

Format:

{{
  "type": "percentage",
  "numerator": "column_or_metric_name",
  "denominator": "column_or_metric_name",
  "name": "result name"
}}

Use this for questions such as:
- What percentage of orders are delayed?
- What is the fulfillment rate?

1(b). percentage_of_total

Format:

{{
  "type": "percentage_of_total",
  "numerator": "metric_name",
  "name": "result name"
}}

Use this when the user asks how much one group contributes to the whole,
its share, or its percentage of the total. Examples:
- What percentage of revenue comes from each region?
- Which region generates the highest revenue, and how much does it contribute?
Group by the dimension and do NOT filter to a single group, because the
total must include every group. Use limit to shorten the final list.

2. ratio

Format:
{{
  "type": "ratio",
  "numerator": "column_or_metric_name",
  "denominator": "column_or_metric_name",
  "name": "result name"
}}

Use this for questions such as:
- What is the revenue per order?
- What is the average quantity per order?

3. difference

Format:
{{
  "type": "difference",
  "first": "column_or_metric_name",
  "second": "column_or_metric_name",
  "name": "result name"
}}

Use this for questions such as:
- What is the difference between actual demand and forecast demand?
- What is the demand gap?

4. sum

Format:
{{
  "type": "sum",
  "first": "column_or_metric_name",
  "second": "column_or_metric_name",
  "name": "result name"
}}

5. multiply

Format:
{{
  "type": "multiply",
  "first": "column_or_metric_name",
  "second": "column_or_metric_name",
  "name": "result name"
}}

Important:
- Only use calculations when necessary.
- Metric names used by calculations must exactly match the "name"
  of the corresponding metric.
- Do not invent columns.
- Calculate derived metrics only from values available in the plan.
- Do not use calculations for simple aggregations.

==================================================
EXAMPLE 1
==================================================

Question:

Which region has the highest revenue?


JSON:

{{
    "datasets": ["Orders", "Regions"],

    "joins": [
        {{
            "left_dataset": "Orders",
            "right_dataset": "Regions",
            "left_key": "Region_ID",
            "right_key": "Region_ID"
        }}
    ],

    "filters": [],

    "group_by": ["Region_Name"],

    "metrics": [
        {{
            "column": "Revenue",
            "aggregation": "sum",
            "name": "Total Revenue"
        }}
    ],

    "calculations": [],

    "sort_by": "Total Revenue",

    "sort_order": "desc",

    "limit": 1,

    "operation": "top_n"
}}


==================================================
EXAMPLE 2
==================================================

Question:

Which suppliers have the most unfulfilled orders?


JSON:

{{
    "datasets": ["Orders", "Suppliers"],

    "joins": [
        {{
            "left_dataset": "Orders",
            "right_dataset": "Suppliers",
            "left_key": "Supplier_ID",
            "right_key": "Supplier_ID"
        }}
    ],

    "filters": [
        {{
            "column": "Fulfillment_Status",
            "operator": "in",
            "value": ["Delayed", "Pending"]
        }}
    ],

    "group_by": ["Supplier_Name"],

    "metrics": [
        {{
            "column": "Order_ID",
            "aggregation": "count",
            "name": "Unfulfilled Orders"
        }}
    ],

    "calculations": [],

    "sort_by": "Unfulfilled Orders",

    "sort_order": "desc",

    "limit": 10,

    "operation": "top_n"
}}


==================================================
EXAMPLE 3
==================================================

Question:

Which suppliers have low reliability, high lead times,
and the most unfulfilled orders?


JSON:

{{
    "datasets": ["Orders", "Suppliers"],

    "joins": [
        {{
            "left_dataset": "Orders",
            "right_dataset": "Suppliers",
            "left_key": "Supplier_ID",
            "right_key": "Supplier_ID"
        }}
    ],

    "filters": [
        {{
            "column": "Fulfillment_Status",
            "operator": "in",
            "value": ["Delayed", "Pending"]
        }}
    ],

    "group_by": ["Supplier_Name"],

    "metrics": [
        {{
            "column": "Order_ID",
            "aggregation": "count",
            "name": "Unfulfilled Orders"
        }},
        {{
            "column": "Reliability_Score",
            "aggregation": "average",
            "name": "Average Reliability"
        }},
        {{
            "column": "Lead_Time_Days",
            "aggregation": "average",
            "name": "Average Lead Time"
        }}
    ],

    "calculations": [],

    "sort_by": "Unfulfilled Orders",

    "sort_order": "desc",

    "limit": 10,

    "operation": "top_n"
}}


==================================================

Now generate the JSON plan for the user's question.
"""

        interaction = self.client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt
        )

        import json
        import re

        # Get Gemini's response
        raw_output = interaction.output_text.strip()

        # Remove Markdown code fences if Gemini includes them
        raw_output = re.sub(
            r"^```(?:json)?\s*",
            "",
            raw_output,
            flags=re.IGNORECASE
        )

        raw_output = re.sub(
            r"\s*```$",
            "",
            raw_output
        ).strip()

        # Parse and validate the JSON
        try:
            plan_data = json.loads(raw_output)
            return AnalysisPlan.model_validate(plan_data)
        except Exception as e:
            raise ValueError(
                f"Could not parse Gemini's analysis plan.\n"
                f"Error: {e}\n"
                f"Gemini output:\n{raw_output}"
            ) from e