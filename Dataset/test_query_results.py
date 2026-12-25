"""Check share-of-total percentages and filters that compare two columns.

Run from the project folder: python -m Dataset.test_query_results
"""

from .data_manager import SupplyScopeData
from .multi_dataset_executor import MultiDatasetExecutor
from .relationship_engine import SupplyScopeRelationships


def build_plan(calculation, extra_metrics=()):
    return {
        "datasets": ["Orders", "Regions"],
        "joins": [{
            "left_dataset": "Orders", "right_dataset": "Regions",
            "left_key": "Region_ID", "right_key": "Region_ID",
        }],
        "group_by": ["Region_Name"],
        "metrics": [
            {"column": "Revenue", "aggregation": "sum", "name": "Total Revenue"},
            *extra_metrics,
        ],
        "calculations": [{"name": "Share", "numerator": "Total Revenue", **calculation}],
        "sort_by": "Total Revenue", "sort_order": "desc", "limit": 1,
    }


def main():
    data = SupplyScopeData()
    data.load_all()
    data.clean_all()
    executor = MultiDatasetExecutor(data, SupplyScopeRelationships(data))

    orders = data.orders
    by_region = orders.groupby("Region_ID")["Revenue"].sum()
    expected = by_region.max() / by_region.sum() * 100

    overall = {"column": "Revenue", "aggregation": "sum", "name": "Overall Revenue"}
    cases = {
        "percentage of total": build_plan({"type": "percentage_of_total"}),
        "metric divided by itself": build_plan({"type": "percentage", "denominator": "Total Revenue"}),
        "same metric, two names": build_plan({"type": "percentage", "denominator": "Overall Revenue"}, [overall]),
    }
    for label, plan in cases.items():
        share = float(executor.execute(plan)["data"].iloc[0]["Share"])
        assert abs(share - expected) < 0.01, f"{label}: got {share}, expected {expected}"
        print(f"PASS {label}: {share:.2f}%")

    # An ordinary rate must still be worked out row by row.
    rate_plan = build_plan({"type": "percentage"})
    rate_plan["metrics"] = [
        {"column": "Order_ID", "aggregation": "count", "name": "Total Orders"},
        {"column": "Order_ID", "aggregation": "count_if", "name": "Unfulfilled Orders",
         "condition_column": "Fulfillment_Status", "condition_operator": "in",
         "condition_values": ["Delayed", "Pending"]},
    ]
    rate_plan["calculations"] = [{
        "type": "percentage", "name": "Share",
        "numerator": "Unfulfilled Orders", "denominator": "Total Orders",
    }]
    rate_plan.update(sort_by="Share")
    row = executor.execute(rate_plan)["data"].iloc[0]
    assert abs(row["Share"] - row["Unfulfilled Orders"] / row["Total Orders"] * 100) < 0.01
    print(f"PASS ordinary rate: {row['Share']:.2f}%")

    # Filters can compare one column with another.
    inventory = data.inventory
    below = int((inventory["Stock_Level"] < inventory["Reorder_Point"]).sum())
    result = executor.execute({
        "datasets": ["Inventory"], "operation": "raw_rows",
        "filters": [{"column": "Stock_Level", "operator": "less_than", "value": "Reorder_Point"}],
    })
    assert result["row_count"] == below, f"got {result['row_count']}, expected {below}"
    print(f"PASS column comparison: {below} products below their reorder point")


if __name__ == "__main__":
    main()
