from Dataset.data_manager import SupplyScopeData
from Dataset.relationship_engine import SupplyScopeRelationships
from Dataset.multi_dataset_executor import MultiDatasetExecutor


data = SupplyScopeData()

data.load_all()
data.clean_all()

relationships = SupplyScopeRelationships(data)

executor = MultiDatasetExecutor(
    data,
    relationships
)


plan = {
    "datasets": [
        "orders",
        "suppliers"
    ],

    "joins": [
        {
            "left_dataset": "Orders",
            "right_dataset": "Suppliers",
            "left_key": "Supplier_ID",
            "right_key": "Supplier_ID"
        }
    ],

    "filters": [
        {
            "column": "Fulfillment_Status",
            "operator": "in",
            "value": [
                "Delayed",
                "Pending"
            ]
        }
    ],

    "group_by": [
        "Supplier_Name"
    ],

    "metrics": [
        {
            "column": "Order_ID",
            "aggregation": "count",
            "name": "Unfulfilled Orders"
        }
    ],

    "calculations": [],

    "sort_by": "Unfulfilled Orders",

    "sort_order": "desc",

    "limit": 10,

    "operation": "top_n"
}


result = executor.execute(plan)

print("\nMULTI-DATASET EXECUTOR RESULT:\n")

print(result["data"])