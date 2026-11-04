from Dataset.data_manager import SupplyScopeData
from Dataset.relationship_engine import SupplyScopeRelationships
from Dataset.gemini_planner import GeminiPlanner
from Dataset.multi_dataset_executor import MultiDatasetExecutor
from Dataset.gemini_response_generator import GeminiResponseGenerator


data = SupplyScopeData()
data.load_all()
data.clean_all()

relationships = SupplyScopeRelationships(data)

planner = GeminiPlanner()

executor = MultiDatasetExecutor(
    data,
    relationships
)

response_generator = GeminiResponseGenerator()


schema = """
Orders:
Order_ID, Order_Date, Product_ID, Supplier_ID,
Warehouse_ID, Region_ID, Quantity, Revenue,
Fulfillment_Status

Products:
Product_ID, Product_Name, Category,
Unit_Cost, Unit_Price, Demand_Type

Suppliers:
Supplier_ID, Supplier_Name, Country,
Reliability_Score, Lead_Time_Days, Supplier_Type

Inventory:
Inventory_ID, Product_ID, Warehouse_ID,
Stock_Level, Reorder_Point, Inventory_Status

Shipments:
Shipment_ID, Order_ID, Transport_Mode,
Shipping_Cost, Ship_Date, Delivery_Date,
Delivery_Status

Warehouses:
Warehouse_ID, Warehouse_Name, Region,
Capacity, Utilization, Warehouse_Type

Regions:
Region_ID, Region_Name

Demand_Forecast:
Forecast_Month, Product_ID, Product_Name,
Category, Actual_Demand, Forecast_Demand,
Demand_Priority, Forecast_Accuracy,
Safety_Stock, Stock_Gap
"""


questions = [

    "Which region has the highest revenue?",

    "Which suppliers have the most unfulfilled orders?",

    "Which products generate the highest revenue?",

    "Which transport mode has the highest shipping cost?",

    "Which warehouses have the highest utilization?"
]


for number, question in enumerate(
    questions,
    start=1
):

    print("\n")
    print("=" * 70)
    print(f"TEST {number}: {question}")
    print("=" * 70)

    try:

        # Gemini planner
        plan = planner.create_plan(
            question,
            schema
        )

        print("\nPLAN:")
        print(
            plan.model_dump_json(
                indent=2
            )
        )

        # Pandas execution
        result = executor.execute(
            plan.model_dump()
        )

        print("\nRESULT:")
        print(
            result["data"]
        )

        # Gemini response
        answer = response_generator.generate(
            question,
            result
        )

        print("\nANSWER:")
        print(answer)

    except Exception as e:

        print("\nERROR:")
        print(type(e).__name__)
        print(str(e))