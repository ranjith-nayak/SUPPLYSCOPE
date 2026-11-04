from Dataset.gemini_planner import GeminiPlanner


schema = """
Orders:
Order_ID, Order_Date, Product_ID, Supplier_ID, Warehouse_ID,
Region_ID, Quantity, Revenue, Fulfillment_Status

Products:
Product_ID, Product_Name, Category, Unit_Cost, Unit_Price, Demand_Type

Suppliers:
Supplier_ID, Supplier_Name, Country, Reliability_Score,
Lead_Time_Days, Supplier_Type

Inventory:
Inventory_ID, Product_ID, Warehouse_ID, Stock_Level,
Reorder_Point, Inventory_Status

Shipments:
Shipment_ID, Order_ID, Transport_Mode, Shipping_Cost,
Ship_Date, Delivery_Date, Delivery_Status

Warehouses:
Warehouse_ID, Warehouse_Name, Region, Capacity,
Utilization, Warehouse_Type

Regions:
Region_ID, Region_Name

Demand_Forecast:
Forecast_Month, Product_ID, Product_Name, Category,
Actual_Demand, Forecast_Demand, Demand_Priority,
Forecast_Accuracy, Safety_Stock, Stock_Gap
"""


planner = GeminiPlanner()

question = "Which suppliers have the most unfulfilled orders?"

plan = planner.create_plan(question, schema)

print("\nGenerated Plan:\n")
print(plan.model_dump_json(indent=2))