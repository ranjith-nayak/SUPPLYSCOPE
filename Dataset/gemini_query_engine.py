import time
import traceback

from .data_manager import SupplyScopeData
from .relationship_engine import SupplyScopeRelationships
from .gemini_planner import GeminiPlanner
from .multi_dataset_executor import MultiDatasetExecutor
from .gemini_response_generator import GeminiResponseGenerator


class GeminiQueryEngine:
    """Coordinate planning, local query execution, and answer generation."""

    def __init__(self):
        print("[SUPPLYSCOPE] Initializing query engine...", flush=True)

        self.data = SupplyScopeData()
        self.data.load_all()
        self.data.clean_all()

        print("[SUPPLYSCOPE] Initializing dataset relationships...", flush=True)
        self.relationships = SupplyScopeRelationships(self.data)

        print("[SUPPLYSCOPE] Initializing Gemini planner...", flush=True)
        self.planner = GeminiPlanner()

        print("[SUPPLYSCOPE] Initializing multi-dataset executor...", flush=True)
        self.executor = MultiDatasetExecutor(self.data, self.relationships)

        print("[SUPPLYSCOPE] Initializing response generator...", flush=True)
        self.response_generator = GeminiResponseGenerator()

        print("[SUPPLYSCOPE] Query engine initialized.", flush=True)

    # =========================================================
    # SCHEMA
    # =========================================================
    def _get_schema(self):
        return """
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

    # =========================================================
    # CONVERSATION CONTEXT
    # =========================================================
    def _build_context(self, conversation_history=None, analysis_history=None):
        context_parts = []

        if conversation_history:
            context_parts.append("Previous conversation:")
            for message in conversation_history[-8:]:
                if not isinstance(message, dict):
                    continue
                role = str(message.get("role", "user")).upper()
                content = str(message.get("content", ""))
                context_parts.append(f"{role}: {content}")

        if analysis_history:
            context_parts.append("\nPrevious analytical results:")
            for item in analysis_history[-4:]:
                if not isinstance(item, dict):
                    continue

                context_parts.append("\n--- Previous Analysis ---")
                context_parts.append(f"Question: {item.get('question', '')}")
                context_parts.append(f"Analysis Plan: {item.get('plan', '')}")

                result = item.get("result", {})
                if isinstance(result, dict):
                    result_data = result.get("data")
                    if result_data is not None and hasattr(result_data, "head"):
                        try:
                            result_text = result_data.head(20).to_string(index=False)
                        except Exception:
                            result_text = str(result)
                    else:
                        result_text = str(result)
                else:
                    result_text = str(result)

                context_parts.append(f"Calculated Result:\n{result_text}")

        if not context_parts:
            return ""

        context_parts.append(
            """
IMPORTANT FOLLOW-UP RULES:
Use previous analytical results to resolve references such as it, they,
them, those, that, the same region, the same supplier, the first one,
the second one, and what about them. If a follow-up changes the metric
but keeps the same business dimension, preserve relevant filters and
relationships from the previous analysis. If a follow-up is ambiguous,
use the most reasonable interpretation from the available context.
"""
        )
        return "\n".join(context_parts)

    # =========================================================
    # ASK
    # =========================================================
    def ask(
        self,
        question,
        conversation_history=None,
        analysis_history=None
    ):
        """Plan and execute a question, then generate a natural-language answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please provide a non-empty question.")

        overall_start = time.perf_counter()
        question = question.strip()
        stage = "building conversation context"

        try:
            print("\n[SUPPLYSCOPE] Step 1/3: Building conversation context...", flush=True)
            context = self._build_context(
                conversation_history=conversation_history,
                analysis_history=analysis_history,
            )
            planning_question = (
                context
                + "\n\nCURRENT USER QUESTION:\n"
                + question
            )

            stage = "creating the Gemini analysis plan"
            print("[SUPPLYSCOPE] Step 2/3: Requesting an analysis plan from Gemini...", flush=True)
            stage_start = time.perf_counter()

            plan = self.planner.create_plan(
                planning_question,
                self._get_schema()
            )

            if hasattr(plan, "model_dump"):
                plan_dict = plan.model_dump()
            elif isinstance(plan, dict):
                plan_dict = plan
            else:
                raise TypeError(
                    "GeminiPlanner.create_plan() returned an unsupported plan type: "
                    f"{type(plan).__name__}"
                )

            print(
                "[SUPPLYSCOPE] Plan created in "
                f"{time.perf_counter() - stage_start:.2f} seconds.",
                flush=True,
            )
            print(f"[SUPPLYSCOPE] Plan: {plan_dict}", flush=True)

            stage = "executing the local query"
            print("[SUPPLYSCOPE] Step 3/3: Executing the plan against local datasets...", flush=True)
            stage_start = time.perf_counter()

            result = self.executor.execute(plan_dict)

            print(
                "[SUPPLYSCOPE] Query executed in "
                f"{time.perf_counter() - stage_start:.2f} seconds.",
                flush=True,
            )

            # Show only a compact result preview to avoid flooding the terminal.
            if isinstance(result, dict):
                result_data = result.get("data")
                if result_data is not None and hasattr(result_data, "head"):
                    print(
                        "[SUPPLYSCOPE] Executor result preview:\n"
                        + result_data.head(10).to_string(index=False),
                        flush=True,
                    )
                else:
                    print(f"[SUPPLYSCOPE] Executor result: {result}", flush=True)
            else:
                print(f"[SUPPLYSCOPE] Executor result: {result}", flush=True)

            stage = "generating the natural-language answer"
            print("[SUPPLYSCOPE] Generating the final answer...", flush=True)
            stage_start = time.perf_counter()

            answer = self.response_generator.generate(question, result)

            print(
                "[SUPPLYSCOPE] Answer generated in "
                f"{time.perf_counter() - stage_start:.2f} seconds.",
                flush=True,
            )
            print(
                "[SUPPLYSCOPE] Complete request finished in "
                f"{time.perf_counter() - overall_start:.2f} seconds.",
                flush=True,
            )

            return {
                "question": question,
                "plan": plan_dict,
                "result": result,
                "answer": answer,
            }

        except Exception as exc:
            elapsed = time.perf_counter() - overall_start
            print(
                f"[SUPPLYSCOPE ERROR] Failed while {stage} "
                f"after {elapsed:.2f} seconds: {exc}",
                flush=True,
            )
            traceback.print_exc()
            raise
