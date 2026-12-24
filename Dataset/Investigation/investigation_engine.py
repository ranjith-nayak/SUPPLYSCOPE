"""Deterministic, evidence-led investigations for SUPPLYSCOPE.

Gemini is not used for calculations here. Pandas computes every metric;
this module returns structured findings for Streamlit to display.
"""
from __future__ import annotations

from typing import Any
import pandas as pd


class SupplyScopeInvestigationEngine:
    """Run a repeatable supply-chain health investigation over loaded datasets."""

    def __init__(self, datasets: dict[str, pd.DataFrame]):
        self.datasets = {
            str(name).strip().lower().replace(" ", "_"): frame.copy()
            for name, frame in datasets.items()
            if isinstance(frame, pd.DataFrame)
        }

    def _df(self, name: str) -> pd.DataFrame:
        key = name.strip().lower().replace(" ", "_")
        if key not in self.datasets:
            raise KeyError(f"Required dataset '{name}' is not loaded.")
        return self.datasets[key].copy()

    @staticmethod
    def _number(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce")

    @staticmethod
    def _safe_pct(numerator: float, denominator: float) -> float:
        return round((numerator / denominator * 100), 2) if denominator else 0.0

    @staticmethod
    def _records(df: pd.DataFrame, limit: int = 20) -> list[dict[str, Any]]:
        """Convert a result table to JSON-friendly records."""
        out = df.head(limit).copy()
        out = out.astype(object).where(pd.notna(out), None)
        for col in out.columns:
            out[col] = out[col].map(
                lambda x: x.isoformat() if isinstance(x, (pd.Timestamp,)) else x
            )
        return out.to_dict(orient="records")

    def run_full_investigation(self) -> dict[str, Any]:
        """Investigate fulfillment, supplier, inventory, delivery and forecast risks."""
        findings: list[dict[str, Any]] = []
        recommendations: list[dict[str, str]] = []
        evidence: dict[str, list[dict[str, Any]]] = {}

        # 1. Order fulfillment health
        orders = self._df("orders")
        required = {"Order_ID", "Fulfillment_Status"}
        if not required.issubset(orders.columns):
            raise ValueError(f"Orders is missing required columns: {sorted(required - set(orders.columns))}")

        statuses = orders["Fulfillment_Status"].astype(str).str.strip().str.title()
        total_orders = int(len(orders))
        delayed = int(statuses.eq("Delayed").sum())
        pending = int(statuses.eq("Pending").sum())
        fulfilled = int(statuses.eq("Fulfilled").sum())
        unfulfilled = delayed + pending
        unfulfilled_pct = self._safe_pct(unfulfilled, total_orders)

        fulfillment_table = (
            statuses.value_counts(dropna=False)
            .rename_axis("Fulfillment_Status")
            .reset_index(name="Order_Count")
        )
        fulfillment_table["Share_Percent"] = fulfillment_table["Order_Count"].map(
            lambda n: self._safe_pct(float(n), total_orders)
        )
        evidence["fulfillment_status"] = self._records(fulfillment_table)

        findings.append({
            "severity": "High" if unfulfilled_pct >= 10 else "Medium" if unfulfilled_pct >= 5 else "Low",
            "title": "Order fulfillment exposure",
            "observation": (
                f"{unfulfilled:,} of {total_orders:,} orders are delayed or pending "
                f"({unfulfilled_pct:.2f}%)."
            ),
            "evidence": {
                "total_orders": total_orders,
                "fulfilled": fulfilled,
                "delayed": delayed,
                "pending": pending,
                "unfulfilled": unfulfilled,
                "unfulfilled_percent": unfulfilled_pct,
            },
            "interpretation": "Delayed and Pending are counted as unfulfilled; no separate 'Unfulfilled' status is assumed.",
        })

        recommendations.append({
            "priority": "P1" if unfulfilled_pct >= 10 else "P2",
            "action": "Review delayed and pending orders daily, prioritizing high-value orders and aging exceptions.",
            "basis": f"{unfulfilled:,} orders ({unfulfilled_pct:.2f}%) are not marked Fulfilled.",
        })

        # 2. Supplier risk: join order facts to supplier dimension using Supplier_ID.
        if "suppliers" in self.datasets and "Supplier_ID" in orders.columns:
            suppliers = self._df("suppliers")
            if {"Supplier_ID", "Supplier_Name"}.issubset(suppliers.columns):
                supplier_orders = orders.copy()
                supplier_orders["_status_norm"] = statuses
                supplier_orders["_is_unfulfilled"] = supplier_orders["_status_norm"].isin(["Delayed", "Pending"])
                supplier_orders["_is_delayed"] = supplier_orders["_status_norm"].eq("Delayed")
                supplier_orders["_is_pending"] = supplier_orders["_status_norm"].eq("Pending")

                supplier_counts = supplier_orders.groupby("Supplier_ID", dropna=False).agg(
                    Total_Orders=("Order_ID", "count"),
                    Unfulfilled_Orders=("_is_unfulfilled", "sum"),
                    Delayed_Orders=("_is_delayed", "sum"),
                    Pending_Orders=("_is_pending", "sum"),
                ).reset_index()
                supplier_counts["Unfulfilled_Percent"] = supplier_counts.apply(
                    lambda r: self._safe_pct(float(r["Unfulfilled_Orders"]), float(r["Total_Orders"])),
                    axis=1,
                )
                supplier_report = supplier_counts.merge(
                    suppliers, on="Supplier_ID", how="left", validate="many_to_one"
                )
                sort_cols = ["Unfulfilled_Orders", "Unfulfilled_Percent"]
                supplier_report = supplier_report.sort_values(sort_cols, ascending=[False, False])
                display_cols = [
                    c for c in [
                        "Supplier_Name", "Total_Orders", "Unfulfilled_Orders",
                        "Unfulfilled_Percent", "Delayed_Orders", "Pending_Orders",
                        "Reliability_Score", "Lead_Time_Days", "Supplier_Type"
                    ] if c in supplier_report.columns
                ]
                evidence["supplier_risk"] = self._records(supplier_report[display_cols])
                if not supplier_report.empty:
                    top = supplier_report.iloc[0]
                    findings.append({
                        "severity": "High",
                        "title": "Supplier concentration in unfulfilled orders",
                        "observation": (
                            f"{top.get('Supplier_Name', 'Unknown supplier')} has the highest raw count "
                            f"of unfulfilled orders in this ranking: {int(top['Unfulfilled_Orders']):,} "
                            f"of {int(top['Total_Orders']):,} orders "
                            f"({float(top['Unfulfilled_Percent']):.2f}%)."
                        ),
                        "evidence": {
                            "supplier": str(top.get("Supplier_Name", "Unknown")),
                            "unfulfilled_orders": int(top["Unfulfilled_Orders"]),
                            "total_orders": int(top["Total_Orders"]),
                            "unfulfilled_percent": float(top["Unfulfilled_Percent"]),
                        },
                        "interpretation": "A high raw count can partly reflect higher order volume. Compare percentages and supplier reliability before attributing cause.",
                    })
                    recommendations.append({
                        "priority": "P1",
                        "action": "Review the highest-risk suppliers using both unfulfilled-order counts and rates, then compare reliability scores and lead times.",
                        "basis": "Supplier-level order outcomes are joined to the supplier master using Supplier_ID.",
                    })

        # 3. Inventory below reorder point
        if "inventory" in self.datasets:
            inventory = self._df("inventory")
            if {"Stock_Level", "Reorder_Point"}.issubset(inventory.columns):
                inventory["Stock_Level"] = self._number(inventory["Stock_Level"])
                inventory["Reorder_Point"] = self._number(inventory["Reorder_Point"])
                inventory["Stock_Gap_To_Reorder"] = inventory["Reorder_Point"] - inventory["Stock_Level"]
                at_risk = inventory.loc[
                    inventory["Stock_Level"].notna()
                    & inventory["Reorder_Point"].notna()
                    & (inventory["Stock_Level"] < inventory["Reorder_Point"])
                ].copy()
                if "Product_ID" in at_risk.columns and "products" in self.datasets:
                    products = self._df("products")
                    if {"Product_ID", "Product_Name"}.issubset(products.columns):
                        at_risk = at_risk.merge(
                            products[["Product_ID", "Product_Name"]].drop_duplicates("Product_ID"),
                            on="Product_ID", how="left", validate="many_to_one"
                        )
                at_risk = at_risk.sort_values("Stock_Gap_To_Reorder", ascending=False)
                cols = [c for c in [
                    "Inventory_ID", "Product_Name", "Product_ID", "Warehouse_ID",
                    "Stock_Level", "Reorder_Point", "Stock_Gap_To_Reorder", "Inventory_Status"
                ] if c in at_risk.columns]
                evidence["inventory_below_reorder"] = self._records(at_risk[cols])
                findings.append({
                    "severity": "High" if len(at_risk) >= 5 else "Medium" if len(at_risk) else "Low",
                    "title": "Inventory below reorder point",
                    "observation": f"{len(at_risk):,} inventory records are below their reorder point.",
                    "evidence": {
                        "records_below_reorder": int(len(at_risk)),
                        "inventory_records_checked": int(len(inventory)),
                    },
                    "interpretation": "This is a reorder-threshold exception, not proof of a stockout. Validate open purchase orders and current demand before expediting.",
                })
                if len(at_risk):
                    recommendations.append({
                        "priority": "P1",
                        "action": "Validate stock below reorder point against open inbound purchase orders and near-term demand; replenish confirmed gaps.",
                        "basis": f"{len(at_risk)} inventory records have Stock_Level below Reorder_Point.",
                    })

        # 4. Shipment delivery outcomes and transit time
        if "shipments" in self.datasets:
            shipments = self._df("shipments")
            if "Delivery_Status" in shipments.columns:
                delivery_status = shipments["Delivery_Status"].astype(str).str.strip().str.title()
                delivery_table = delivery_status.value_counts(dropna=False).rename_axis(
                    "Delivery_Status"
                ).reset_index(name="Shipment_Count")
                delivery_table["Share_Percent"] = delivery_table["Shipment_Count"].map(
                    lambda n: self._safe_pct(float(n), len(shipments))
                )
                evidence["delivery_status"] = self._records(delivery_table)
                delayed_mask = delivery_status.str.contains("delay|late", case=False, na=False)
                delayed_shipments = int(delayed_mask.sum())
                findings.append({
                    "severity": "Medium" if delayed_shipments else "Low",
                    "title": "Shipment delivery exceptions",
                    "observation": (
                        f"{delayed_shipments:,} of {len(shipments):,} shipments have a delivery status "
                        f"containing 'delay' or 'late' ({self._safe_pct(delayed_shipments, len(shipments)):.2f}%)."
                    ),
                    "evidence": {
                        "shipments_checked": int(len(shipments)),
                        "delayed_or_late_shipments": delayed_shipments,
                        "delivery_status_values": delivery_table.to_dict(orient="records"),
                    },
                    "interpretation": "This rule depends on the exact text in Delivery_Status. Review the status breakdown if the dataset uses different labels.",
                })

            if {"Ship_Date", "Delivery_Date"}.issubset(shipments.columns):
                ship_date = pd.to_datetime(shipments["Ship_Date"], errors="coerce")
                delivery_date = pd.to_datetime(shipments["Delivery_Date"], errors="coerce")
                transit_days = (delivery_date - ship_date).dt.total_seconds() / 86400
                valid = transit_days.dropna()
                valid = valid[valid >= 0]
                if not valid.empty:
                    findings.append({
                        "severity": "Info",
                        "title": "Observed shipment transit time",
                        "observation": (
                            f"Mean observed transit time is {valid.mean():.2f} days "
                            f"(median {valid.median():.2f} days) across {len(valid):,} valid shipment records."
                        ),
                        "evidence": {
                            "valid_shipments": int(len(valid)),
                            "mean_transit_days": round(float(valid.mean()), 2),
                            "median_transit_days": round(float(valid.median()), 2),
                            "max_transit_days": round(float(valid.max()), 2),
                        },
                        "interpretation": "Transit time is calculated as Delivery_Date minus Ship_Date. It does not measure order-to-delivery time.",
                    })

        # 5. Forecast stock gap
        if "demand_forecast" in self.datasets:
            forecast = self._df("demand_forecast")
            if "Stock_Gap" in forecast.columns:
                forecast["Stock_Gap"] = self._number(forecast["Stock_Gap"])
                gap = forecast.loc[forecast["Stock_Gap"] > 0].copy()
                if "Demand_Priority" in gap.columns:
                    gap["Demand_Priority"] = gap["Demand_Priority"].astype(str).str.strip()
                if "Stock_Gap" in gap.columns:
                    gap = gap.sort_values("Stock_Gap", ascending=False)
                cols = [c for c in [
                    "Forecast_Month", "Product_Name", "Category", "Demand_Priority",
                    "Actual_Demand", "Forecast_Demand", "Safety_Stock", "Stock_Gap",
                    "Forecast_Accuracy"
                ] if c in gap.columns]
                evidence["positive_forecast_stock_gap"] = self._records(gap[cols])
                total_gap = float(gap["Stock_Gap"].sum()) if not gap.empty else 0.0
                findings.append({
                    "severity": "High" if len(gap) >= 20 else "Medium" if len(gap) else "Low",
                    "title": "Forecast records with positive stock gap",
                    "observation": (
                        f"{len(gap):,} forecast records have a positive Stock_Gap; "
                        f"their summed gap is {total_gap:,.0f} units."
                    ),
                    "evidence": {
                        "positive_gap_records": int(len(gap)),
                        "summed_stock_gap": round(total_gap, 2),
                    },
                    "interpretation": "The meaning and sign convention of Stock_Gap should be confirmed against the dataset definition before treating this as a shortage quantity.",
                })
                if len(gap):
                    recommendations.append({
                        "priority": "P1",
                        "action": "Prioritize positive forecast stock-gap records by demand priority and forecast month, then validate against current inventory and inbound supply.",
                        "basis": f"{len(gap)} forecast records have Stock_Gap greater than zero.",
                    })


        # 6. Warehouse-level root-cause evidence. This is comparative evidence,
        # not proof that any one factor caused an unfulfilled order.
        warehouse_root_cause: dict[str, Any] = {}
        if (
            "warehouses" in self.datasets
            and "Warehouse_ID" in orders.columns
            and {"Warehouse_ID", "Warehouse_Name"}.issubset(self._df("warehouses").columns)
        ):
            warehouses = self._df("warehouses")
            order_work = orders.copy()
            order_work["_status_norm"] = statuses
            order_work["_is_unfulfilled"] = order_work["_status_norm"].isin(["Delayed", "Pending"])
            wh_counts = order_work.groupby("Warehouse_ID", dropna=False).agg(
                Total_Orders=("Order_ID", "count"),
                Unfulfilled_Orders=("_is_unfulfilled", "sum"),
            ).reset_index()
            wh_counts["Unfulfilled_Rate_Percent"] = wh_counts.apply(
                lambda r: self._safe_pct(float(r["Unfulfilled_Orders"]), float(r["Total_Orders"])),
                axis=1,
            )
            wh_report = wh_counts.merge(warehouses, on="Warehouse_ID", how="left", validate="many_to_one")
            wh_report = wh_report.sort_values("Unfulfilled_Rate_Percent", ascending=False)
            evidence["warehouse_comparison"] = self._records(
                wh_report[[c for c in [
                    "Warehouse_Name", "Warehouse_ID", "Total_Orders", "Unfulfilled_Orders",
                    "Unfulfilled_Rate_Percent", "Capacity", "Utilization", "Region"
                ] if c in wh_report.columns]]
            )

            # Prefer the warehouse explicitly named North Hub; otherwise use
            # the highest-rate warehouse, so the investigation remains usable.
            name_norm = warehouses["Warehouse_Name"].astype(str).str.strip().str.casefold()
            north_ids = warehouses.loc[name_norm.eq("north hub"), "Warehouse_ID"].tolist()
            target_id = north_ids[0] if north_ids else (
                wh_report.iloc[0]["Warehouse_ID"] if not wh_report.empty else None
            )
            target_row = wh_report.loc[wh_report["Warehouse_ID"].eq(target_id)]
            if not target_row.empty:
                target = target_row.iloc[0]
                target_name = str(target.get("Warehouse_Name", "Unknown warehouse"))
                target_orders = order_work.loc[order_work["Warehouse_ID"].eq(target_id)].copy()
                target_product_ids = set(target_orders["Product_ID"].dropna()) if "Product_ID" in target_orders else set()
                target_supplier_ids = set(target_orders["Supplier_ID"].dropna()) if "Supplier_ID" in target_orders else set()
                factors: dict[str, Any] = {
                    "warehouse": {
                        "name": target_name,
                        "warehouse_id": str(target_id),
                        "total_orders": int(target["Total_Orders"]),
                        "unfulfilled_orders": int(target["Unfulfilled_Orders"]),
                        "unfulfilled_rate_percent": float(target["Unfulfilled_Rate_Percent"]),
                        "capacity": target.get("Capacity"),
                        "utilization": target.get("Utilization"),
                        "region": target.get("Region"),
                        "comparison": "Warehouse fulfillment rate is compared with all other warehouses.",
                    }
                }

                # Supplier reliability/lead time for suppliers actually associated with this warehouse's orders.
                if "suppliers" in self.datasets and "Supplier_ID" in target_orders.columns:
                    supplier_master = self._df("suppliers")
                    supplier_cols = [c for c in ["Supplier_ID", "Supplier_Name", "Reliability_Score", "Lead_Time_Days", "Supplier_Type"] if c in supplier_master.columns]
                    if len(supplier_cols) >= 2:
                        sw = target_orders.copy()
                        sw["_unfulfilled"] = sw["_status_norm"].isin(["Delayed", "Pending"])
                        sm = sw.groupby("Supplier_ID", dropna=False).agg(
                            Orders=("Order_ID", "count"),
                            Unfulfilled_Orders=("_unfulfilled", "sum"),
                        ).reset_index()
                        sm["Unfulfilled_Rate_Percent"] = sm.apply(
                            lambda r: self._safe_pct(float(r["Unfulfilled_Orders"]), float(r["Orders"])), axis=1
                        )
                        sm = sm.merge(supplier_master[supplier_cols].drop_duplicates("Supplier_ID"), on="Supplier_ID", how="left", validate="many_to_one")
                        sort_cols = [c for c in ["Unfulfilled_Rate_Percent", "Unfulfilled_Orders"] if c in sm.columns]
                        if sort_cols:
                            sm = sm.sort_values(sort_cols, ascending=False)
                        factors["suppliers_for_warehouse_orders"] = self._records(sm)
                        if {"Reliability_Score", "Lead_Time_Days"}.issubset(sm.columns) and not sm.empty:
                            factors["supplier_metrics_available"] = True
                        else:
                            factors["supplier_metrics_available"] = False

                # Inventory at the target warehouse, restricted to products ordered there when possible.
                if "inventory" in self.datasets:
                    inv = self._df("inventory")
                    if "Warehouse_ID" in inv.columns:
                        inv_wh = inv.loc[inv["Warehouse_ID"].astype(str).eq(str(target_id))].copy()
                        if target_product_ids and "Product_ID" in inv_wh.columns:
                            inv_wh = inv_wh.loc[inv_wh["Product_ID"].isin(target_product_ids)].copy()
                        if {"Stock_Level", "Reorder_Point"}.issubset(inv_wh.columns):
                            inv_wh["Stock_Level"] = self._number(inv_wh["Stock_Level"])
                            inv_wh["Reorder_Point"] = self._number(inv_wh["Reorder_Point"])
                            inv_wh["Below_Reorder_Point"] = inv_wh["Stock_Level"] < inv_wh["Reorder_Point"]
                            inv_wh["Stock_Gap_To_Reorder"] = inv_wh["Reorder_Point"] - inv_wh["Stock_Level"]
                            factors["inventory_for_warehouse"] = {
                                "records_checked": int(len(inv_wh)),
                                "records_below_reorder_point": int(inv_wh["Below_Reorder_Point"].fillna(False).sum()),
                                "below_reorder_percent": self._safe_pct(float(inv_wh["Below_Reorder_Point"].fillna(False).sum()), float(len(inv_wh))),
                                "records": self._records(inv_wh.sort_values("Stock_Gap_To_Reorder", ascending=False)),
                                "scope": "Warehouse inventory, limited to products ordered at this warehouse when Product_ID is available.",
                            }

                # Shipment evidence linked to the warehouse's orders using Order_ID.
                if "shipments" in self.datasets and "Order_ID" in target_orders.columns:
                    sh = self._df("shipments")
                    if "Order_ID" in sh.columns:
                        linked = target_orders[["Order_ID"]].drop_duplicates().merge(sh, on="Order_ID", how="left", validate="one_to_many")
                        shipment_metrics: dict[str, Any] = {
                            "linked_shipment_rows": int(len(linked)),
                            "orders_with_shipment_match": int(linked["Order_ID"].nunique()),
                        }
                        if "Delivery_Status" in linked.columns:
                            ds = linked["Delivery_Status"].astype("string").str.strip().str.casefold()
                            shipment_metrics["delivery_status_breakdown"] = self._records(
                                ds.fillna("missing").value_counts().rename_axis("Delivery_Status").reset_index(name="Shipment_Count")
                            )
                            shipment_metrics["explicit_delayed_or_late_status_count"] = int(ds.str.contains("delay|late", na=False).sum())
                            shipment_metrics["status_rule"] = "Only labels containing 'delay' or 'late' are counted as delivery exceptions; other labels are not assumed to be on time."
                        if {"Ship_Date", "Delivery_Date"}.issubset(linked.columns):
                            ship_dt = pd.to_datetime(linked["Ship_Date"], errors="coerce")
                            del_dt = pd.to_datetime(linked["Delivery_Date"], errors="coerce")
                            days = (del_dt - ship_dt).dt.total_seconds() / 86400
                            days = days[days.notna() & (days >= 0)]
                            shipment_metrics["valid_transit_records"] = int(len(days))
                            if len(days):
                                shipment_metrics["mean_transit_days"] = round(float(days.mean()), 2)
                                shipment_metrics["median_transit_days"] = round(float(days.median()), 2)
                        factors["transport_for_warehouse_orders"] = shipment_metrics

                factors["interpretation_rules"] = [
                    "Capacity and utilization are descriptive warehouse attributes, not proof of a capacity constraint.",
                    "Supplier reliability and lead time are supplier-master attributes; association with this warehouse does not prove causation.",
                    "Inventory below reorder point is a risk indicator, not proof that an order was delayed by a stockout.",
                    "Shipment status and transit time describe linked shipment records; they do not establish causation by themselves.",
                    "A factor is confirmed only as a measured pattern when its supporting data is present; causal explanations remain hypotheses.",
                ]
                warehouse_root_cause = factors
                evidence["warehouse_root_cause"] = factors
                findings.append({
                    "severity": "High" if float(target["Unfulfilled_Rate_Percent"]) >= 10 else "Medium",
                    "title": f"Warehouse fulfillment investigation: {target_name}",
                    "observation": (
                        f"{target_name} has {int(target['Unfulfilled_Orders']):,} unfulfilled orders out of "
                        f"{int(target['Total_Orders']):,} ({float(target['Unfulfilled_Rate_Percent']):.2f}%). "
                        "Supplier, inventory, capacity and shipment evidence is reported separately where available."
                    ),
                    "evidence": {
                        "warehouse_name": target_name,
                        "warehouse_id": str(target_id),
                        "unfulfilled_orders": int(target["Unfulfilled_Orders"]),
                        "total_orders": int(target["Total_Orders"]),
                        "unfulfilled_rate_percent": float(target["Unfulfilled_Rate_Percent"]),
                    },
                    "interpretation": "The data can identify correlated risk indicators. It cannot prove that capacity, suppliers, inventory, or transport caused the warehouse's unfulfilled orders without further order-level evidence.",
                })

        # Stable severity ordering, then priority ordering.
        severity_order = {"High": 0, "Medium": 1, "Low": 2, "Info": 3}
        findings.sort(key=lambda x: severity_order.get(x["severity"], 9))
        priority_order = {"P1": 0, "P2": 1, "P3": 2}
        recommendations.sort(key=lambda x: priority_order.get(x["priority"], 9))

        return {
            "title": "SUPPLYSCOPE Supply Chain Health Investigation",
            "summary": {
                "orders": total_orders,
                "unfulfilled_orders": unfulfilled,
                "unfulfilled_percent": unfulfilled_pct,
                "delayed_orders": delayed,
                "pending_orders": pending,
                "fulfilled_orders": fulfilled,
            },
            "findings": findings,
            "recommendations": recommendations,
            "evidence": evidence,
            "methodology": [
                "All counts, rates, joins and date differences are calculated locally with Pandas.",
                "Unfulfilled orders are defined as Delayed plus Pending.",
                "Supplier-level outcomes are joined using Supplier_ID; supplier counts and rates are both reported.",
                "Findings describe observed patterns and do not claim causation without additional evidence.",
                "Only analyses supported by the columns present in the loaded datasets are included.",
            ],
        }
