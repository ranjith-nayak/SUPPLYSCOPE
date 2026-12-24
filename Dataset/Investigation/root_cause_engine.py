"""SUPPLYSCOPE Root Cause Analysis Engine.

Produces evidence-backed operational comparisons using Pandas.
Findings are observational leads, not proof of causation.
"""

from __future__ import annotations

from typing import Any
import pandas as pd


class SupplyScopeRootCauseEngine:
    """Compare fulfillment outcomes across regions, suppliers, warehouses and transport."""

    # Centralized status labels prevent the analysis and data-quality checks drifting apart.
    EXCEPTION_LABELS = {
        "delayed", "delay", "late", "exception", "delivery exception",
        "failed", "failed delivery", "returned", "lost", "damaged",
    }
    DELIVERED_LABELS = {
        "delivered", "complete", "completed", "success", "successful",
        "on-time", "on time", "ontime",
    }
    IN_TRANSIT_LABELS = {
        "in transit", "in-transit", "transit", "shipped", "dispatched",
    }

    def __init__(self, datasets: dict[str, pd.DataFrame]):
        if not isinstance(datasets, dict):
            raise TypeError("datasets must be a dictionary of Pandas DataFrames.")

        self.datasets: dict[str, pd.DataFrame] = {}
        for name, frame in datasets.items():
            if isinstance(frame, pd.DataFrame):
                key = str(name).strip().lower().replace(" ", "_")
                self.datasets[key] = frame.copy()

        orders = self.datasets.get("orders")
        if orders is not None and "Fulfillment_Status" in orders.columns:
            orders["Fulfillment_Status"] = (
                orders["Fulfillment_Status"].astype("string").str.strip().str.casefold()
            )

        shipments = self.datasets.get("shipments")
        if shipments is not None and "Delivery_Status" in shipments.columns:
            shipments["Delivery_Status"] = (
                shipments["Delivery_Status"].astype("string").str.strip().str.casefold()
            )

    def _get(self, name: str) -> pd.DataFrame:
        return self.datasets.get(name, pd.DataFrame()).copy()

    @staticmethod
    def _require(df: pd.DataFrame, columns: list[str], dataset: str) -> None:
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(
                f"{dataset} is missing required column(s): {', '.join(missing)}"
            )
        if df.empty:
            raise ValueError(f"{dataset} contains no rows; cannot calculate rates.")

    @staticmethod
    def _normalise_join_keys(left: pd.DataFrame, right: pd.DataFrame, key: str):
        """Avoid missed dimension joins when IDs are represented by different dtypes."""
        left = left.copy()
        right = right.copy()
        left[key] = left[key].astype("string").str.strip()
        right[key] = right[key].astype("string").str.strip()
        return left, right

    @staticmethod
    def _fulfillment_rates(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        """Calculate status counts against every order in each group."""
        if df.empty:
            return pd.DataFrame()

        work = df.copy()
        work["Fulfillment_Status"] = (
            work["Fulfillment_Status"].astype("string").str.strip().str.casefold()
        )

        # All input rows count toward Total_Orders, not just delayed/pending rows.
        work["_delayed"] = work["Fulfillment_Status"].eq("delayed")
        work["_pending"] = work["Fulfillment_Status"].eq("pending")
        work["_fulfilled"] = work["Fulfillment_Status"].eq("fulfilled")
        work["_unfulfilled"] = work["_delayed"] | work["_pending"]

        result = (
            work.groupby(group_cols, dropna=False)
            .agg(
                Total_Orders=("Fulfillment_Status", "size"),
                Fulfilled_Orders=("_fulfilled", "sum"),
                Delayed_Orders=("_delayed", "sum"),
                Pending_Orders=("_pending", "sum"),
                Unfulfilled_Orders=("_unfulfilled", "sum"),
            )
            .reset_index()
        )

        denominator = result["Total_Orders"].where(result["Total_Orders"].gt(0))
        result["Unfulfilled_Rate_Pct"] = (
            result["Unfulfilled_Orders"].div(denominator).mul(100).fillna(0).round(2)
        )
        result["Fulfilled_Rate_Pct"] = (
            result["Fulfilled_Orders"].div(denominator).mul(100).fillna(0).round(2)
        )

        # Quality-control invariant: fulfilled + delayed + pending must account
        # for every row when those are the known statuses in this dataset.
        result["Known_Status_Orders"] = (
            result["Fulfilled_Orders"]
            + result["Delayed_Orders"]
            + result["Pending_Orders"]
        )
        result["Other_Status_Orders"] = (
            result["Total_Orders"] - result["Known_Status_Orders"]
        )

        return result.sort_values(
            ["Unfulfilled_Rate_Pct", "Unfulfilled_Orders"],
            ascending=[False, False],
        ).reset_index(drop=True)

    def analyze_regions(self) -> pd.DataFrame:
        orders, regions = self._get("orders"), self._get("regions")
        self._require(
            orders, ["Order_ID", "Region_ID", "Fulfillment_Status"], "Orders"
        )
        self._require(regions, ["Region_ID", "Region_Name"], "Regions")

        orders, regions = self._normalise_join_keys(orders, regions, "Region_ID")
        mapping = regions[["Region_ID", "Region_Name"]].drop_duplicates("Region_ID")
        data = orders.merge(
            mapping, on="Region_ID", how="left", validate="many_to_one"
        )
        data["Region_Name"] = data["Region_Name"].fillna(data["Region_ID"])
        return self._fulfillment_rates(data, ["Region_Name"])

    def analyze_suppliers(self) -> pd.DataFrame:
        orders, suppliers = self._get("orders"), self._get("suppliers")
        self._require(
            orders, ["Order_ID", "Supplier_ID", "Fulfillment_Status"], "Orders"
        )
        self._require(
            suppliers, ["Supplier_ID", "Supplier_Name"], "Suppliers"
        )

        orders, suppliers = self._normalise_join_keys(orders, suppliers, "Supplier_ID")
        summary = self._fulfillment_rates(orders, ["Supplier_ID"])
        return summary.merge(
            suppliers.drop_duplicates("Supplier_ID"),
            on="Supplier_ID",
            how="left",
            validate="many_to_one",
        ).sort_values(
            ["Unfulfilled_Rate_Pct", "Unfulfilled_Orders"],
            ascending=[False, False],
        ).reset_index(drop=True)

    def analyze_warehouses(self) -> pd.DataFrame:
        orders, warehouses = self._get("orders"), self._get("warehouses")
        self._require(
            orders, ["Order_ID", "Warehouse_ID", "Fulfillment_Status"], "Orders"
        )
        self._require(
            warehouses, ["Warehouse_ID", "Warehouse_Name"], "Warehouses"
        )

        orders, warehouses = self._normalise_join_keys(
            orders, warehouses, "Warehouse_ID"
        )
        summary = self._fulfillment_rates(orders, ["Warehouse_ID"])
        return summary.merge(
            warehouses.drop_duplicates("Warehouse_ID"),
            on="Warehouse_ID",
            how="left",
            validate="many_to_one",
        ).sort_values(
            ["Unfulfilled_Rate_Pct", "Unfulfilled_Orders"],
            ascending=[False, False],
        ).reset_index(drop=True)

    def analyze_transport(self) -> pd.DataFrame:
        shipments = self._get("shipments")
        self._require(
            shipments,
            ["Shipment_ID", "Transport_Mode", "Delivery_Status"],
            "Shipments",
        )

        status = shipments["Delivery_Status"].astype("string").str.strip().str.casefold()

        # Use explicit status classification. Do not mark every non-delivered
        # shipment as an exception, and do not use broad substring matching.
        exception_labels = self.EXCEPTION_LABELS
        delivered_labels = self.DELIVERED_LABELS
        in_transit_labels = self.IN_TRANSIT_LABELS

        shipments["_status_norm"] = status
        shipments["_exception"] = status.isin(exception_labels)
        shipments["_delivered"] = status.isin(delivered_labels)
        shipments["_in_transit"] = status.isin(in_transit_labels)
        shipments["_unknown_status"] = ~(
            shipments["_exception"]
            | shipments["_delivered"]
            | shipments["_in_transit"]
        )

        result = (
            shipments.groupby("Transport_Mode", dropna=False)
            .agg(
                Total_Shipments=("Shipment_ID", "size"),
                Exception_Shipments=("_exception", "sum"),
                Delivered_Shipments=("_delivered", "sum"),
                In_Transit_Shipments=("_in_transit", "sum"),
                Unknown_Status_Shipments=("_unknown_status", "sum"),
            )
            .reset_index()
        )

        denominator = result["Total_Shipments"].where(result["Total_Shipments"].gt(0))
        result["Exception_Rate_Pct"] = (
            result["Exception_Shipments"].div(denominator).mul(100).fillna(0).round(2)
        )

        if {"Ship_Date", "Delivery_Date"}.issubset(shipments.columns):
            shipments["Ship_Date"] = pd.to_datetime(
                shipments["Ship_Date"], errors="coerce"
            )
            shipments["Delivery_Date"] = pd.to_datetime(
                shipments["Delivery_Date"], errors="coerce"
            )
            shipments["_transit_days"] = (
                shipments["Delivery_Date"] - shipments["Ship_Date"]
            ).dt.total_seconds() / 86400
            transit = (
                shipments.groupby("Transport_Mode", dropna=False)["_transit_days"]
                .mean()
                .reset_index(name="Average_Transit_Days")
            )
            result = result.merge(transit, on="Transport_Mode", how="left")

        return result.sort_values(
            ["Exception_Rate_Pct", "Exception_Shipments"],
            ascending=[False, False],
        ).reset_index(drop=True)


    def analyze_warehouse_drivers(self) -> pd.DataFrame:
        """Compare warehouse fulfillment with available capacity, supplier, inventory and shipment indicators."""
        orders = self._get("orders")
        warehouses = self._get("warehouses")
        self._require(
            orders,
            ["Order_ID", "Warehouse_ID", "Fulfillment_Status"],
            "Orders",
        )
        self._require(
            warehouses,
            ["Warehouse_ID", "Warehouse_Name"],
            "Warehouses",
        )

        orders, warehouses = self._normalise_join_keys(orders, warehouses, "Warehouse_ID")
        orders["Fulfillment_Status"] = (
            orders["Fulfillment_Status"].astype("string").str.strip().str.casefold()
        )
        orders["_unfulfilled"] = orders["Fulfillment_Status"].isin(["delayed", "pending"])

        base = orders.groupby("Warehouse_ID", dropna=False).agg(
            Total_Orders=("Order_ID", "size"),
            Unfulfilled_Orders=("_unfulfilled", "sum"),
        ).reset_index()
        base["Unfulfilled_Rate_Pct"] = (
            base["Unfulfilled_Orders"].div(base["Total_Orders"].where(base["Total_Orders"].gt(0)))
            .mul(100).fillna(0).round(2)
        )
        result = base.merge(
            warehouses.drop_duplicates("Warehouse_ID"),
            on="Warehouse_ID", how="left", validate="many_to_one"
        )

        # Supplier metrics are weighted by the warehouse's actual order mix.
        if "Supplier_ID" in orders.columns and "suppliers" in self.datasets:
            suppliers = self._get("suppliers")
            if {"Supplier_ID", "Reliability_Score", "Lead_Time_Days"}.intersection(suppliers.columns):
                supplier_cols = ["Supplier_ID"] + [
                    c for c in ["Reliability_Score", "Lead_Time_Days"] if c in suppliers.columns
                ]
                order_supplier = orders[["Warehouse_ID", "Order_ID", "Supplier_ID"]].copy()
                order_supplier, suppliers = self._normalise_join_keys(
                    order_supplier, suppliers[supplier_cols].drop_duplicates("Supplier_ID"), "Supplier_ID"
                )
                linked = order_supplier.merge(
                    suppliers, on="Supplier_ID", how="left", validate="many_to_one"
                )
                agg = {}
                for col in ["Reliability_Score", "Lead_Time_Days"]:
                    if col in linked.columns:
                        linked[col] = pd.to_numeric(linked[col], errors="coerce")
                        agg[col] = (col, "mean")
                if agg:
                    supplier_metrics = linked.groupby("Warehouse_ID", dropna=False).agg(**{
                        f"Avg_{col}": spec for col, spec in agg.items()
                    }).reset_index()
                    result = result.merge(
                        supplier_metrics, on="Warehouse_ID", how="left", validate="one_to_one"
                    )

        # Inventory exceptions are warehouse-specific; this does not prove a stockout.
        if "inventory" in self.datasets:
            inventory = self._get("inventory")
            if {"Warehouse_ID", "Stock_Level", "Reorder_Point"}.issubset(inventory.columns):
                inventory, _ = self._normalise_join_keys(
                    inventory, inventory[["Warehouse_ID"]].drop_duplicates(), "Warehouse_ID"
                )
                inventory["Stock_Level"] = pd.to_numeric(inventory["Stock_Level"], errors="coerce")
                inventory["Reorder_Point"] = pd.to_numeric(inventory["Reorder_Point"], errors="coerce")
                inventory["_below_reorder"] = (
                    inventory["Stock_Level"].notna()
                    & inventory["Reorder_Point"].notna()
                    & inventory["Stock_Level"].lt(inventory["Reorder_Point"])
                )
                inv_metrics = inventory.groupby("Warehouse_ID", dropna=False).agg(
                    Inventory_Records=("Warehouse_ID", "size"),
                    Inventory_Below_Reorder=("_below_reorder", "sum"),
                ).reset_index()
                result = result.merge(
                    inv_metrics, on="Warehouse_ID", how="left", validate="one_to_one"
                )

        # Attach shipment results to orders before grouping by warehouse.
        if "shipments" in self.datasets and "Order_ID" in orders.columns:
            shipments = self._get("shipments")
            if {"Order_ID", "Delivery_Status"}.issubset(shipments.columns):
                shipment_work = shipments[["Order_ID", "Delivery_Status"]].copy()
                orders_ship, shipment_work = self._normalise_join_keys(
                    orders[["Order_ID", "Warehouse_ID"]], shipment_work, "Order_ID"
                )
                status = shipment_work["Delivery_Status"].astype("string").str.strip().str.casefold()
                exception_labels = {
                    "delayed", "delay", "late", "exception", "delivery exception",
                    "failed", "failed delivery", "returned", "lost", "damaged",
                }
                shipment_work["_shipment_exception"] = status.isin(exception_labels)
                per_order = shipment_work.groupby("Order_ID", dropna=False).agg(
                    Shipment_Records=("Order_ID", "size"),
                    Shipment_Exception=(" _shipment_exception".strip(), "max"),
                ).reset_index()
                linked_shipments = orders_ship.merge(
                    per_order, on="Order_ID", how="left", validate="one_to_one"
                )
                linked_shipments["_has_shipment"] = linked_shipments["Shipment_Records"].notna()
                linked_shipments["_shipment_exception"] = (
                    linked_shipments["Shipment_Exception"].fillna(False).astype(bool)
                )
                ship_metrics = linked_shipments.groupby("Warehouse_ID", dropna=False).agg(
                    Orders_With_Shipments=("_has_shipment", "sum"),
                    Orders_With_Shipment_Exception=("_shipment_exception", "sum"),
                ).reset_index()
                ship_metrics["Shipment_Exception_Rate_Pct"] = (
                    ship_metrics["Orders_With_Shipment_Exception"]
                    .div(ship_metrics["Orders_With_Shipments"].where(
                        ship_metrics["Orders_With_Shipments"].gt(0)
                    )).mul(100).fillna(0).round(2)
                )
                result = result.merge(
                    ship_metrics, on="Warehouse_ID", how="left", validate="one_to_one"
                )

        result = result.sort_values(
            ["Unfulfilled_Rate_Pct", "Unfulfilled_Orders"], ascending=[False, False]
        ).reset_index(drop=True)
        return result

    def run_analysis(self) -> dict[str, Any]:
        """Run the analyses and return evidence, findings, recommendations and QA notes."""
        jobs = {
            "regional_performance": self.analyze_regions,
            "supplier_performance": self.analyze_suppliers,
            "warehouse_performance": self.analyze_warehouses,
            "transport_performance": self.analyze_transport,
            "warehouse_driver_comparison": self.analyze_warehouse_drivers,
        }

        evidence: dict[str, pd.DataFrame] = {}
        errors: list[str] = []
        for name, job in jobs.items():
            try:
                evidence[name] = job()
            except (ValueError, KeyError, TypeError, pd.errors.MergeError) as exc:
                evidence[name] = pd.DataFrame()
                errors.append(f"{name}: {exc}")

        findings: list[str] = []
        recommendations: list[str] = []

        regions = evidence["regional_performance"]
        if not regions.empty:
            row = regions.iloc[0]
            findings.append(
                f"Region {row['Region_Name']} has the highest observed unfulfilled-order "
                f"rate ({row['Unfulfilled_Rate_Pct']:.2f}%; "
                f"{int(row['Unfulfilled_Orders'])} of {int(row['Total_Orders'])} orders)."
            )
            recommendations.append(
                f"Review delayed and pending orders in {row['Region_Name']}; compare "
                "warehouse capacity, product mix and order timing before assigning a cause."
            )

        suppliers = evidence["supplier_performance"]
        if not suppliers.empty:
            row = suppliers.iloc[0]
            supplier_name = row.get("Supplier_Name", row.get("Supplier_ID", "Unknown supplier"))
            findings.append(
                f"Supplier {supplier_name} has the highest observed unfulfilled-order rate "
                f"({row['Unfulfilled_Rate_Pct']:.2f}%; "
                f"{int(row['Unfulfilled_Orders'])} of {int(row['Total_Orders'])} orders)."
            )
            details = []
            if "Reliability_Score" in suppliers.columns:
                details.append("reliability score")
            if "Lead_Time_Days" in suppliers.columns:
                details.append("lead time")
            details_text = " and ".join(details) if details else "service commitments"
            recommendations.append(
                f"Review {supplier_name}'s {details_text} alongside affected orders. "
                "This comparison does not establish causation."
            )

        warehouses = evidence["warehouse_performance"]
        if not warehouses.empty:
            row = warehouses.iloc[0]
            warehouse_name = row.get("Warehouse_Name", row.get("Warehouse_ID", "Unknown warehouse"))
            findings.append(
                f"Warehouse {warehouse_name} has the highest observed unfulfilled-order "
                f"rate ({row['Unfulfilled_Rate_Pct']:.2f}%; "
                f"{int(row['Unfulfilled_Orders'])} of {int(row['Total_Orders'])} orders)."
            )
            recommendations.append(
                f"Check backlog, utilization and capacity at {warehouse_name}; validate "
                "against order timing before assigning a cause."
            )

        driver_comparison = evidence.get("warehouse_driver_comparison", pd.DataFrame())
        if not driver_comparison.empty:
            north_mask = (
                driver_comparison.get("Warehouse_Name", pd.Series("", index=driver_comparison.index))
                .astype("string").str.strip().str.casefold().eq("north hub")
            )
            if north_mask.any():
                north = driver_comparison.loc[north_mask].iloc[0]
                details = [
                    f"North Hub's unfulfilled-order rate is {float(north['Unfulfilled_Rate_Pct']):.2f}% "
                    f"({int(north['Unfulfilled_Orders'])} of {int(north['Total_Orders'])} orders)."
                ]
                if pd.notna(north.get("Capacity")):
                    details.append(f"Recorded capacity: {north['Capacity']}.")
                if pd.notna(north.get("Utilization")):
                    details.append(f"Recorded utilization: {north['Utilization']}.")
                if pd.notna(north.get("Avg_Reliability_Score")):
                    details.append(f"Average reliability score across its linked supplier orders: {float(north['Avg_Reliability_Score']):.2f}.")
                if pd.notna(north.get("Avg_Lead_Time_Days")):
                    details.append(f"Average lead time across its linked supplier orders: {float(north['Avg_Lead_Time_Days']):.2f} days.")
                if pd.notna(north.get("Inventory_Below_Reorder")):
                    details.append(f"{int(north['Inventory_Below_Reorder'])} inventory records at this warehouse are below reorder point.")
                if pd.notna(north.get("Shipment_Exception_Rate_Pct")):
                    details.append(f"Shipment exception rate among linked orders with shipment records: {float(north['Shipment_Exception_Rate_Pct']):.2f}%.")
                findings.append("Warehouse driver evidence for North Hub: " + " ".join(details))
                recommendations.append(
                    "Compare North Hub's driver metrics with other warehouses and investigate order-level timing. "
                    "These are associations, not proof that any one factor caused unfulfilled orders."
                )

        transport = evidence["transport_performance"]
        if not transport.empty:
            row = transport.iloc[0]
            findings.append(
                f"Transport mode {row['Transport_Mode']} has the highest observed "
                f"shipment-exception rate ({row['Exception_Rate_Pct']:.2f}%; "
                f"{int(row['Exception_Shipments'])} of {int(row['Total_Shipments'])} shipments)."
            )
            recommendations.append(
                f"Review routes, carrier handoffs and shipment dates for "
                f"{row['Transport_Mode']}; verify the status classification before "
                "attributing exceptions to the transport mode."
            )

        # Data quality diagnostics help catch filtered inputs or unrecognized statuses.
        orders = self._get("orders")
        if not orders.empty and "Fulfillment_Status" in orders.columns:
            status_counts = (
                orders["Fulfillment_Status"].astype("string").str.strip().str.casefold()
                .value_counts(dropna=False).to_dict()
            )
            total_orders = len(orders)
            known = sum(
                int(status_counts.get(label, 0))
                for label in ("fulfilled", "delayed", "pending")
            )
            if total_orders != known:
                errors.append(
                    f"Orders data quality: {total_orders - known} of {total_orders} rows "
                    "have statuses other than Fulfilled, Delayed or Pending."
                )
            for key in ("regional_performance", "warehouse_performance"):
                frame = evidence.get(key, pd.DataFrame())
                if not frame.empty:
                    group_total = int(frame["Total_Orders"].sum())
                    if group_total != total_orders:
                        errors.append(
                            f"{key} coverage check failed: groups total {group_total:,} "
                            f"orders but the input Orders dataset contains {total_orders:,}. "
                            "Check for duplicate/lost rows or a pre-filtered dataset."
                        )

        shipments = self._get("shipments")
        if not shipments.empty and "Delivery_Status" in shipments.columns:
            raw_statuses = (
                shipments["Delivery_Status"].astype("string").str.strip().str.casefold()
            )
            recognized_labels = (
                self.EXCEPTION_LABELS
                | self.DELIVERED_LABELS
                | self.IN_TRANSIT_LABELS
            )
            unknown = ~raw_statuses.isin(recognized_labels)
            if unknown.any():
                labels = sorted(raw_statuses[unknown].dropna().unique().tolist())
                errors.append(
                    "Unclassified Delivery_Status values were excluded from exception "
                    f"counts: {labels}. Review these labels and update the explicit status map."
                )

        completed = sum(not frame.empty for frame in evidence.values())
        summary = f"Completed {completed} of {len(jobs)} operational comparisons."
        if errors:
            summary += f" Found {len(errors)} data-quality or analysis warning(s); inspect errors."
        if not findings:
            summary += " No findings could be generated from the available columns."

        return {
            "title": "SUPPLYSCOPE Root Cause Analysis",
            "summary": summary,
            "findings": findings,
            "recommendations": recommendations,
            "evidence": evidence,
            "methodology": [
                "Unfulfilled orders are Fulfillment_Status values Delayed or Pending.",
                "Unfulfilled rates use all orders in each group as the denominator.",
                "Fulfilled, delayed, pending and other statuses are counted separately.",
                "Shipment exceptions use explicit status labels; unrecognized labels are flagged.",
                "Region and warehouse group totals are checked against the full Orders row count.",
                "Comparisons are observational and do not prove causation.",
            ],
            "errors": errors,
        }
