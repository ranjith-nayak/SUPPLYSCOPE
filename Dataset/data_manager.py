from pathlib import Path

import pandas as pd


class SupplyScopeData:
    """Load, clean, and provide access to SupplyScope CSV datasets."""

    def __init__(self):
        # Dataset folder = folder where this Python file is located
        self.data_folder = Path(__file__).parent

        # DataFrames
        self.orders = None
        self.products = None
        self.suppliers = None
        self.inventory = None
        self.shipments = None
        self.warehouses = None
        self.regions = None
        self.demand_forecast = None

    # =========================================================
    # LOAD ALL DATASETS
    # =========================================================
    def load_all(self):
        print("\n" + "=" * 70)
        print("LOADING SUPPLYSCOPE DATA")
        print("=" * 70)

        self.orders = self._load_csv("Orders.csv")
        self.products = self._load_csv("Products.csv")
        self.suppliers = self._load_csv("Suppliers.csv")
        self.inventory = self._load_csv("Inventory.csv")
        self.shipments = self._load_csv("Shipments.csv")
        self.warehouses = self._load_csv("Warehouses.csv")
        self.regions = self._load_csv("Regions.csv")
        self.demand_forecast = self._load_csv("Demand_Forecast.csv")

        print("\nAll datasets loaded successfully.")

    # =========================================================
    # LOAD SINGLE CSV
    # =========================================================
    def _load_csv(self, filename):
        file_path = self.data_folder / filename

        if not file_path.exists():
            raise FileNotFoundError(f"\nDataset not found:\n{file_path}")

        try:
            df = pd.read_csv(file_path)
            print(
                f"✓ {filename:<25} "
                f"{len(df):>8,} rows × "
                f"{len(df.columns)} columns"
            )
            return df
        except Exception as exc:
            raise RuntimeError(f"Could not load {filename}: {exc}") from exc

    # =========================================================
    # CLEAN ALL DATA
    # =========================================================
    def clean_all(self):
        print("\n" + "=" * 70)
        print("CLEANING SUPPLYSCOPE DATA")
        print("=" * 70)

        self._clean_column_names()
        self._clean_text_columns()
        self._convert_dates()
        self._convert_percentages()
        self._convert_numeric_columns()
        self._clean_missing_values()

        print("\nData cleaning completed successfully.")

    # =========================================================
    # CLEAN COLUMN NAMES
    # =========================================================
    def _clean_column_names(self):
        datasets = [
            self.orders,
            self.products,
            self.suppliers,
            self.inventory,
            self.shipments,
            self.warehouses,
            self.regions,
            self.demand_forecast,
        ]

        for df in datasets:
            df.columns = (
                df.columns.str.strip().str.replace(" ", "_", regex=False)
            )

        # Fix known spelling mistakes in source column names.
        self.warehouses.rename(
            columns={"Warehourse_Name": "Warehouse_Name"},
            inplace=True,
        )
        self.demand_forecast.rename(
            columns={"Deamand_Priorty": "Demand_Priority"},
            inplace=True,
        )

        print("✓ Column names cleaned")

    # =========================================================
    # CLEAN TEXT COLUMNS
    # =========================================================
    def _clean_text_columns(self):
        datasets = [
            self.orders,
            self.products,
            self.suppliers,
            self.inventory,
            self.shipments,
            self.warehouses,
            self.regions,
            self.demand_forecast,
        ]

        for df in datasets:
            text_columns = df.select_dtypes(include=["object"]).columns
            for column in text_columns:
                # Preserve actual missing values instead of turning them into "nan".
                df[column] = df[column].map(
                    lambda value: value.strip() if isinstance(value, str) else value
                )

        print("✓ Text fields cleaned")

    # =========================================================
    # CONVERT DATE COLUMNS
    # =========================================================
    def _convert_dates(self):
        # Orders.csv uses DD-MM-YYYY.
        self.orders["Order_Date"] = pd.to_datetime(
            self.orders["Order_Date"],
            format="%d-%m-%Y",
            errors="coerce",
        )

        # Shipments.csv uses YYYY-MM-DD, as confirmed from the original CSV.
        self.shipments["Ship_Date"] = pd.to_datetime(
            self.shipments["Ship_Date"],
            format="%Y-%m-%d",
            errors="coerce",
        )
        self.shipments["Delivery_Date"] = pd.to_datetime(
            self.shipments["Delivery_Date"],
            format="%Y-%m-%d",
            errors="coerce",
        )

        # Demand_Forecast.csv uses abbreviated month and two-digit year.
        self.demand_forecast["Forecast_Month"] = pd.to_datetime(
            self.demand_forecast["Forecast_Month"],
            format="%b-%y",
            errors="coerce",
        )

        print("✓ Date fields converted")

    # =========================================================
    # CONVERT PERCENTAGE COLUMNS
    # =========================================================
    def _convert_percentages(self):
        column = "Forecast_Accuracy"

        if column in self.demand_forecast.columns:
            self.demand_forecast[column] = pd.to_numeric(
                self.demand_forecast[column]
                .astype(str)
                .str.replace("%", "", regex=False)
                .str.strip(),
                errors="coerce",
            )

        print("✓ Percentage fields converted")

    # =========================================================
    # CONVERT NUMERIC COLUMNS
    # =========================================================
    def _convert_numeric_columns(self):
        numeric_columns = {
            "orders": ["Quantity", "Revenue"],
            "products": ["Unit_Cost", "Unit_Price"],
            "suppliers": ["Reliability_Score", "Lead_Time_Days"],
            "inventory": ["Stock_Level", "Reorder_Point"],
            "shipments": ["Shipping_Cost"],
            "warehouses": ["Capacity", "Utilization"],
            "demand_forecast": [
                "Actual_Demand",
                "Forecast_Demand",
                "Forecast_Accuracy",
                "Safety_Stock",
                "Stock_Gap",
            ],
        }

        dataframes = {
            "orders": self.orders,
            "products": self.products,
            "suppliers": self.suppliers,
            "inventory": self.inventory,
            "shipments": self.shipments,
            "warehouses": self.warehouses,
            "demand_forecast": self.demand_forecast,
        }

        for name, columns in numeric_columns.items():
            df = dataframes[name]
            for column in columns:
                if column in df.columns:
                    df[column] = pd.to_numeric(df[column], errors="coerce")

        print("✓ Numeric fields converted")

    # =========================================================
    # CHECK MISSING VALUES
    # =========================================================
    def _clean_missing_values(self):
        datasets = {
            "Orders": self.orders,
            "Products": self.products,
            "Suppliers": self.suppliers,
            "Inventory": self.inventory,
            "Shipments": self.shipments,
            "Warehouses": self.warehouses,
            "Regions": self.regions,
            "Demand Forecast": self.demand_forecast,
        }

        print("\nMissing-value check:")
        for name, df in datasets.items():
            missing = int(df.isna().sum().sum())
            if missing == 0:
                print(f"✓ {name:<20} No missing values")
            else:
                print(f"⚠ {name:<20} {missing:,} missing values")

    # =========================================================
    # DATASET SUMMARY
    # =========================================================
    def summary(self):
        datasets = {
            "Orders": self.orders,
            "Products": self.products,
            "Suppliers": self.suppliers,
            "Inventory": self.inventory,
            "Shipments": self.shipments,
            "Warehouses": self.warehouses,
            "Regions": self.regions,
            "Demand Forecast": self.demand_forecast,
        }

        print("\n" + "=" * 70)
        print("SUPPLYSCOPE DATA SUMMARY")
        print("=" * 70)

        for name, df in datasets.items():
            print(f"\n{name}")
            print("-" * 70)
            print(f"Rows    : {len(df):,}")
            print(f"Columns : {len(df.columns)}")
            for column in df.columns:
                print(f"  • {column:<30}{str(df[column].dtype)}")

    # =========================================================
    # DATASET REGISTRY
    # =========================================================
    def get_datasets(self):
        return {
            "orders": self.orders,
            "products": self.products,
            "suppliers": self.suppliers,
            "inventory": self.inventory,
            "shipments": self.shipments,
            "warehouses": self.warehouses,
            "regions": self.regions,
            "demand_forecast": self.demand_forecast,
        }

    # =========================================================
    # PREVIEW
    # =========================================================
    def preview(self, rows=3):
        print("\n" + "=" * 70)
        print("DATA PREVIEW")
        print("=" * 70)

        for name, df in self.get_datasets().items():
            print(f"\n--- {name.upper()} ---")
            print(df.head(rows))


if __name__ == "__main__":
    supplyscope = SupplyScopeData()
    supplyscope.load_all()
    supplyscope.clean_all()
    supplyscope.summary()
    supplyscope.preview()
