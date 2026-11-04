import pandas as pd


class SupplyScopeResultResolver:

    def __init__(self, data):
        self.data = data
        self.datasets = data.get_datasets()

    def resolve_ids(self, result):
        """
        Convert technical IDs into human-readable business names.
        """

        if not result:
            return result

        if result.get("type") != "table":
            return result

        df = result.get("data")

        if df is None or not isinstance(df, pd.DataFrame):
            return result

        df = df.copy()

        # --------------------------------------------------
        # REGION
        # --------------------------------------------------

        if "Region_ID" in df.columns:

            regions = self.datasets.get("regions")

            if regions is not None:

                mapping = dict(
                    zip(
                        regions["Region_ID"],
                        regions["Region_Name"]
                    )
                )

                df["Region_Name"] = (
                    df["Region_ID"]
                    .map(mapping)
                    .fillna(df["Region_ID"])
                )

                df = self._move_name_next_to_id(
                    df,
                    "Region_ID",
                    "Region_Name"
                )

        # --------------------------------------------------
        # PRODUCT
        # --------------------------------------------------

        if "Product_ID" in df.columns:

            products = self.datasets.get("products")

            if products is not None:

                mapping = dict(
                    zip(
                        products["Product_ID"],
                        products["Product_Name"]
                    )
                )

                df["Product_Name"] = (
                    df["Product_ID"]
                    .map(mapping)
                    .fillna(df["Product_ID"])
                )

                df = self._move_name_next_to_id(
                    df,
                    "Product_ID",
                    "Product_Name"
                )

        # --------------------------------------------------
        # SUPPLIER
        # --------------------------------------------------

        if "Supplier_ID" in df.columns:

            suppliers = self.datasets.get("suppliers")

            if suppliers is not None:

                mapping = dict(
                    zip(
                        suppliers["Supplier_ID"],
                        suppliers["Supplier_Name"]
                    )
                )

                df["Supplier_Name"] = (
                    df["Supplier_ID"]
                    .map(mapping)
                    .fillna(df["Supplier_ID"])
                )

                df = self._move_name_next_to_id(
                    df,
                    "Supplier_ID",
                    "Supplier_Name"
                )

        # --------------------------------------------------
        # WAREHOUSE
        # --------------------------------------------------

        if "Warehouse_ID" in df.columns:

            warehouses = self.datasets.get("warehouses")

            if warehouses is not None:

                mapping = dict(
                    zip(
                        warehouses["Warehouse_ID"],
                        warehouses["Warehouse_Name"]
                    )
                )

                df["Warehouse_Name"] = (
                    df["Warehouse_ID"]
                    .map(mapping)
                    .fillna(df["Warehouse_ID"])
                )

                df = self._move_name_next_to_id(
                    df,
                    "Warehouse_ID",
                    "Warehouse_Name"
                )

        result["data"] = df

        return result

    def _move_name_next_to_id(
        self,
        df,
        id_column,
        name_column
    ):
        """
        Place the readable name immediately
        after its corresponding ID.
        """

        columns = list(df.columns)

        if name_column in columns:
            columns.remove(name_column)

        id_index = columns.index(id_column)

        columns.insert(
            id_index + 1,
            name_column
        )

        return df[columns]