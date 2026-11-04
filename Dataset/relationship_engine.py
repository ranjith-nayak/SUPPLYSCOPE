import pandas as pd
from collections import deque

from .data_manager import SupplyScopeData


class SupplyScopeRelationships:

    def __init__(self, data):

        self.data = data
        self.datasets = data.get_datasets()

        # =====================================================
        # SUPPLYSCOPE DATA RELATIONSHIPS
        # =====================================================

        self.relationships = {

            "orders": {

                "products": {
                    "left_key": "Product_ID",
                    "right_key": "Product_ID"
                },

                "suppliers": {
                    "left_key": "Supplier_ID",
                    "right_key": "Supplier_ID"
                },

                "warehouses": {
                    "left_key": "Warehouse_ID",
                    "right_key": "Warehouse_ID"
                },

                "regions": {
                    "left_key": "Region_ID",
                    "right_key": "Region_ID"
                },

                "shipments": {
                    "left_key": "Order_ID",
                    "right_key": "Order_ID"
                }
            },

            "inventory": {

                "products": {
                    "left_key": "Product_ID",
                    "right_key": "Product_ID"
                },

                "warehouses": {
                    "left_key": "Warehouse_ID",
                    "right_key": "Warehouse_ID"
                }
            },

            "demand_forecast": {

                "products": {
                    "left_key": "Product_ID",
                    "right_key": "Product_ID"
                }
            }
        }

    # =========================================================
    # SHOW RELATIONSHIPS
    # =========================================================

    def show_relationships(self):

        print("\n")
        print("=" * 70)
        print("SUPPLYSCOPE RELATIONSHIPS")
        print("=" * 70)

        for dataset, relations in self.relationships.items():

            print(f"\n{dataset.upper()}")

            for target, keys in relations.items():

                print(
                    f"  └── {target}"
                    f" ({keys['left_key']} → "
                    f"{keys['right_key']})"
                )

    # =========================================================
    # CHECK WHETHER RELATIONSHIP EXISTS
    # =========================================================

    def has_direct_relationship(
        self,
        source,
        target
    ):

        return (
            source in self.relationships
            and target in self.relationships[source]
        )

    # =========================================================
    # GET DIRECT RELATIONSHIP
    # =========================================================

    def get_relationship(
        self,
        source,
        target
    ):

        if self.has_direct_relationship(
            source,
            target
        ):

            return self.relationships[
                source
            ][target]

        # Check reverse direction

        if self.has_direct_relationship(
            target,
            source
        ):

            relationship = self.relationships[
                target
            ][source]

            return {
                "left_key": relationship["right_key"],
                "right_key": relationship["left_key"]
            }

        raise ValueError(
            f"No direct relationship between "
            f"{source} and {target}"
        )

    # =========================================================
    # FIND RELATIONSHIP PATH
    # =========================================================

    def find_path(
        self,
        source,
        target
    ):

        source = source.lower()
        target = target.lower()

        if source not in self.datasets:

            raise ValueError(
                f"Unknown dataset: {source}"
            )

        if target not in self.datasets:

            raise ValueError(
                f"Unknown dataset: {target}"
            )

        # Same dataset

        if source == target:

            return [source]

        # Breadth-first search

        queue = deque()

        queue.append(
            [source]
        )

        visited = {
            source
        }

        while queue:

            path = queue.popleft()

            current = path[-1]

            # Direct relationships

            neighbours = self.relationships.get(
                current,
                {}
            )

            for neighbour in neighbours:

                if neighbour in visited:
                    continue

                new_path = path + [
                    neighbour
                ]

                if neighbour == target:

                    return new_path

                visited.add(
                    neighbour
                )

                queue.append(
                    new_path
                )

        raise ValueError(
            f"No relationship path found "
            f"between {source} and {target}"
        )

    # =========================================================
    # JOIN TWO DATASETS
    # =========================================================

    def join_two(
        self,
        left_dataset,
        right_dataset,
        how="left"
    ):

        left_df = self.datasets[
            left_dataset
        ].copy()

        right_df = self.datasets[
            right_dataset
        ].copy()

        relationship = self.get_relationship(
            left_dataset,
            right_dataset
        )

        left_key = relationship[
            "left_key"
        ]

        right_key = relationship[
            "right_key"
        ]

        if left_key not in left_df.columns:

            raise ValueError(
                f"{left_key} not found in "
                f"{left_dataset}"
            )

        if right_key not in right_df.columns:

            raise ValueError(
                f"{right_key} not found in "
                f"{right_dataset}"
            )

        result = pd.merge(
            left_df,
            right_df,
            left_on=left_key,
            right_on=right_key,
            how=how,
            suffixes=(
                "",
                f"_{right_dataset}"
            )
        )

        return result

    # =========================================================
    # JOIN ALONG A PATH
    # =========================================================

    def join_path(
        self,
        path,
        how="left"
    ):

        if len(path) < 2:

            return self.datasets[
                path[0]
            ].copy()

        result = self.datasets[
            path[0]
        ].copy()

        current_dataset = path[0]

        for next_dataset in path[1:]:

            relationship = self.get_relationship(
                current_dataset,
                next_dataset
            )

            left_key = relationship[
                "left_key"
            ]

            right_key = relationship[
                "right_key"
            ]

            right_df = self.datasets[
                next_dataset
            ].copy()

            result = pd.merge(
                result,
                right_df,
                left_on=left_key,
                right_on=right_key,
                how=how,
                suffixes=(
                    "",
                    f"_{next_dataset}"
                )
            )

            current_dataset = next_dataset

        return result

    # =========================================================
    # JOIN SOURCE TO TARGET AUTOMATICALLY
    # =========================================================

    def join_to(
        self,
        source,
        target,
        how="left"
    ):

        path = self.find_path(
            source,
            target
        )

        print(
            f"\nRelationship path: "
            f"{' → '.join(path)}"
        )

        return self.join_path(
            path,
            how
        )

# =========================================================
# JOIN DATASET TO EXISTING DATAFRAME
# =========================================================

    def join_dataframe(
        self,
        df,
        source_dataset,
        target_dataset,
        how="left"
    ):

        relationship = self.get_relationship(
            source_dataset,
            target_dataset
        )

        left_key = relationship["left_key"]
        right_key = relationship["right_key"]

        right_df = self.datasets[
            target_dataset
        ].copy()

        if left_key not in df.columns:

            raise ValueError(
                f"{left_key} not found in "
                f"current dataframe."
            )

        if right_key not in right_df.columns:

            raise ValueError(
                f"{right_key} not found in "
                f"{target_dataset}."
            )

        result = pd.merge(
            df,
            right_df,
            left_on=left_key,
            right_on=right_key,
            how=how,
            suffixes=(
                "",
                f"_{target_dataset}"
            )
        )

        return result
    # =========================================================
    # FIND WHICH DATASET CONTAINS A COLUMN
    # =========================================================

    def find_column_datasets(
        self,
        column
    ):

        matches = []

        for dataset_name, df in self.datasets.items():

            for existing_column in df.columns:

                if existing_column.lower() == column.lower():

                    matches.append({
                        "dataset": dataset_name,
                        "column": existing_column
                    })

        return matches


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    # ---------------------------------------------------------
    # LOAD DATA
    # ---------------------------------------------------------

    data = SupplyScopeData()

    data.load_all()

    data.clean_all()

    # ---------------------------------------------------------
    # CREATE RELATIONSHIP ENGINE
    # ---------------------------------------------------------

    relationships = SupplyScopeRelationships(
        data
    )

    # ---------------------------------------------------------
    # SHOW RELATIONSHIPS
    # ---------------------------------------------------------

    relationships.show_relationships()

    # ---------------------------------------------------------
    # TEST 1
    # ---------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST 1: ORDERS → REGIONS")
    print("=" * 70)

    path = relationships.find_path(
        "orders",
        "regions"
    )

    print(
        "Path:",
        " → ".join(path)
    )

    # ---------------------------------------------------------
    # TEST 2
    # ---------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST 2: ORDERS → PRODUCTS")
    print("=" * 70)

    path = relationships.find_path(
        "orders",
        "products"
    )

    print(
        "Path:",
        " → ".join(path)
    )

    # ---------------------------------------------------------
    # TEST 3
    # ---------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST 3: JOIN ORDERS WITH REGIONS")
    print("=" * 70)

    orders_regions = relationships.join_to(
        "orders",
        "regions"
    )

    print(
        "\nJoined shape:",
        orders_regions.shape
    )

    print(
        "\nJoined columns:"
    )

    print(
        list(
            orders_regions.columns
        )
    )

    print(
        "\nSample:"
    )

    print(
        orders_regions[
            [
                "Order_ID",
                "Region_ID",
                "Region_Name"
            ]
        ].head(5).to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # TEST 4
    # ---------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST 4: JOIN ORDERS WITH PRODUCTS")
    print("=" * 70)

    orders_products = relationships.join_to(
        "orders",
        "products"
    )

    print(
        "\nJoined shape:",
        orders_products.shape
    )

    print(
        "\nSample:"
    )

    print(
        orders_products[
            [
                "Order_ID",
                "Product_ID",
                "Product_Name",
                "Category",
                "Revenue"
            ]
        ].head(5).to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # TEST 5
    # ---------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST 5: COLUMN SEARCH")
    print("=" * 70)

    print(
        "\nDatasets containing "
        "'Product_ID':"
    )

    print(
        relationships.find_column_datasets(
            "Product_ID"
        )
    )
