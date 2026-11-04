from .data_manager import SupplyScopeData
from .nl_query_planner import NaturalLanguageQueryPlanner
from .query_executor import SupplyScopeQueryExecutor


# =============================================================
# LOAD DATA
# =============================================================

data = SupplyScopeData()

data.load_all()
data.clean_all()


# =============================================================
# CREATE COMPONENTS
# =============================================================

planner = NaturalLanguageQueryPlanner(data)
executor = SupplyScopeQueryExecutor(data)


# =============================================================
# TEST QUESTIONS
# =============================================================

questions = [

    "How many orders are there?",

    "How many fulfilled orders are there?",

    "How many pending orders are there?",

    "How many orders are in the East region?",

    "How many fulfilled orders are in South?",

    "What is the total revenue?",

    "What is the total quantity?",

    "What is the average revenue?",

    "What is the highest revenue?",

    "What is the lowest revenue?",

    "Show orders by region",

    "Show revenue by region",

    "Show quantity by region",

    "Show orders by product",

    "Show revenue by product",

    "Show orders by supplier",

    "Show revenue by supplier",

    "Show orders by warehouse",

    "Show revenue by warehouse",

    "Show orders by fulfillment status",

    "What are the top 5 products by revenue?",

    "What are the bottom 5 products by revenue?",

    "Show the top 10 orders by revenue",

    "Show monthly revenue",

    "Show monthly orders",

]


# =============================================================
# RUN TESTS
# =============================================================

print("\n")
print("=" * 90)
print("SUPPLYSCOPE ORDERS EXECUTION TEST")
print("=" * 90)


passed = 0
failed = 0


for number, question in enumerate(
    questions,
    start=1
):

    print("\n")
    print("-" * 90)
    print(f"TEST {number}: {question}")
    print("-" * 90)

    try:

        # -----------------------------------------------------
        # PLAN
        # -----------------------------------------------------

        planned = planner.plan(question)

        query = planned["query"]

        print("\nQUERY:")
        print(query)

        # -----------------------------------------------------
        # EXECUTE
        # -----------------------------------------------------

        result = executor.execute(query)

        print("\nRESULT:")

        if result["type"] == "scalar":

            print(
                result.get("value")
            )

        elif result["type"] == "table":

            print(
                result["data"].head(10).to_string(
                    index=False
                )
            )

        elif result["type"] == "comparison":

            print(
                result.get("data")
            )

        else:

            print(result)

        passed += 1

        print("\nSTATUS: PASS")

    except Exception as e:

        failed += 1

        print("\nSTATUS: FAIL")

        print(
            "ERROR:",
            str(e)
        )


# =============================================================
# SUMMARY
# =============================================================

print("\n")
print("=" * 90)
print("TEST SUMMARY")
print("=" * 90)

print(
    f"TOTAL : {len(questions)}"
)

print(
    f"PASSED: {passed}"
)

print(
    f"FAILED: {failed}"
)

print("=" * 90)