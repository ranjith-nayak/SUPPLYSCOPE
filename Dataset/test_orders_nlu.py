from Dataset.data_manager import SupplyScopeData
from Dataset.nl_query_planner import NaturalLanguageQueryPlanner


data = SupplyScopeData()

data.load_all()
data.clean_all()

planner = NaturalLanguageQueryPlanner(data)


questions = [

    "How many orders are there?",

    "What is the total revenue?",

    "How many fulfilled orders are there?",

    "How many orders are in the East region?",

    "How many fulfilled orders are in South?",

    "What is the average revenue?",

    "What is the highest revenue?",

    "What is the lowest revenue?",

    "Show orders by region",

    "Show orders by product",

    "Show orders by supplier",

    "Show orders by warehouse",

    "Show orders by fulfillment status",

    "What are the top 5 products by revenue?",

    "What are the bottom 5 products by revenue?",

    "Show the top 10 orders by revenue",

    "Show the lowest 10 orders by revenue",

    "What is the total quantity sold?",

    "What is the average quantity?",

    "Show monthly revenue",

    "Show monthly orders",

    "Show revenue by region",

    "Show quantity by region",

    "Compare orders by region",

    "Compare fulfillment status",

]


print("\n")
print("=" * 80)
print("SUPPLYSCOPE ORDERS NLU TEST")
print("=" * 80)


for number, question in enumerate(
    questions,
    start=1
):

    print("\n")
    print("-" * 80)
    print(f"TEST {number}")
    print(f"QUESTION: {question}")
    print("-" * 80)

    try:

        result = planner.plan(question)

        print("DATASET :", result["query"]["dataset"])
        print("OPERATION:", result["query"]["operation"])
        print("COLUMN   :", result["query"].get("column"))
        print("GROUP BY :", result["query"].get("group_by"))
        print("SORT BY  :", result["query"].get("sort_by"))
        print("LIMIT    :", result["query"].get("limit"))
        print("FILTERS  :", result["query"].get("filters"))

    except Exception as e:

        print("ERROR:", e)


print("\n")
print("=" * 80)
print("NLU TEST COMPLETE")
print("=" * 80)