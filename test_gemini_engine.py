from Dataset.gemini_query_engine import GeminiQueryEngine


engine = GeminiQueryEngine()


questions = [
    "Which region has the highest revenue?",
    "Which suppliers have the most unfulfilled orders?",
    "Which products generate the highest revenue?"
]


for question in questions:

    print("\n")
    print("=" * 70)
    print("QUESTION:")
    print(question)
    print("=" * 70)

    try:

        response = engine.ask(
            question
        )

        print("\nANSWER:")
        print(response["answer"])

    except Exception as e:

        print("\nERROR:")
        print(type(e).__name__)
        print(str(e))