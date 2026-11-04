from .response_generator import SupplyScopeResponseGenerator
from .nl_query_planner import NaturalLanguageQueryPlanner
from .query_executor import SupplyScopeQueryExecutor
from .data_manager import SupplyScopeData


class SupplyScopeChatbot:

    def __init__(self):

        self.data = SupplyScopeData()
        self.data.load_all()
        self.data.clean_all()

        self.planner = NaturalLanguageQueryPlanner(
        self.data
    )

        self.executor = SupplyScopeQueryExecutor(
            self.data
        )

        self.response_generator = SupplyScopeResponseGenerator()

        # Store the previous query
        self.last_query = None

    def ask(self, question):

        # Check whether this looks like a follow-up question
        follow_up_words = [
            "those",
            "these",
            "them",
            "that",
            "this",
            "same",
            "also",
            "were",
            "was",
            "of those",
            "of these"
        ]

        is_follow_up = any(
            word in question.lower()
            for word in follow_up_words
        )

        # Normal question
        if not is_follow_up or self.last_query is None:

            plan = self.planner.plan(question)

            query = plan["query"]

        # Follow-up question
        else:

            query = self._handle_follow_up(
                question,
                self.last_query
            )

        # Execute
        result = self.executor.execute(query)

        # Generate answer
        answer = self.response_generator.generate(
            question,
            result
        )

        # Save current query
        self.last_query = query.copy()

        return {
            "question": question,
            "query": query,
            "result": result,
            "answer": answer
        }

    def _handle_follow_up(self, question, previous_query):

        text = question.lower()

        query = previous_query.copy()

        # Copy filters safely
        query["filters"] = [
            filter_condition.copy()
            for filter_condition in previous_query.get(
                "filters",
                []
            )
        ]

        # --------------------------------------------------
        # FULFILLMENT FOLLOW-UP
        # --------------------------------------------------

        if "fulfilled" in text:

            existing = False

            for condition in query["filters"]:

                if (
                    condition["column"]
                    == "Fulfillment_Status"
                ):
                    existing = True

            if not existing:

                query["filters"].append(
                    {
                        "column": "Fulfillment_Status",
                        "operator": "equals",
                        "value": "Fulfilled"
                    }
                )

            query["operation"] = "count"
            query["column"] = None

        # --------------------------------------------------
        # REVENUE FOLLOW-UP
        # --------------------------------------------------

        elif "revenue" in text:

            query["operation"] = "sum"
            query["column"] = "Revenue"

        # --------------------------------------------------
        # AVERAGE FOLLOW-UP
        # --------------------------------------------------

        elif (
            "average" in text
            or "avg" in text
            or "mean" in text
        ):

            query["operation"] = "average"

        # --------------------------------------------------
        # COUNT FOLLOW-UP
        # --------------------------------------------------

        elif (
            "how many" in text
            or "number of" in text
            or "count" in text
        ):

            query["operation"] = "count"
            query["column"] = None

        return query


if __name__ == "__main__":

    chatbot = SupplyScopeChatbot()

    print("\n" + "=" * 70)
    print("SUPPLYSCOPE ANALYTICS CHATBOT")
    print("=" * 70)

    print("Ask questions about your supply-chain data.")
    print("Type 'exit' to close.")
    print("=" * 70)

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in [
            "exit",
            "quit",
            "bye"
        ]:

            print("\nSupplyScope: Goodbye.")
            break

        if not question:
            continue

        try:

            response = chatbot.ask(question)

            print("\nSupplyScope:")
            print(response["answer"])

        except Exception as e:

            print("\nSupplyScope:")
            print(
                f"I couldn't process that question: {e}"
            )
