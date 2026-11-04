class SupplyScopeResponseGenerator:

    def generate(self, question, result):

        if not result:
            return "I couldn't find any data for that question."

        result_type = result.get("type")
        operation = result.get("operation")

        if result_type == "scalar":

            value = result.get("value")

            if operation == "count":
                return (
                    f"There are {value:,} records matching your question."
                )

            if operation == "sum":
                column = result.get("column", "")

                if column == "Revenue":
                    return (
                        f"The total revenue is "
                        f"{value:,.2f}."
                    )

                return (
                    f"The total {column} is "
                    f"{value:,.2f}."
                )

            if operation == "average":
                column = result.get("column", "")

                return (
                    f"The average {column} is "
                    f"{value:,.2f}."
                )

            if operation == "min":
                column = result.get("column", "")

                return (
                    f"The minimum {column} is "
                    f"{value:,.2f}."
                )

            if operation == "max":
                column = result.get("column", "")

                return (
                    f"The maximum {column} is "
                    f"{value:,.2f}."
                )

            if operation == "percentage":
                return (
                    f"The percentage is "
                    f"{value:.2f}%."
                )

        if result_type == "comparison":

            data = result.get("data", {})

            lines = ["Here is the comparison:"]

            for key, value in data.items():
                lines.append(
                    f"- {key}: {value:,}"
                )

            return "\n".join(lines)

        if result_type == "table":

            data = result.get("data")

            if data is None or data.empty:
                return "No matching data was found."

            return data.to_string(index=False)

        return str(result)
