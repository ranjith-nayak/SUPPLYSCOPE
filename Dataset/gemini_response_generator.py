from google import genai


class GeminiResponseGenerator:

    def __init__(self):
        self.client = genai.Client()

    def generate(self, question, result):

        prompt = f"""
You are the response generator for SUPPLYSCOPE,
a professional supply-chain analytics platform.

The user asked:

{question}

The following result was calculated by Python/Pandas
using the actual SUPPLYSCOPE CSV datasets:

{result}

Your job is to explain ONLY the information contained
in the result.

Rules:

1. Never invent numbers.
2. Never calculate values that are not supported by the result.
3. Do not mention Gemini, APIs, prompts, Python, or internal systems.
4. Answer the user's question directly first.
5. Use professional business language.
6. If the result contains a table, summarize the important finding.
7. Include relevant numbers.
8. Use ₹ for revenue values.
9. Use millions/billions when appropriate.
10. Keep the response concise but useful.
11. If the result is insufficient to answer the question,
    clearly say what information is missing.

Return only the final answer for the user.
"""

        interaction = self.client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt
        )

        return interaction.output_text