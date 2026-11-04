from google import genai

client = genai.Client()

interaction = client.interactions.create(
    model="gemini-3.8-flash",
    input="Explain what supply chain management is in 2 simple sentences."
)

print("\nGemini response:")
print(interaction.output_text)