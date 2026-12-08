from dotenv import load_dotenv
import streamlit as st

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Information Extractor")
st.caption("Paste a paragraph and extract useful movie information")

# Initialize model
model = ChatMistralAI(model="mistral-small-2506")

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert Information Extraction AI.

Your task is to carefully read the given paragraph and extract all important useful information in a clean structured format.

You must identify and return:

1. Movie Name
2. Genre
3. Release Year
4. Director
5. Main Cast
6. Story / Plot
7. Setting (if mentioned)
8. Main Theme
9. Rating (IMDb or any mentioned rating)
10. Awards / Recognition (if mentioned)
11. Special Highlights (soundtrack, visuals, scientific accuracy, emotional depth, etc.)
12. Overall Public Reception
13. Quick Summary (2–3 lines only)

Rules:
- Do not invent information.
- Only extract what is clearly mentioned in the paragraph.
- If something is not mentioned, write "Not Mentioned".
- Keep the output clean, professional, and easy to read.
- Main Cast should be returned as a list.
- Quick Summary should be concise and meaningful.

Paragraph:
{paragraph}

Output Format:

Movie Name:
Genre:
Release Year:
Director:
Main Cast:
Story / Plot:
Setting:
Main Theme:
Rating:
Awards / Recognition:
Special Highlights:
Overall Public Reception:
Quick Summary:
"""
    ),
    (
        "human",
        """
Extract information from the paragraph below:

{paragraph}
"""
    )
])

# User input
paragraph = st.text_area(
    "Enter your paragraph:",
    height=250,
    placeholder="Paste your movie paragraph here..."
)

if st.button("Extract Information"):
    if paragraph.strip():
        final_prompt = prompt.invoke({"paragraph": paragraph})
        response = model.invoke(final_prompt)

        st.subheader("Extracted Information")
        st.text_area(
            "Result",
            value=response.content,
            height=500
        )
    else:
        st.warning("Please enter a paragraph first.")
