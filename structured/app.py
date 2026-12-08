from dotenv import load_dotenv
import streamlit as st

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

st.set_page_config(
    page_title="Futuristic Movie Extractor",
    page_icon="🎬",
    layout="wide"
)

# ---------- Futuristic UI Styling ----------
st.markdown("""
<style>
    .main {
        padding-top: 1rem;
    }

    .hero-title {
        text-align: center;
        font-size: 52px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        text-align: center;
        font-size: 18px;
        opacity: 0.8;
        margin-bottom: 30px;
    }

    .glass-box {
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }

    .stButton > button {
        width: 100%;
        height: 55px;
        border-radius: 14px;
        font-size: 18px;
        font-weight: 700;
    }

    .section-title {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='hero-title'>🎬 AI Movie Information Extractor</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-subtitle'>LangChain + Mistral + Pydantic Structured Extraction System</div>",
    unsafe_allow_html=True
)


# ---------- Pydantic Model ----------
class Movie(BaseModel):
    name: str
    genre: List[str]
    release_year: Optional[int]
    director: Optional[str]
    cast: Optional[List[str]]
    story_plot: Optional[str]
    setting: Optional[str]
    main_theme: Optional[str]
    rating: Optional[str]
    awards_recognition: Optional[str]
    special_highlights: Optional[str]
    overall_public_reception: Optional[str]
    quick_summary: Optional[str]


parser = PydanticOutputParser(pydantic_object=Movie)


# ---------- Model ----------
model = ChatMistralAI(model="mistral-small-2506")


# ---------- Prompt ----------
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
Extract movie information from a paragraph.

{format_instructions}
"""
    ),
    (
        "human",
        "{paragraph}"
    )
])


# ---------- Input Area ----------
st.markdown("<div class='section-title'>📄 Enter Movie Paragraph</div>", unsafe_allow_html=True)

paragraph = st.text_area(
    "Paste your paragraph here",
    height=260,
    placeholder="Example: Interstellar is a visually stunning science fiction epic directed by Christopher Nolan..."
)


# ---------- Extraction Button ----------
if st.button("⚡ Extract Structured Information"):
    if paragraph.strip():
        with st.spinner("Analyzing paragraph and extracting movie intelligence..."):
            final_prompt = prompt.invoke({
                "paragraph": paragraph,
                "format_instructions": parser.get_format_instructions()
            })

            response = model.invoke(final_prompt)
            movie_data = parser.parse(response.content)

        st.success("Extraction Completed Successfully")

        # ---------- Output Section ----------
        st.markdown("<div class='section-title'>📌 Extracted Movie Data</div>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.info(f"🎥 Movie Name: {movie_data.name}")
            st.info(f"🎭 Genre: {', '.join(movie_data.genre) if movie_data.genre else 'Not Mentioned'}")
            st.info(f"📅 Release Year: {movie_data.release_year}")
            st.info(f"🎬 Director: {movie_data.director}")
            st.info(f"⭐ Rating: {movie_data.rating}")
            st.info(f"🌍 Setting: {movie_data.setting}")

        with col2:
            st.info(f"🧠 Main Theme: {movie_data.main_theme}")
            st.info(f"🏆 Awards: {movie_data.awards_recognition}")
            st.info(f"🔥 Public Reception: {movie_data.overall_public_reception}")
            st.info(f"✨ Highlights: {movie_data.special_highlights}")

        st.subheader("👥 Main Cast")
        if movie_data.cast:
            for actor in movie_data.cast:
                st.write(f"• {actor}")
        else:
            st.write("Not Mentioned")

        st.subheader("📖 Story / Plot")
        st.write(movie_data.story_plot)

        st.subheader("📝 Quick Summary")
        st.write(movie_data.quick_summary)

        with st.expander("🔍 Raw Parsed Object"):
            st.write(movie_data)

    else:
        st.warning("Please enter a paragraph first.")