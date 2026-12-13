
import os
import json
import re
import html
import streamlit as st
import numpy as np
import joblib
import faiss

from PIL import Image
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer
from groq import Groq


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ShoreSense",
    page_icon="🌊",
    layout="wide"
)


# --------------------------------------------------
# MODEL AND FILE PATHS
# --------------------------------------------------

BASE_PATH = "/content/drive/MyDrive/ShoreSense"

YOLO_PATH = f"{BASE_PATH}/YOLO_Results/best.pt"

NLP_MODEL_PATH = f"{BASE_PATH}/NLP_Models/logistic_regression_model.pkl"

VECTORIZER_PATH = f"{BASE_PATH}/NLP_Models/tfidf_vectorizer.pkl"

FAISS_PATH = f"{BASE_PATH}/RAG_VectorDB/config_B.faiss"

CHUNKS_PATH = f"{BASE_PATH}/RAG_VectorDB/config_B_chunks.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODEL_NAME = "openai/gpt-oss-120b"


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

@st.cache_resource
def load_yolo_model():
    return YOLO(YOLO_PATH)


# --------------------------------------------------
# LOAD NLP MODELS
# --------------------------------------------------

@st.cache_resource
def load_nlp_models():

    model = joblib.load(NLP_MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# --------------------------------------------------
# LOAD RAG RESOURCES
# --------------------------------------------------

@st.cache_resource
def load_rag_resources():

    # Load FAISS index
    index = faiss.read_index(FAISS_PATH)

    # Load stored chunks
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Support either a direct list or a dictionary
    if isinstance(chunks, dict):
        chunks = chunks.get("chunks", chunks.get("documents", []))

    # Load embedding model
    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    return index, chunks, embedding_model


# --------------------------------------------------
# RAG RETRIEVAL
# --------------------------------------------------

def retrieve_relevant_chunks(question, species=None):

    index, chunks, embedding_model = load_rag_resources()

    # Add species information to the search query
    search_query = question

    if species and species != "General":
        search_query = f"{species}. {question}"

    # Generate query embedding
    query_embedding = embedding_model.encode(
        [search_query],
        normalize_embeddings=True
    ).astype("float32")

    # Retrieve top 3 chunks
    scores, indices = index.search(query_embedding, 3)

    retrieved_chunks = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index < 0 or chunk_index >= len(chunks):
            continue

        item = chunks[chunk_index]

        metadata = item.get("metadata", {})

        text_content = (
            item.get("text")
            or item.get("page_content")
            or item.get("content")
            or ""
        )

        source = metadata.get(
            "source",
            metadata.get("filename", "Unknown source")
        )

        region = metadata.get("region", "Not specified")

        retrieved_chunks.append({
            "text": text_content,
            "source": source,
            "region": region,
            "score": float(score)
        })

    return retrieved_chunks


# --------------------------------------------------
# RAG + GROQ ANSWER GENERATION
# --------------------------------------------------

def answer_question(question, species=None):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not available. "
            "Set it in the Colab environment before launching Streamlit."
        )

    # Retrieve relevant documents
    retrieved_chunks = retrieve_relevant_chunks(
        question,
        species
    )

    if not retrieved_chunks:
        return (
            "The documents do not cover this question. "
            "Please contact your local wildlife authorities for guidance."
        ), []

    # Build context
    context = ""

    for i, item in enumerate(retrieved_chunks, start=1):

        context += f"""
Document {i}
Source filename: {item['source']}
Region: {item['region']}
Content:
{item['text']}

"""

    # Prompt
    prompt = f"""
You are ShoreSense, a marine conservation information assistant.

Answer the user's question using ONLY the retrieved document context.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not invent facts, instructions, or source filenames.
3. Cite the exact source filenames used in your answer.
4. Keep information from different regions separate.
5. Do not apply information from one region to another.
6. Give priority to documents relevant to the requested species and region.
7. If the documents do not contain enough information, say:

"The documents do not cover this question. Please contact your local wildlife authorities for guidance."

8. Keep the answer clear and easy to understand.

Retrieved Context:

{context}

Question:

{question}

Answer:
"""

    # Connect to Groq
    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=800,
        temperature=0.2
    )

    answer = response.choices[0].message.content

    return answer, retrieved_chunks


# --------------------------------------------------
# FULL TRIAGE: INCIDENT ASSESSMENT HELPERS
# --------------------------------------------------

def triage_has_keyword(text, keywords):

    text = text.lower()

    for keyword in keywords:

        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"

        if re.search(pattern, text):
            return True

    return False


def improve_triage(predictions, report_text, detections):

    final_predictions = predictions.copy()

    text = report_text.lower()

    # Use the highest-confidence YOLO detection for species
    if detections:

        best_detection = max(
            detections,
            key=lambda item: item["confidence"]
        )

        final_predictions["Species"] = best_detection["species"]

    # Condition assessment from report text
    if triage_has_keyword(text, ["dead", "deceased"]):

        final_predictions["Condition"] = "dead"

    elif triage_has_keyword(
        text,
        ["entangled", "trapped in net"]
    ):

        final_predictions["Condition"] = "entangled"

    elif triage_has_keyword(
        text,
        ["injured", "injury", "wound", "bleeding"]
    ):

        final_predictions["Condition"] = "injured"

    elif triage_has_keyword(
        text,
        ["stranded", "washed ashore", "stuck on beach"]
    ):

        final_predictions["Condition"] = "stranded"

    elif triage_has_keyword(
        text,
        ["healthy", "swimming normally"]
    ):

        final_predictions["Condition"] = "healthy"

    # Gear assessment from report text
    gear_keywords = {
        "fishing_net": ["fishing net", "net", "nets"],
        "fishing_line": ["fishing line", "fishing wire"],
        "hook": ["hook", "hooks"],
        "rope": ["rope", "ropes"],
        "plastic": ["plastic", "plastic waste"]
    }

    for gear_name, keywords in gear_keywords.items():

        if triage_has_keyword(text, keywords):

            final_predictions["Gear"] = gear_name
            break

    if triage_has_keyword(
        text,
        ["no gear", "no fishing gear", "without gear"]
    ):

        final_predictions["Gear"] = "none"

    # Urgency assessment
    high_urgency_keywords = [
        "emergency",
        "urgent",
        "critical",
        "severe injury",
        "heavy bleeding",
        "struggling to breathe",
        "unable to swim",
        "seriously injured",
        "dead",
        "entangled",
        "distress"
    ]

    medium_urgency_keywords = [
        "stranded",
        "washed ashore",
        "stuck",
        "needs help",
        "injured",
        "injury",
        "bleeding"
    ]

    if triage_has_keyword(text, high_urgency_keywords):

        final_predictions["Urgency"] = "HIGH"

    elif triage_has_keyword(text, medium_urgency_keywords):

        final_predictions["Urgency"] = "MEDIUM"

    else:

        final_predictions["Urgency"] = str(
            final_predictions["Urgency"]
        ).upper()

    return final_predictions


# --------------------------------------------------
# FULL TRIAGE: DISPLAY ASSESSMENT
# --------------------------------------------------

def display_triage_assessment(predictions):

    assessment_data = {
        "Field": [
            "Species",
            "Condition",
            "Gear"
        ],
        "Value": [
            predictions["Species"],
            predictions["Condition"],
            predictions["Gear"]
        ]
    }

    st.table(assessment_data)

    urgency = str(
        predictions["Urgency"]
    ).upper()

    if urgency == "HIGH":

        urgency_class = "urgency-high"

    elif urgency == "MEDIUM":

        urgency_class = "urgency-medium"

    else:

        urgency_class = "urgency-low"

    st.markdown(
        f"""
        <div class="urgency-box {urgency_class}">
            URGENCY: {html.escape(urgency)}
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F5FAFC;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #064663;
}

.hero {
    background: linear-gradient(120deg, #064663, #168AAD);
    padding: 45px 35px;
    border-radius: 15px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: white;
    font-size: 18px;
}

.feature-card {
    background-color: white;
    padding: 25px;
    border-radius: 12px;
    border: 1px solid #D9E8EF;
    min-height: 190px;
}

.feature-card h3 {
    color: #087E9B;
}

/* Additional styles only for Full Triage urgency */

.urgency-box {
    padding: 18px;
    border-radius: 10px;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    margin-top: 12px;
    margin-bottom: 15px;
}

.urgency-high {
    background-color: #FDECEC;
    color: #B42318;
    border: 1px solid #F5B7B1;
}

.urgency-medium {
    background-color: #FFF4DB;
    color: #9A6700;
    border: 1px solid #F3D58A;
}

.urgency-low {
    background-color: #E8F5E9;
    color: #26733B;
    border: 1px solid #A5D6A7;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("# 🌊 ShoreSense")

st.caption(
    "MARINE STRANDING & BYCATCH TRIAGE SYSTEM"
)

st.divider()


# --------------------------------------------------
# TOP NAVIGATION
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Home",
    "🐬 Species Detection",
    "📝 Report Understanding",
    "📚 Guidance Q&A",
    "🚨 Full Triage"
])


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

with tab1:

    st.markdown("""
    <div class="hero">
        <h1>Protecting Marine Life with AI</h1>
        <p>
        An intelligent system for marine species detection,
        incident report understanding, and conservation guidance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.header("Explore ShoreSense")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🐬 Species Detection</h3>
            <p>Identify marine species from uploaded images using YOLOv8.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>📝 Report Understanding</h3>
            <p>Extract incident details using Natural Language Processing.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📚 Guidance Q&A</h3>
            <p>Explore marine conservation information using RAG and LLM.</p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# MODULE 1: YOLO SPECIES DETECTION
# --------------------------------------------------

with tab2:

    st.header("🐬 Marine Species Detection")

    st.write(
        "Upload a marine image to identify the species "
        "using the trained YOLOv8 model."
    )

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="species_image"
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("Detect Species"):

            with st.spinner("Detecting marine species..."):

                model = load_yolo_model()

                results = model.predict(
                    source=image,
                    conf=0.25,
                    verbose=False
                )

                result = results[0]

                if len(result.boxes) > 0:

                    annotated_image = result.plot()
                    annotated_image = annotated_image[:, :, ::-1]

                    st.subheader("Detection Result")

                    st.image(
                        annotated_image,
                        use_container_width=True
                    )

                    st.subheader("Detected Species")

                    for box in result.boxes:

                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = model.names[class_id]

                        st.write(
                            f"**{class_name}** — "
                            f"Confidence: {confidence:.2%}"
                        )

                else:

                    st.warning(
                        "No marine species detected in this image."
                    )


# --------------------------------------------------
# MODULE 2: NLP REPORT UNDERSTANDING
# --------------------------------------------------

with tab3:

    st.header("📝 Incident Report Understanding")

    st.write(
        "Enter a marine incident report to extract "
        "important incident details using NLP."
    )

    report_text = st.text_area(
        "Enter Incident Report",
        placeholder=(
            "Example: Found a right whale near Marina Beach, "
            "in injured condition with fishing net entanglement. "
            "Immediate assistance is required."
        ),
        height=150
    )

    if st.button("Analyze Report"):

        if not report_text.strip():

            st.warning("Please enter an incident report.")

        else:

            with st.spinner("Analyzing incident report..."):

                nlp_model, vectorizer = load_nlp_models()

                transformed_text = vectorizer.transform(
                    [report_text]
                )

                predictions = nlp_model.predict(
                    transformed_text
                )

                predictions = np.array(predictions).flatten()

                target_names = [
                    "Species",
                    "Condition",
                    "Gear",
                    "Urgency"
                ]

                st.subheader("Extracted Incident Details")

                for target, prediction in zip(
                    target_names, predictions
                ):

                    st.markdown(
                        f"**{target}:** {prediction}"
                    )


# --------------------------------------------------
# MODULE 3: RAG + GROQ GUIDANCE Q&A
# --------------------------------------------------

with tab4:

    st.header("📚 Marine Conservation Guidance")

    st.write(
        "Ask questions about marine species and conservation "
        "using the saved knowledge base."
    )

    species_options = [
        "General",
        "bottlenose_dolphin",
        "green_turtle",
        "hammerhead_shark",
        "hawaiian_monk_seal",
        "north_atlantic_right_whale",
        "whale_shark"
    ]

    selected_species = st.selectbox(
        "Select Marine Species (Optional)",
        species_options
    )

    question = st.text_area(
        "Enter Your Question",
        placeholder=(
            "Example: What conservation and management "
            "information is available for whale sharks in India?"
        ),
        height=120
    )

    if st.button("Get Guidance"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Searching documents and generating an answer..."
                ):

                    answer, sources = answer_question(
                        question,
                        selected_species
                    )

                st.subheader("Answer")

                st.markdown(answer)

                if sources:

                    st.subheader("Retrieved Sources")

                    unique_sources = list(dict.fromkeys(
                        item["source"] for item in sources
                    ))

                    for source in unique_sources:
                        st.write(f"📄 {source}")

            except Exception as e:

                st.error(
                    f"Unable to generate guidance: {str(e)}"
                )


# --------------------------------------------------
# MODULE 4: FULL TRIAGE
# --------------------------------------------------

with tab5:

    st.header("🚨 Full Triage")

    st.write(
        "Upload a marine animal image and describe the incident "
        "to generate a complete incident assessment and guidance."
    )

    triage_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="full_triage_image"
    )

    incident_description = st.text_area(
        "Describe what you see",
        placeholder=(
            "Example: A dolphin was found near the beach. "
            "It appears injured and has fishing net around its body."
        ),
        height=130,
        key="full_triage_description"
    )

    if st.button("Run Triage", key="run_full_triage"):

        if triage_image is None:

            st.warning("Please upload a marine animal image.")

        elif not incident_description.strip():

            st.warning("Please describe the incident.")

        else:

            try:

                with st.spinner(
                    "Running image detection and incident assessment..."
                ):

                    # ----------------------------------
                    # STEP 1: YOLO IMAGE DETECTION
                    # ----------------------------------

                    image = Image.open(
                        triage_image
                    ).convert("RGB")

                    yolo_model = load_yolo_model()

                    results = yolo_model.predict(
                        source=image,
                        conf=0.25,
                        verbose=False
                    )

                    result = results[0]

                    detections = []

                    if len(result.boxes) > 0:

                        annotated_image = result.plot()
                        annotated_image = annotated_image[:, :, ::-1]

                        for box in result.boxes:

                            class_id = int(box.cls[0])

                            confidence = float(box.conf[0])

                            class_name = yolo_model.names[class_id]

                            detections.append({
                                "species": str(class_name),
                                "confidence": confidence
                            })

                    else:

                        annotated_image = np.array(image)

                    # ----------------------------------
                    # STEP 2: NLP REPORT ANALYSIS
                    # ----------------------------------

                    nlp_model, vectorizer = load_nlp_models()

                    transformed_text = vectorizer.transform(
                        [incident_description]
                    )

                    nlp_output = nlp_model.predict(
                        transformed_text
                    )

                    nlp_output = np.array(
                        nlp_output
                    ).flatten()

                    nlp_predictions = {
                        "Species": str(nlp_output[0]),
                        "Condition": str(nlp_output[1]),
                        "Gear": str(nlp_output[2]),
                        "Urgency": str(nlp_output[3]).upper()
                    }

                    # ----------------------------------
                    # STEP 3: FINAL INCIDENT ASSESSMENT
                    # ----------------------------------

                    final_predictions = improve_triage(
                        nlp_predictions,
                        incident_description,
                        detections
                    )

                    # ----------------------------------
                    # STEP 4: RAG GUIDANCE
                    # ----------------------------------

                    rag_question = f"""
                    Provide relevant conservation and management
                    information for this marine incident.

                    Species: {final_predictions['Species']}
                    Condition: {final_predictions['Condition']}
                    Gear: {final_predictions['Gear']}
                    Urgency: {final_predictions['Urgency']}

                    Incident description:
                    {incident_description}
                    """

                    guidance, retrieved_chunks = answer_question(
                        rag_question,
                        final_predictions["Species"]
                    )

                # --------------------------------------
                # DISPLAY TRIAGE RESULTS
                # --------------------------------------

                st.divider()

                st.subheader("Triage Results")

                image_col, report_col = st.columns(
                    [1, 1],
                    gap="large"
                )

                # IMAGE SECTION
                with image_col:

                    st.markdown("### Image")

                    st.image(
                        annotated_image,
                        use_container_width=True
                    )

                    if detections:

                        best_detection = max(
                            detections,
                            key=lambda item: item["confidence"]
                        )

                        st.success(
                            f"Detected Species: "
                            f"{best_detection['species']}"
                        )

                        st.write(
                            f"Confidence: "
                            f"{best_detection['confidence']:.2%}"
                        )

                    else:

                        st.warning(
                            "No marine species detected in the image."
                        )

                # INCIDENT ASSESSMENT SECTION
                with report_col:

                    st.markdown("### Incident Assessment")

                    display_triage_assessment(
                        final_predictions
                    )

                # --------------------------------------
                # GUIDANCE SECTION
                # --------------------------------------

                st.divider()

                st.subheader("📚 Guidance")

                st.markdown(guidance)

                if retrieved_chunks:

                    st.subheader("Sources")

                    unique_sources = list(dict.fromkeys(
                        item["source"]
                        for item in retrieved_chunks
                    ))

                    for source in unique_sources:

                        st.write(f"📄 {source}")

                    with st.expander("Retrieved Chunks"):

                        for number, item in enumerate(
                            retrieved_chunks,
                            start=1
                        ):

                            st.markdown(
                                f"**Chunk {number} — {item['source']}**"
                            )

                            st.caption(
                                f"Region: {item['region']}"
                            )

                            st.write(item["text"])

                            st.divider()

            except Exception as e:

                st.error(
                    f"Unable to complete triage: {str(e)}"
                )


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.warning(
    "Educational Disclaimer: ShoreSense is an educational project. "
    "Its synthetic educational documents are not official rescue "
    "protocols or a substitute for professional wildlife authority guidance."
)
