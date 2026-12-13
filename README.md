# 🌊 ShoreSense – Marine Stranding & Bycatch Triage System

## Disclaimer

This project is developed for educational and research purposes only. The AI-generated predictions and conservation guidance are not a substitute for professional wildlife rescue advice.

## 1. Project Overview

ShoreSense is an AI-powered marine conservation support system designed to assist in identifying marine species, analysing stranding and bycatch incident reports, and retrieving relevant conservation guidance.

It integrates Computer Vision, Natural Language Processing (NLP), and Retrieval-Augmented Generation (RAG) into a single Streamlit application.

## 2. Project Objectives

- Detect marine animal species from images.
- Analyse incident descriptions.
- Predict species, condition, fishing gear, and urgency.
- Retrieve relevant conservation information.
- Generate context-based guidance using an LLM.
- Combine all three modules into a Full Triage workflow.

## 3. Technologies Used

- Python
- YOLOv8
- Scikit-learn
- TF-IDF
- Logistic Regression
- Sentence Transformers
- FAISS
- Groq API
- Streamlit
- Google Colab

## 4. Project Modules

### Module 1 – Object Detection
- YOLOv8-based marine species detection.
- Image-based species identification.
- Confidence score and detection visualisation.

### Module 2 – NLP Report Understanding
- TF-IDF feature extraction.
- Logistic Regression classification.
- Predicts four attributes:
  - Species
  - Condition
  - Gear
  - Urgency

### Module 3 – RAG-Based Conservation Guidance
- Document loading and chunking.
- Sentence Transformer embeddings.
- FAISS vector search.
- Context-based answer generation using Groq LLM.
- Source document references.

### Module 4 – Full Triage
- Combines YOLO detection and NLP predictions.
- Produces a consolidated incident assessment.
- Retrieves relevant conservation guidance.

## 5. Model Evaluation Results

### Object Detection – YOLOv8

| Metric | Test Score |
|---|---:|
| Precision | 0.9531 |
| Recall | 0.8941 |
| mAP50 | 0.9596 |
| mAP50-95 | 0.7249 |

### NLP Model

Include your test-set metrics, stress-test results, confusion matrices, and error analysis here.

### RAG Evaluation

Include:
- Retrieval hit rate.
- Citation correctness.
- Correct refusal results.
- Fixed RAG question set and evaluation results.

Note: The initial retrieval test achieved 9/9 retrieval hits for both configurations. This is a retrieval result, not a complete answer-quality evaluation.

## 6. Project Structure

Include the main application, notebooks, trained models, vector database files, and reference documents.

## 7. Installation and Setup

1. Clone the GitHub repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Configure the required model and document paths.
4. Set your Groq API key as the `GROQ_API_KEY` environment variable.
5. Run the application using `streamlit run app.py`.

## 8. Precautions and Limitations

- AI predictions may not always be accurate.
- Detection performance can be affected by image quality, lighting, visibility, and animal positioning.
- Unknown species predictions should be treated as uncertain.
- Urgency predictions are not professional medical or veterinary assessments.
- Keyword-based triage rules may not understand negation or complex context correctly.
- RAG answers depend on the available reference documents.
- Some reference documents are US-based and may not apply to other regions.
- Conservation laws, emergency contacts, and recommended actions must be verified with relevant local authorities.
- Never approach, touch, move, feed, or attempt to rescue stranded or injured marine animals without guidance from trained responders.
- Do not attempt to remove fishing gear or entanglements yourself.
- Protect API keys and confidential incident information.
- This project is intended for educational, research, and decision-support purposes only. It is not a replacement for trained wildlife rescue professionals.

## 9. Future Improvements

- Expand the marine species image dataset.
- Improve NLP context and negation handling.
- Add more verified regional conservation documents.
- Improve triage assessment reliability.
- Evaluate the system using more real-world incidents.

## 10. Conclusion

ShoreSense demonstrates how Computer Vision, NLP, and RAG can be integrated to support marine conservation through image detection, incident understanding, and conservation information retrieval.
