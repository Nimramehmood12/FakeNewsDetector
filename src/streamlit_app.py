#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import re
import joblib
import streamlit as st
import matplotlib.pyplot as plt

try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

from text_clean import clean_text

# ---------- path helpers ----------
def project_root() -> Path:
    # this file is in src/, project root is parent directory
    return Path(__file__).resolve().parents[1]

def default_paths():
    root = project_root()
    out = root / "outputs"
    return {
        "pipeline": out / "pipeline.joblib",
        "model": out / "model.joblib",
        "vectorizer": out / "vectorizer.joblib",
    }

def load_pipeline_or_parts(pipeline_path: Path, model_path: Path, vectorizer_path: Path):
    if pipeline_path and pipeline_path.exists():
        return joblib.load(pipeline_path), None, None
    if model_path.exists() and vectorizer_path.exists():
        clf = joblib.load(model_path)
        vec = joblib.load(vectorizer_path)
        return None, clf, vec
    return None, None, None

# ---------- streamlit app ----------
def main():
    # parse CLI overrides but give safe defaults relative to repo root
    dp = default_paths()

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pipeline", default=str(dp["pipeline"]))
    ap.add_argument("--model", default=str(dp["model"]))
    ap.add_argument("--vectorizer", default=str(dp["vectorizer"]))
    args, _ = ap.parse_known_args()

    pipeline_path = Path(args.pipeline).resolve()
    model_path = Path(args.model).resolve()
    vectorizer_path = Path(args.vectorizer).resolve()

    st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
    st.title("📰 Fake News & Misinformation Detector")
    st.caption("TF-IDF + Logistic Regression")

    # sidebar: show where we look for files
    with st.sidebar:
        st.subheader("Model Artifacts")
        st.code(f"pipeline:  {pipeline_path}\nmodel:     {model_path}\nvectorizer:{vectorizer_path}")
        st.write(f"Exists → pipeline: **{pipeline_path.exists()}**, "
                 f"model: **{model_path.exists()}**, vectorizer: **{vectorizer_path.exists()}**")

    pipe, clf, vec = load_pipeline_or_parts(pipeline_path, model_path, vectorizer_path)
    if pipe is None and (clf is None or vec is None):
        st.error(
            "Model artifacts not found.\n\n"
            "• Ensure you trained and saved files to `outputs/`\n"
            "• Or run Streamlit with explicit paths, e.g.:\n"
            "  `streamlit run src/app.py -- --model C:/path/outputs/model.joblib --vectorizer C:/path/outputs/vectorizer.joblib`\n"
            "• From CLI, also try: `python -c \"import os; print(os.getcwd())\"` to see your working directory."
        )
        st.stop()

    txt = st.text_area("Paste headline or article text:", height=200)
    threshold = st.slider("FAKE decision threshold", 0.05, 0.95, 0.50, 0.01)

    if st.button("Analyze") and txt.strip():
        s = clean_text(txt)
        if pipe is not None:
            prob_fake = float(pipe.predict_proba([s])[0, 1])
        else:
            X = vec.transform([s])
            prob_fake = float(clf.predict_proba(X)[0, 1])

        label = "FAKE" if prob_fake >= threshold else "REAL"
        st.metric("Prediction", label)

        if label == "FAKE":
            confidence = prob_fake
            progress_text = f"Confidence (FAKE): {confidence:.1%}"
        else:
            confidence = 1 - prob_fake
            progress_text = f"Confidence (REAL): {confidence:.1%}"

        st.progress(confidence, text=progress_text)
        st.caption(f"Model's raw fake probability was {prob_fake:.1%}. The threshold is {threshold:.2f}.")

        # Show word cloud of the analyzed text
        if HAS_WORDCLOUD:
            st.subheader("☁️ Word Cloud of Your Text")
            wc = WordCloud(width=800, height=300, background_color="white", colormap="viridis", max_words=100).generate(s)
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)
        else:
            st.info("💡 To see a Word Cloud of your text, install the library by running: `pip install wordcloud`")

    # ---------- model evaluation charts ----------
    st.divider()
    with st.expander("📊 View Model Evaluation Charts & Metrics"):
        out_dir = pipeline_path.parent
        metrics_path = out_dir / "metrics.json"
        
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                st.markdown(f"**Accuracy:** {metrics.get('accuracy', 0):.2%} &nbsp;|&nbsp; **ROC AUC:** {metrics.get('roc_auc', 0):.4f} &nbsp;|&nbsp; **CV F1-Score:** {metrics.get('cv_f1_macro_mean', 0):.4f}")
            except Exception:
                pass

        cm_path = out_dir / "confusion_matrix.png"
        roc_path = out_dir / "roc_curve.png"
        pr_path = out_dir / "pr_curve.png"

        c1, c2 = st.columns(2)
        if cm_path.exists(): c1.image(str(cm_path), caption="Confusion Matrix", use_container_width=True)
        if roc_path.exists(): c2.image(str(roc_path), caption="ROC Curve", use_container_width=True)
        if pr_path.exists(): st.image(str(pr_path), caption="Precision-Recall Curve", use_container_width=True)

    # ---------- model explainability ----------
    with st.expander("🧠 See Model's Top Learned Words (Real vs Fake)"):
        if HAS_WORDCLOUD:
            try:
                # Extract the actual model and vectorizer objects
                _clf = pipe.named_steps["clf"] if pipe else clf
                _vec = pipe.named_steps["tfidf"] if pipe else vec
                
                # Extract feature names and regression coefficients
                coefs = _clf.coef_[0]
                features = _vec.get_feature_names_out()
                
                # Logistic Regression: Positive weights = FAKE (Class 1), Negative weights = REAL (Class 0)
                fake_weights = {features[i]: coefs[i] for i in coefs.argsort()[-75:][::-1]}
                real_weights = {features[i]: -coefs[i] for i in coefs.argsort()[:75]}
                
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("<h4 style='text-align: center;'>Top REAL Indicators</h4>", unsafe_allow_html=True)
                    wc_real = WordCloud(width=400, height=400, background_color="white", colormap="Greens").generate_from_frequencies(real_weights)
                    fig_real, ax_real = plt.subplots()
                    ax_real.imshow(wc_real, interpolation="bilinear")
                    ax_real.axis("off")
                    st.pyplot(fig_real)
                    
                with c2:
                    st.markdown("<h4 style='text-align: center;'>Top FAKE Indicators</h4>", unsafe_allow_html=True)
                    wc_fake = WordCloud(width=400, height=400, background_color="white", colormap="Reds").generate_from_frequencies(fake_weights)
                    fig_fake, ax_fake = plt.subplots()
                    ax_fake.imshow(wc_fake, interpolation="bilinear")
                    ax_fake.axis("off")
                    st.pyplot(fig_fake)
            except Exception as e:
                st.error(f"Could not generate model word clouds. Error: {e}")
        else:
            st.info("💡 To see the Model's top words, install the library by running: `pip install wordcloud`")

if __name__ == "__main__":
    main()
