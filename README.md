# Semantic Diff

Compare two versions of a document and see what changed in meaning.

## Run it
1. Install Python 3.10 or newer from python.org.
2. Open a terminal inside this folder and create a virtual environment:
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
3. Install packages: `pip install -r requirements.txt`
4. Inside `.env` paste your Groq API key.
5. Start the app: `streamlit run app.py`
6. In the sidebar tick "Use built-in sample documents" and click Compare.

The first run downloads a ~90 MB embedding model. After that it starts quickly.
