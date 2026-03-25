# AOP Streamlit App (v16)

Fixes:
- Resolved remaining KeyError in Program Fee Analysis for low-fee sorting
- Both highest-fee and lowest-fee views now safely handle either `AOP GSV` or `AOP_GSV`
- Falls back to fee-only sorting when no GSV field is available

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
