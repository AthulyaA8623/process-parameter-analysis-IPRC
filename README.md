# Process Parameter Analysis System

**Analysis of Process Parameters Trends During Test**

A Streamlit-based engineering web application for analyzing multi-parameter test datasets (CSV / Excel), configuring independent parameter visualizations, calculating statistical metrics and non-uniform rates of change, screening for potential abnormal variations, and generating multi-page technical PDF reports with ReportLab.

## Project Structure

- `app.py` — Main Streamlit GUI application and session-state workflow
- `src/data_processor.py` — Two-row header parser (`Row 1: Parameter Names`, `Row 2: Measurement Units`, `Row 3+: Data`), duplicate-column channel preservation, unit handling, and X/Y range filtering
- `src/statistics_analyzer.py` — Statistical calculations, consecutive non-uniform rate of change, and dynamic narrative generation
- `src/anomaly_detector.py` — Threshold, sudden-change, and statistical-deviation screening
- `src/visualizer.py` — High-resolution Matplotlib chart generator (`Line Graph`, `Bar Graph`, `Scatter Plot`, `Area Graph`)
- `src/pdf_report.py` — Multi-pass ReportLab PDF builder with Cover Page, dynamically computed Index of Figures, individual figure/analysis pages, and summary sections
- `src/ui_theme.py` — IBM Cognos Analytics-inspired light UI theme and components
- `.streamlit/config.toml` — Light colour theme configuration
- `sample_data/test_process_parameters.csv` — Sample two-header-row test dataset
- `tests/test_core.py` — Automated unit and end-to-end test suite

## Running the Application

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
python -m pytest tests/test_core.py -v
```
