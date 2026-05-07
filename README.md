# Forecasting System

A modular time-series forecasting starter project with model comparison and FastAPI serving.

## Project Structure

- `data/sales_data.xlsx`: Put your Excel sales data file here.
- `notebooks/exploration.ipynb`: Optional EDA notebook.
- `src/`: Core forecasting package.
- `api/app.py`: FastAPI application.
- `tests/test_api.py`: Basic API test.
- `main.py`: Entry point for training and serving.

## Expected Data Format

Your Excel file should include at least these columns:

- `date`: Date column
- `sales`: Numeric target column

## Quick Start

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run model selection + forecast from CLI:

   ```bash
   python main.py --file data/sales_data.xlsx --horizon 14
   ```

3. Start API server:

   ```bash
   python main.py --serve-api
   ```

4. Test API health endpoint:

   ```bash
   pytest -q
   ```
