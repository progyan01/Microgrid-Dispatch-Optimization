# Microgrid Dispatch Optimization

How much does a battery save a commercial building once you account for wear and operating limits? This project schedules grid imports, solar use, and battery charging and discharging across all 8,760 hours of 2018 for a building in Miami, Florida.

## Annual operating costs

Adding a 400 kWh / 100 kW battery to a 200 kW solar installation reduced modeled annual costs by **$13,327.57** compared with solar alone. Most of the savings came from lowering monthly peak demand charges.

| Scenario | Annual cost (USD) |
| --- | ---: |
| Grid only | $72,588.75 |
| Grid + solar | $47,249.11 |
| Grid + solar + battery, simplified model (LP) | $27,458.00 |
| Grid + solar + battery, operating limits and wear (MILP) | $33,921.54 |

The **linear program (LP)** minimizes energy and demand charges. The **mixed-integer linear program (MILP)** adds battery wear, a minimum operating power, mutually exclusive charging and discharging, and limits on hourly changes in battery power and grid imports. These additions raise the estimated annual cost by **$6,463.54**, including $3,473.81 in wear.

Both models assume perfect knowledge of load and solar generation for the year. The savings exclude upfront equipment costs. See the [project report](report.pdf) for the formulation, dispatch plots, and sensitivity analysis across five wear rates. The [analysis notebook](src/analysis.ipynb) also includes saved outputs you can browse without running the solver.

## Reproduce the analysis

### 1. Set up Python

The [requirements](requirements.txt) pin the packages used with Python 3.13.7. SciPy includes the HiGHS solver. Both input datasets are in the repository.

From the repository root, create and activate a virtual environment. On Windows PowerShell, run

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Run the baseline models

```bash
python src/data_prep.py
python src/easy_model.py
python src/hard_model.py
python src/verify.py
```

The first command checks the inputs and prints a summary. Each model builds its own hourly dataset and saves a schedule in `results/`. The verification script prints constraint checks and recomputes the bills for both schedules.

### 3. Run the wear-rate comparison and open the notebook

```bash
python src/sensitivity.py
```

This step reuses the baseline MILP schedule, solves four additional cases, and writes `results/sensitivity.csv` and the schedules in `results/sensitivity/`. Each annual MILP targets a 0.5% optimality gap with a 600-second time limit. Monthly refinement and bound checks can take additional time. Time-limited runs may produce slightly different costs.

Open [src/analysis.ipynb](src/analysis.ipynb) in a notebook editor such as VS Code with the Jupyter extension. Select the `.venv` Python kernel and run all cells. The notebook reads the saved schedules, so complete the sensitivity run first. Git ignores the generated `results/` directory.

## Data and assumptions

- **Load** — [NREL ComStock building 26194](data/26194-0.parquet). The model aggregates 15-minute electricity use into hourly demand.
- **Solar** — [NSRDB weather for Miami](data/solardata.csv). The model estimates solar output from irradiance, air temperature, and wind speed.
- **Tariff** — The model applies a simplified [Florida Power & Light GSDT-1 tariff](https://apps.openei.org/IURDB/rate/view/66a911f6ad5e5f4d84062c74) to the full year. Load and solar use fixed Eastern Standard Time. The tariff follows local time, including daylight saving time.

See [src/config.py](src/config.py) for equipment sizes, prices, wear rates, and solver settings. After changing inputs or model parameters, rerun both baseline models and the sensitivity analysis before refreshing the notebook.
