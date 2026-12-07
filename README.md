# Power Comparison

Compare a crank power meter with a smart trainer using recorded power data. The
script estimates their timing difference and compares power across steady-state
windows.

## Setup

Run the setup script from the project directory:

```bash
bash setup.sh
```

The script uses pyenv to install Python 3.12.12, creates `.venv`, and installs
NumPy, pandas, SciPy, and Matplotlib. If pyenv is not installed, the script
installs it with [Homebrew](https://brew.sh/). Install Homebrew first if neither
is available.

To select another Python version supported by pyenv, set `PYTHON_VERSION` when
running setup:

```bash
PYTHON_VERSION=3.12.12 bash setup.sh
```

## Compare a ride

Provide the trainer recording as the reference and the crank recording as the
test:

```bash
.venv/bin/python power_compare.py --ref trainer.fit --test crank.fit
```

Both files must cover the same ride, with at least about two minutes of overlap
after allowing for the lag search window. One-second recording is recommended
for more precise timing estimates.

FIT and CSV files are supported. CSV files need a `timestamp` column containing
ISO timestamps or Unix epoch seconds, and a `power` column in watts. `cadence`
in rpm is optional:

```csv
timestamp,power,cadence
2026-01-01T10:00:00Z,200,90
2026-01-01T10:00:01Z,205,91
```

## Separate clock offset from device lag

A single pair of recordings combines head-unit clock offset and device lag.
For a separate lag estimate, record a second ride with the two head units
swapped between trainer and crank, then supply both pairs:

```bash
.venv/bin/python power_compare.py \
  --ref trainer_A.fit --test crank_B.fit \
  --swap-ref trainer_B.fit --swap-test crank_A.fit
```

The estimate assumes each head unit adds the same delay to either sensor type
and that device lag is unchanged between rides.

## Options and output

Use `--max-lag` to adjust the timing search range, `--window` and `--cv` to
adjust steady-state selection, and `--min-power` and `--min-cadence` to set
minimum thresholds. See all defaults and options with:

```bash
.venv/bin/python power_compare.py --help
```

Results are printed to the terminal and written to `power_compare_out/` by
default. Set `--outdir` to choose another directory.

- `summary.txt`: timing and power comparison results.
- `power_compare.png`: aligned power and comparison plots.
- `windows.csv`: steady-state window data, written when usable windows exist.