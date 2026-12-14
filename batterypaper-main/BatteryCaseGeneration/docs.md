# Battery Case Generation

## Overview

In this folder we have the code that builds the battery files `test_cases/scenarios/{n}/battCases/ZonalLoadFollow_{n}.csv` for every scenario. Battery sizing follows ERCOT, see the notes at the top of `generate_case.py`.

## Usage

```
python BatteryCaseGeneration/generate_cases.py
```
Scenarios are set by `SCENARIOS` in `generate_cases.py`. Sizing constants are at the top of `generate_case.py`.

## Structure

* `generate_cases.py` splits each scenario into its 100 bus copies (tie lines ignored), builds a case for each copy and writes them to one csv.
* `generate_case.py` builds the case for one 100 bus copy. Batteries are split across zones by zone demand and placed on the highest demand buses that pass the screens.
* `screens.py` has the screens for which buses can take a battery. Hydro buses are removed, and so are buses where a battery could overload a line with all lines in or any one line out (DC power flow).
