import pandas as pd
import numpy as np
from scipy.optimize import lsq_linear

# Define the file name exactly as requested
file_name = "supply_curves_06_2024_in_.csv"

try:
    # Read the CSV file into a pandas DataFrame
    df = pd.read_csv(file_name)
    
    # Check if 'unit_code' exists to prevent runtime errors
    if 'unit_code' not in df.columns:
        raise KeyError("The column 'unit_code' was not found in the CSV.")

    # Initialize a list to hold the parsed and fitted results
    results = []

    # Group the dataframe by 'unit_code'
    for unit_code, group_data in df.groupby('unit_code'):
        
        pooled_mw_levels = []
        pooled_bids = []
        no_load_costs = []
        
        # Iterate through all rows to pool raw (mw, bid) pairs and no load costs
        for index, row in group_data.iterrows():
            for i in range(1, 21):
                mw = row.get(f'mw{i}')
                bid = row.get(f'bid{i}')
                
                if pd.notna(mw):
                    pooled_mw_levels.append(mw)
                    pooled_bids.append(bid if pd.notna(bid) else 0.0)

            no_load_val = row.get('no_load_cost')
            no_load_costs.append(no_load_val if pd.notna(no_load_val) else 0.0)

        # Skip the unit completely if no MW data was found across any rows
        if not pooled_mw_levels:
            continue

        # Sort the pooled points by MW levels to construct a single valid supply curve
        sorted_pairs = sorted(zip(pooled_mw_levels, pooled_bids))
        pooled_mw_levels = [p[0] for p in sorted_pairs]
        pooled_bids = [p[1] for p in sorted_pairs]
        
        # Average the no load cost across all submitted rows for this unit
        avg_no_load_cost = np.mean(no_load_costs)

        # Define the cost calculation function to integrate over the unified curve
        def calculate_total_cost(output, current_nlc=avg_no_load_cost, current_mws=pooled_mw_levels, current_bids=pooled_bids):
            if output <= 0.0:
                return 0.0

            total_cost = current_nlc
            prev_mw = 0.0
            last_bid = 0.0

            for mw, marginal_cost in zip(current_mws, current_bids):
                last_bid = marginal_cost
                if output <= mw:
                    total_cost += marginal_cost * (output - prev_mw)
                    prev_mw = output
                    break
                else:
                    total_cost += marginal_cost * (mw - prev_mw)
                    prev_mw = mw
            
            # If the evaluated output exceeds the highest MW on the bid curve,
            # assume the marginal cost of those remaining megawatts is equal to the final bid segment.
            if output > prev_mw and len(current_bids) > 0:
                total_cost += last_bid * (output - prev_mw)

            return total_cost

        # --- EXTRACT PHYSICAL CAPACITIES DIRECTLY FROM CSV ---
        # Using min/max in case there's slight variance across the unit's rows
        Pmin = group_data.get('unit_Pmin', pd.Series(dtype=float)).min()
        Pmax = group_data.get('unit_Pmax', pd.Series(dtype=float)).max()
        
        # Fallbacks just in case unit_Pmin/unit_Pmax are entirely missing/blank for a unit
        if pd.isna(Pmin):
            Pmin = min(pooled_mw_levels)
        if pd.isna(Pmax):
            Pmax = max(pooled_mw_levels)

        # --- SINGLE QUADRATIC FIT FOR THE ENTIRE UNIT ---
        if Pmax == Pmin:
            # Handle inflexible block-loaded units where Pmin == Pmax
            a = 0.0
            b = 0.0
            c = calculate_total_cost(Pmin)
            beta = 0.0
            r_squared = np.nan
        else:
            # Generate 100 sample points spanning strictly between Pmin and Pmax
            mw_points = np.linspace(Pmin, Pmax, 100)
            
            # Run the integration calculation on the linspace
            cost_points = np.array([calculate_total_cost(mw) for mw in mw_points])
            
            # Create feature matrix X with (z^2, z, 1) where z = mw_points - Pmin
            z = mw_points - Pmin
            X = np.column_stack([z**2, z, np.ones(len(z))])
            
            # Apply bounds: alpha is unbounded, beta >= 0, gamma is unbounded
            bounds = ([-np.inf, 0.0, -np.inf], [np.inf, np.inf, np.inf])
            result = lsq_linear(X, cost_points, bounds=bounds)
        
            alpha, beta, gamma = result.x
            
            # Reconstruct standard quadratic coefficients (ax^2 + bx + c)
            a = alpha
            b = beta - 2 * alpha * Pmin
            c = alpha * Pmin**2 - beta * Pmin + gamma

            # Enforce that the actual derivative (2ax + b) is non-negative between Pmin and Pmax
            tol = -1e-9
            assert (2 * a * Pmin + b) >= tol and (2 * a * Pmax + b) >= tol, \
                f"Assertion Error: Derivative 2ax+b falls below zero for overall unit '{unit_code}'."
        
            # Calculate R-Squared for the fit
            y_pred = X @ result.x
            ss_res = np.sum((cost_points - y_pred)**2)
            ss_tot = np.sum((cost_points - np.mean(cost_points))**2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

        # Extraction of target metadata
        first_row = group_data.iloc[0]
        inter_start_cost_avg = group_data.get('inter_start_cost', pd.Series(dtype=float)).mean()
        warm_start_min_avg = group_data.get('warm_start_min', pd.Series(dtype=float)).mean()
        max_daily_starts_avg = group_data.get('max_daily_starts', pd.Series(dtype=float)).mean()
        min_runtime_avg = group_data.get('min_runtime', pd.Series(dtype=float)).mean()

        # Append compiled results for the overall unit
        results.append({
            'unit_id': unit_code,
            'a': a,
            'b': b,
            'c': c,
            'r_squared': r_squared,
            'no_load_cost': avg_no_load_cost,
            'Pmax': Pmax,
            'Pmin': Pmin,
            'slope at Pmin': beta,
            'inter_start_cost': inter_start_cost_avg,
            'warm_start_min': warm_start_min_avg,
            'max_daily_starts': max_daily_starts_avg,
            'min_runtime': min_runtime_avg,
            'fuel': first_row.get('fuel', '')
        })

    # --- OUTPUT GENERATION ---
    results_df = pd.DataFrame(results)
    output_filename = 'coefficients_and_ramping.csv'
    results_df.to_csv(output_filename, index=False)
    print(f"\nProcessing complete. Results saved to '{output_filename}'.")

except FileNotFoundError:
    print(f"Error: Could not find the file '{file_name}'. Please ensure it is in the same directory as this script.")
except AssertionError as ae:
    print(ae)
except Exception as e:
    print(f"An error occurred: {e}")