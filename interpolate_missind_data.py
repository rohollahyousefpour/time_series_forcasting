import os
import pandas as pd

def process_csv_files(input_dir, output_dir, interpolation_method="linear", spline_order=2):
    """
    Reads all CSV files from input_dir, interpolates missing values,
    and saves them into output_dir.

    Parameters
    ----------
    input_dir : str
        Path to the input directory containing CSV files.
    output_dir : str
        Path to the output directory where processed CSVs will be saved.
    interpolation_method : str, optional (default="linear")
        Method for interpolation ("linear", "time", "polynomial", "spline", etc.)
    spline_order : int, optional (default=2)
        Order of the spline/polynomial (used only if method is "spline" or "polynomial").
    """
    os.makedirs(output_dir, exist_ok=True)

    for file in os.listdir(input_dir):
        if file.endswith(".csv"):
            input_path = os.path.join(input_dir, file)
            output_path = os.path.join(output_dir, file)

            df = pd.read_csv(input_path)

            # Handle spline vs other methods
            if interpolation_method in ["spline", "polynomial"]:
                df = df.interpolate(
                    method=interpolation_method,
                    order=spline_order,
                    limit_direction="both"
                )
            else:
                df = df.interpolate(
                    method=interpolation_method,
                    limit_direction="both"
                )

            df.to_csv(output_path, index=False)
            print(f"Processed and saved: {output_path}")


process_csv_files("data/input_csvs", "data/output_csvs", interpolation_method="spline", spline_order=3)