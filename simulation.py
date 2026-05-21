# simulation.py
import numpy as np
import pandas as pd
from data import save_dataset


def generate_large_dataset(
    output_csv="battery_data.csv",
    runs=50,          # number of physics simulations
    noise=True
):
    """
    Generates a large dataset by repeating PyBaMM simulations
    with small variations (physics + augmentation).
    """
    all_data = []

    try:
        import pybamm
        print("🔋 Using PyBaMM physics model")

        for r in range(runs):
            model = pybamm.lithium_ion.SPM()
            params = pybamm.ParameterValues("Marquis2019")
            sim = pybamm.Simulation(model, parameter_values=params)

            sol = sim.solve([0, 3600])

            voltage = sol["Terminal voltage [V]"].entries.flatten()
            current = sol["Current [A]"].entries.flatten()
            capacity = sol["Discharge capacity [A.h]"].entries.flatten()

            soc = np.clip(1.0 - capacity / 5.0, 0, 1)

            # Add realistic variation
            temperature = 25 + np.random.normal(0, 3.0, len(soc))
            current = current + np.random.normal(0, 0.3, len(current))

            if noise:
                voltage += np.random.normal(0, 0.02, len(voltage))

            df = pd.DataFrame({
                "voltage": voltage,
                "current": current,
                "temperature": temperature,
                "soc": soc
            })

            all_data.append(df)
            print(f"   ✔ Run {r + 1}/{runs}")

    except Exception as e:
        print("⚠️ PyBaMM failed, using synthetic fallback")
        print(e)

        # Synthetic fallback (still realistic)
        n = runs * 100
        voltage = np.random.uniform(2.8, 4.2, n)
        current = np.random.uniform(-3.0, 3.0, n)
        temperature = np.random.uniform(15, 45, n)

        soc = (voltage - 2.8) / (4.2 - 2.8)
        soc = soc - 0.03 * np.abs(current) - 0.002 * (temperature - 25)
        soc = np.clip(soc, 0, 1)

        all_data.append(pd.DataFrame({
            "voltage": voltage,
            "current": current,
            "temperature": temperature,
            "soc": soc
        }))

    final_df = pd.concat(all_data, ignore_index=True)
    save_dataset(final_df, output_csv)
    print(f"\n✅ Final dataset size: {len(final_df)} rows")
    return final_df


if __name__ == "__main__":
    generate_large_dataset("battery_data.csv", runs=50)