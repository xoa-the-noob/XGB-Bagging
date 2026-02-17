import matplotlib.pyplot as plt
import re
import pandas as pd
import seaborn as sns

def parse_and_plot(filename):
    data = []
    
    # ---------------------------------------------------------
    # 1. PARSE THE LOG FILE
    # ---------------------------------------------------------
    # Regex to find: [Client X] Round Y | Type MAE = Z
    pattern = re.compile(r"\[Client (\d+)\].*Round (\d+) \| (Train|Val) MAE = ([\d.]+)")

    try:
        with open(filename, "r") as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    data.append({
                        "Client": int(match.group(1)),
                        "Round": int(match.group(2)),
                        "Type": match.group(3), # 'Train' or 'Val'
                        "MAE": float(match.group(4))
                    })
    except FileNotFoundError:
        print(f"Error: File {filename} not found.")
        return

    if not data:
        print("No data found in file.")
        return

    # Convert to DataFrame for easier plotting
    df = pd.DataFrame(data)
    
    # Sort by round to ensure lines connect correctly
    df = df.sort_values(by=["Client", "Round"])

    # ---------------------------------------------------------
    # 2. PLOT CONFIGURATION
    # ---------------------------------------------------------
    # We create 2 subplots: One for Validation (Top), One for Training (Bottom)
    fig, axes = plt.subplots(2, 1, figsize=(12, 12), sharex=True)
    
    # Define distinct colors for clients
    clients = sorted(df["Client"].unique())
    palette = sns.color_palette("bright", n_colors=len(clients))
    
    # ---------------------------------------------------------
    # 3. PLOT VALIDATION MAE
    # ---------------------------------------------------------
    sns.lineplot(
        data=df[df["Type"] == "Val"], 
        x="Round", 
        y="MAE", 
        hue="Client", 
        palette=palette,
        style="Client",
        markers=False,
        dashes=False,
        linewidth=2,
        ax=axes[0]
    )
    axes[0].set_title("Validation MAE per Client (Log Scale)", fontsize=14, fontweight='bold')
    axes[0].set_ylabel("MAE (Log Scale)", fontsize=12)
    axes[0].set_yscale("log") # CRITICAL: Handles the massive difference in errors
    axes[0].grid(True, which="both", ls="--", alpha=0.5)
    axes[0].legend(title="Client ID", bbox_to_anchor=(1.05, 1), loc='upper left')

    # ---------------------------------------------------------
    # 4. PLOT TRAINING MAE
    # ---------------------------------------------------------
    sns.lineplot(
        data=df[df["Type"] == "Train"], 
        x="Round", 
        y="MAE", 
        hue="Client", 
        palette=palette,
        style="Client",
        markers=False,
        dashes=False,
        linewidth=2,
        ax=axes[1]
    )
    axes[1].set_title("Training MAE per Client (Log Scale)", fontsize=14, fontweight='bold')
    axes[1].set_ylabel("MAE (Log Scale)", fontsize=12)
    axes[1].set_xlabel("Round", fontsize=12)
    axes[1].set_yscale("log") # CRITICAL
    axes[1].grid(True, which="both", ls="--", alpha=0.5)
    axes[1].legend().remove() # Remove legend from bottom plot (same as top)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Ensure you have seaborn installed: pip install seaborn
    parse_and_plot("whole1.txt")