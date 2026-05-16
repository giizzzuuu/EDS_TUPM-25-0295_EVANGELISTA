import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

class EngineeringDataPipeline:
    def __init__(self, file_path):
        self.file_path = file_path
        self.raw_data = None
        self.cleaned_data = None
        self.metrics = {}

    def ingest_data(self):
        """Task 1: Securely read the CSV data with error handling."""
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"Target file not found at: {self.file_path}")
            self.raw_data = pd.read_csv(self.file_path)
            print(f"[SUCCESS] Ingested raw dataset with shape: {self.raw_data.shape}")
        except Exception as e:
            print(f"[ERROR] Ingestion phase failed: {e}")

    def clean_data(self):
        """Task 2: Handle duplicates and drop nulls from the behavior log."""
        try:
            if self.raw_data is None:
                raise ValueError("No data available to clean. Ingest data first.")
            
            df = self.raw_data.drop_duplicates()
            df = df.dropna()
            
            self.cleaned_data = df.copy()
            
            os.makedirs('data', exist_ok=True)
            self.cleaned_data.to_csv('data/dataset_cleaned.csv', index=False)
            print(f"[SUCCESS] Cleaning phase finished. Saved records: {len(self.cleaned_data)}")
        except Exception as e:
            print(f"[ERROR] Cleaning phase failed: {e}")

    def perform_analytics(self, numeric_col_1, numeric_col_2):
        """Task 3: Compute high-level engineering metrics using NumPy arrays."""
        try:
            if self.cleaned_data is None:
                raise ValueError("No cleaned data found. Clean data first.")
            
            arr1 = self.cleaned_data[numeric_col_1].to_numpy()
            arr2 = self.cleaned_data[numeric_col_2].to_numpy()
            
            self.metrics[numeric_col_1] = {
                'mean': np.mean(arr1),
                'median': np.median(arr1),
                'std_dev': np.std(arr1),
                'variance': np.var(arr1)
            }
            
            correlation = np.corrcoef(arr1, arr2)[0, 1]
            
            print(f"\n=============================================")
            print(f"   ENGINEERING ANALYTICS REPORT (NumPy Engine) ")
            print(f"=============================================")
            for stat, val in self.metrics[numeric_col_1].items():
                print(f"* {stat.upper():<10}: {val:.4f}")
            print(f"* CORRELATION ({numeric_col_1} vs {numeric_col_2}): {correlation:.4f}")
            print(f"=============================================\n")
            
            return correlation
        except Exception as e:
            print(f"[ERROR] Analytics phase failed: {e}")

    def generate_plots(self, x_col, y_col):
        """Task 4: Build and export 3 static and 2 animated charts required by the rubric."""
        try:
            if self.cleaned_data is None:
                raise ValueError("No data available for plotting.")
            os.makedirs('outputs', exist_ok=True)
            
            # --- STATIC PLOT 1: SCATTER ---
            plt.figure(figsize=(8, 5))
            plt.scatter(self.cleaned_data[x_col], self.cleaned_data[y_col], alpha=0.5, color='crimson')
            plt.title(f'Dynamics Profile: {x_col} vs {y_col}')
            plt.xlabel(x_col)
            plt.ylabel(y_col)
            plt.grid(True)
            plt.savefig('outputs/static_scatter_plot.png', dpi=300)
            plt.close()
            
            # --- STATIC PLOT 2: HISTOGRAM ---
            plt.figure(figsize=(8, 5))
            plt.hist(self.cleaned_data[x_col], bins=30, color='royalblue', edgecolor='black', alpha=0.7)
            plt.title(f'Statistical Distribution of {x_col}')
            plt.xlabel(x_col)
            plt.ylabel('Frequency Density')
            plt.grid(True)
            plt.savefig('outputs/static_histogram.png', dpi=300)
            plt.close()

            # --- STATIC PLOT 3: BOXPLOT ---
            plt.figure(figsize=(6, 5))
            plt.boxplot(self.cleaned_data[x_col], patch_artist=True, boxprops=dict(facecolor='lightblue'))
            plt.title(f'Boxplot Distribution of {x_col}')
            plt.ylabel(x_col)
            plt.grid(True)
            plt.savefig('outputs/static_boxplot.png', dpi=300)
            plt.close()
            print("[SUCCESS] All 3 static graphs saved successfully inside 'outputs/'.")

            # --- PREPPING SUBSET FOR ANIMATION (First 100 rows for smooth rendering) ---
            anim_df = self.cleaned_data.head(100).reset_index(drop=True)
            
            # --- ANIMATED PLOT 1: Brake Pressure Profile over Time ---
            fig, ax = plt.subplots(figsize=(8, 4))
            line, = ax.plot([], [], color='red', lw=2)
            ax.set_xlim(0, 100)
            ax.set_ylim(anim_df[x_col].min() - 5, anim_df[x_col].max() + 5)
            ax.set_title(f'Animated Trend: {x_col} Timeline')
            ax.set_xlabel('Sequence Frames')
            ax.set_ylabel(x_col)
            ax.grid(True)

            def update_anim1(frame):
                line.set_data(range(frame), anim_df[x_col].iloc[:frame])
                return line,

            ani1 = animation.FuncAnimation(fig, update_anim1, frames=len(anim_df), blit=True)
            ani1.save('outputs/animation_brake_timeline.gif', writer='pillow', fps=10)
            plt.close()

            # --- ANIMATED PLOT 2: Speed Profile over Time ---
            fig, ax = plt.subplots(figsize=(8, 4))
            line, = ax.plot([], [], color='blue', lw=2)
            ax.set_xlim(0, 100)
            ax.set_ylim(anim_df[y_col].min() - 5, anim_df[y_col].max() + 5)
            ax.set_title(f'Animated Trend: {y_col} Timeline')
            ax.set_xlabel('Sequence Frames')
            ax.set_ylabel(y_col)
            ax.grid(True)

            def update_anim2(frame):
                line.set_data(range(frame), anim_df[y_col].iloc[:frame])
                return line,

            ani2 = animation.FuncAnimation(fig, update_anim2, frames=len(anim_df), blit=True)
            ani2.save('outputs/animation_speed_timeline.gif', writer='pillow', fps=10)
            plt.close()
            print("[SUCCESS] Both animated timeline sequence GIFs saved successfully inside 'outputs/'.")

        except Exception as e:
            print(f"[ERROR] Visualization phase failed: {e}")

# ==========================================
# EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    raw_data_path = "data/Driver_Behavior.csv"
    pipeline = EngineeringDataPipeline(file_path=raw_data_path)
    
    pipeline.ingest_data()
    pipeline.clean_data()
    pipeline.perform_analytics(numeric_col_1="brake_pressure", numeric_col_2="speed_kmph")
    pipeline.generate_plots(x_col="brake_pressure", y_col="speed_kmph")