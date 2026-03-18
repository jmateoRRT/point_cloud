import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

def plot_box_plots(fit_results, boxpoints):
    """
    Generate box plots for amplitude, std dev, and area using Plotly.

    Parameters:
    - fit_results (dict): Dictionary where keys are labels and values are DataFrames.
    """
    # Prepare data for each plot
    amplitude_data = []
    std_dev_data = []
    area_data = []

    for label, df in fit_results.items():
        if 'Amplitude (a)' in df.columns:
            amplitude_data.append(
                go.Box(
                    y=-df['Amplitude (a)'],
                    name=label,
                    boxmean=True,
                    marker_color='red',
                    boxpoints=boxpoints
                )
            )
        if 'Std Dev (σ)' in df.columns:
            std_dev_data.append(
                go.Box(
                    y=df['Std Dev (σ)'],
                    name=label,
                    boxmean=True,
                    marker_color='blue',
                    boxpoints=boxpoints
                )
            )
        if 'Area (mm²)' in df.columns:
            area_data.append(
                go.Box(
                    y=abs(df['Area (mm²)']),
                    name=label,
                    boxmean=True,
                    marker_color='green',
                    boxpoints=boxpoints
                )
            )

    # Plot amplitude data
    if amplitude_data:
        fig1 = go.Figure(data=amplitude_data)
        fig1.update_layout(
            title="Amplitude",
            xaxis_title="Sample",
            yaxis_title="Amplitude (mm)"
        )
        fig1.show()

    # Plot standard deviation data
    if std_dev_data:
        fig2 = go.Figure(data=std_dev_data)
        fig2.update_layout(
            title="Standard Deviation (Sigma)",
            xaxis_title="Sample",
            yaxis_title="Sigma (mm)"
        )
        fig2.show()

    # Plot area data
    if area_data:
        fig3 = go.Figure(data=area_data)
        fig3.update_layout(
            title="Area",
            xaxis_title="Sample",
            yaxis_title="Area (mm²)"
        )
        fig3.show()


