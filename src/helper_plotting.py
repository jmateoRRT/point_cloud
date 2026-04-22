import pandas as pd
from holoviews.ipython import display
import plotly.graph_objects as go
import plotly.subplots as sp
import plotly.io as pio
from IPython.display import HTML
from IPython.display import display as ipy_display
from IPython import get_ipython

def plot_xy_profiles(profiles: dict, xlim: tuple | None = None, ylim: tuple | None = None, title: str = None,
                     open_html: bool = False, only_fit: bool = False, ZY=False,
                     shade_outside: tuple | None = None, fig_width: int = 700):
    """
    Plots original profiles and optionally their fitted Gaussian curves using Plotly.

    Parameters:
    - profiles: Dictionary containing profiles with 'x' and 'y' data.
    - fitted_curves: Dictionary containing fitted Gaussian curves (optional).
    - xlim: Tuple specifying the x-axis limits.
    - ylim: Tuple specifying the y-axis limits.
    - title: Title for the plot (optional).
    - colors: List of colors to use for the traces (optional).
    - shade_outside: Optional (x_left, x_right) tuple. When provided, grey transparent bands are
        drawn outside this range to highlight the region where area is NOT calculated.
    """
    fig = go.Figure()

    # Default colors for each profile
    colors = ['blue', 'green', 'red', 'orange', 'purple']
    color_index = 0

    # Track whether the single "Baseline" legend entry has already been added
    _baseline_legend_shown = False

    # Plot the original profiles
    for name, df in profiles.items():
        x_data = df['x'] if 'x' in df else df['z']

        if isinstance(name, str) and name.startswith('fill_below'):
            # Area value may be encoded in the key as "fill_below@@3.52@@label"
            parts = name.split('@@')
            if len(parts) >= 2:
                area_label = f"Calculated Area ({parts[1]})"
            else:
                area_label = "Calculated Area"
            # Filled polygon for areas below the baseline
            fig.add_trace(go.Scatter(
                x=df['x'],
                y=df['y'],
                fill='toself',
                mode='none',
                name=area_label,
                showlegend=True,
                fillcolor='rgba(0,255,0,0.3)'  # Semi-transparent green
            ))
        elif not only_fit:
            y_data = df['y']
            if isinstance(name, str) and name.startswith('baseline'):
                # All baseline traces share a single "Baseline" legend entry
                trace = go.Scatter(
                    x=x_data,
                    y=y_data,
                    mode='lines',
                    name='Baseline',
                    showlegend=not _baseline_legend_shown,
                    line=dict(dash='dash'),
                )
                _baseline_legend_shown = True
            else:
                trace = go.Scatter(
                    x=x_data,
                    y=y_data,
                    mode='lines',
                    name=f"{name}",
                    # line=dict(color=colors[color_index % len(colors)])
                )
            fig.add_trace(trace)

        # If fitted curves are included, plot as well
        if 'y_fitted' in df:
            fig.add_trace(go.Scatter(
                x=x_data,
                y=df['y_fitted'],
                mode='lines',
                name=f"{name}_fit",
                # line=dict(dash='dash', color=colors[color_index % len(colors)])
            ))

        color_index += 1

    # Shade regions outside the area-calculation bounds
    if shade_outside is not None:
        x_band_left, x_band_right = shade_outside
        all_x = pd.concat(
            [df[['x']] for df in profiles.values() if 'x' in df.columns],
            ignore_index=True
        )['x']
        x_min_data, x_max_data = all_x.min(), all_x.max()
        band_color = "rgba(180, 180, 180, 0.25)"
        fig.add_vrect(x0=x_min_data, x1=x_band_left, fillcolor=band_color, line_width=0, layer="below")
        fig.add_vrect(x0=x_band_right, x1=x_max_data, fillcolor=band_color, line_width=0, layer="below")

    # Set plot layout
    fig.update_layout(
        title="Fitted curves" if only_fit else (title or "2D Profiles"),
        xaxis_title="X" if ZY else "Z",
        yaxis_title="Y",
        xaxis=dict(range=xlim),
        yaxis=dict(range=ylim),
        template="plotly_white",
        showlegend=True,
        width=fig_width,
    )

    if open_html:
        # Automatically open the plot in a new browser tab
        fig.write_html("temp_plot.html", auto_open=True)

    # Display the plot
    fig.show()


def plot_xyz_profiles(z_coords, x_values_list, y_values_list, z_values_list, xlim=None, ylim=None, title=None,
                      colors=None, open_fig: bool = False, fig_width: int = 700):
    """
    Plots 3D profiles using Plotly based on the given X, Y, Z values.

    Parameters:
        z_coords (list): List of Z coordinates used for each profile.
        x_values_list (list of arrays): List of arrays containing X values for each profile.
        y_values_list (list of arrays): List of arrays containing Y values for each profile.
        z_values_list (list of arrays): List of arrays containing Z values for each profile.
        xlim (tuple): Limits for the X-axis (optional).
        ylim (tuple): Limits for the Y-axis (optional).
        title (str): Title of the plot (optional).
        colors (list): List of colors to use for each profile (optional).

    Returns:
        fig: The Plotly figure containing the 3D plot.
    """
    fig = go.Figure()

    # Default color palette if not provided
    if not colors:
        colors = ['blue', 'green', 'red', 'orange', 'purple']
    color_index = 0

    # Plot each profile in 3D
    for i, (x_values, y_values, z_values) in enumerate(zip(x_values_list, y_values_list, z_values_list)):
        fig.add_trace(go.Scatter3d(
            x=x_values,
            y=y_values,
            z=z_values,
            mode='lines',
            # line=dict(color=colors[color_index % len(colors)]),
            name=f"Z={z_coords[i]}"
        ))
        color_index += 1

    # Set layout properties
    fig.update_layout(
        title=title or "3D Profiles",
        scene=dict(
            xaxis=dict(title="X", range=xlim),
            yaxis=dict(title="Y", range=ylim),
            zaxis=dict(title="Z"),
        ),
        template="plotly_white",
        width=fig_width,
    )

    # Display the plot
    fig.show()

    if open_fig:
        # Automatically open the plot in a new browser tab
        fig.write_html("temp_plot.html", auto_open=True)


def plot_profiles_with_horizontal_line(profiles, y_value, xlim=None, ylim=None, fig_width: int = 700):
    """
    Helper function to plot profiles with a horizontal line using Plotly.

    Parameters:
    - profiles: Dictionary of profiles (each profile is a DataFrame with 'x' and 'y' columns).
    - y_value: The Y coordinate at which to plot the horizontal line.
    - xlim: Optional tuple to define the x-axis limits.
    - ylim: Optional tuple to define the y-axis limits.
    - selected_names: List of profiles to plot. If None, all profiles are plotted.
    """

    fig = go.Figure()

    for name, df in profiles.items():
        fig.add_trace(go.Scatter(
            x=df['x'],
            y=df['y'],
            mode='lines',
            name=name
        ))

    # Add horizontal line at y_value
    fig.add_hline(y=y_value, line_color='red', line_dash='dash', annotation_text=f"y={y_value}")

    # Update layout with axis limits and labels
    fig.update_layout(
        title=f'2D Profiles and Horizontal Line at y={y_value}',
        xaxis_title='X',
        yaxis_title='Y',
        xaxis=dict(range=xlim),
        yaxis=dict(range=ylim),
        template='plotly_white',
        showlegend=True,
        width=fig_width,
    )

    # Show plot in browser or notebook
    fig.show()



def get_standard_colors():
    """
    Returns a list of up to 15 standard colors to be used for plotting.
    If more than 15 profiles are provided, colors will cycle.
    """
    return [
        'blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'cyan',
        'magenta', 'yellow', 'black', 'lime', 'indigo', 'violet', 'grey'
    ]


def plot_fit_results(fit_results_df, fit_overview: pd.DataFrame = None, open_html=False, title=None, fix_axis: bool = False, fig_width: int = 700):
    """
    Plots the fitting results and statistical summary using Plotly for interactive Gaussian fits.

    Parameters:
    - fit_results_df: DataFrame containing the fitting parameters for each profile.
    - stats_df: DataFrame containing mean and standard deviation of the fitting parameters.
    - open_html: Boolean to open the plot in HTML files for external viewing.
    - title: Optional string to prepend to plot titles.
    - fix_axis: Boolean to fix the y-axis limits for the box plots.
    """

    title = "Gauss" if title is None else title
    y_pad = 0.5  # 40% padding for y-axis

    # First figure: Amplitude and Sigma
    fig1 = sp.make_subplots(specs=[[{"secondary_y": True}]])

    amplitude_min, amplitude_max = fit_results_df['Amplitude (a)'].min(), fit_results_df['Amplitude (a)'].max()
    sigma_min, sigma_max = fit_results_df['Std Dev (σ)'].abs().min(), fit_results_df['Std Dev (σ)'].abs().max()
    amp_y_range = [amplitude_min - y_pad * abs(amplitude_max - amplitude_min),
                   amplitude_max + y_pad * abs(amplitude_max - amplitude_min)]
    sigma_y_range = [sigma_min - y_pad * abs(sigma_max - sigma_min), sigma_max + y_pad * abs(sigma_max - sigma_min)]

    # Plot Amplitude
    fig1.add_trace(
        go.Scatter(x=fit_results_df['Z'], y=fit_results_df['Amplitude (a)'], mode='lines+markers',
                   name="Amplitude (a)", line=dict(color='red')), secondary_y=False)
    fig1.update_yaxes(title_text="Amplitude (a)", range=amp_y_range, showline=True, zeroline=True,
                      secondary_y=False)

    # Plot Sigma
    fig1.add_trace(go.Scatter(x=fit_results_df['Z'], y=fit_results_df['Std Dev (σ)'].abs(),
                              mode='lines+markers', name="Std Dev (σ)", line=dict(color='blue')),
                   secondary_y=True)
    fig1.update_yaxes(title_text="Std Dev (σ)", range=sigma_y_range, showline=True, zeroline=True,
                      secondary_y=True)

    fig1.update_layout(
        title=f"{title} - Amplitude and Sigma vs Z coordinate",
        xaxis_title="Profile Name",
        plot_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='lightgrey'),
        yaxis=dict(showgrid=True, gridcolor='lightgrey'),
        yaxis2=dict(showgrid=True, gridcolor='lightgrey'),
        width=fig_width,
    )

    # Add reference lines if stats are provided
    if fit_overview is not None:
        def _get_mean(param_name):
            rows = fit_overview[fit_overview['Parameter'] == param_name]
            return rows['Mean'].iloc[0] if not rows.empty else None

        mean_amp = _get_mean('Amplitude (a)')
        mean_sigma = _get_mean('Std Dev (σ)')
        if mean_amp is not None:
            fig1.add_hline(y=mean_amp, line=dict(color='red', dash="dash"), secondary_y=False)
        if mean_sigma is not None:
            fig1.add_hline(y=mean_sigma, line=dict(color='blue', dash="dash"), secondary_y=True)

    fig1.show()

    # Second figure: Area plot
    fig2 = go.Figure()

    area_min, area_max = fit_results_df['Area (mm²)'].min(), fit_results_df['Area (mm²)'].max()
    area_y_range = [area_min - y_pad * abs(area_max - area_min), area_max + y_pad * abs(area_max - area_min)]

    fig2.add_trace(
        go.Scatter(x=fit_results_df['Z'], y=fit_results_df['Area (mm²)'], mode='lines+markers',
                   name="Area (mm²)", line=dict(color='green')))
    fig2.update_yaxes(title_text="Area (mm²)", range=area_y_range)
    fig2.update_layout(
        title=f"{title} - Area vs Z coordinate",
        xaxis_title="Profile Name",
        plot_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='lightgrey'),
        yaxis=dict(showgrid=True, gridcolor='lightgrey'),
        width=fig_width,
    )

    if fit_overview is not None:
        mean_area = _get_mean('Area (mm²)')
        if mean_area is not None:
            fig2.add_hline(y=mean_area, line=dict(color='green', dash="dash"))

    fig2.show()

    # Third figure: Box plot


    if fit_overview is not None:
        # Third figure: Box plots for Amplitude, Sigma, and Mean (mu)
        fig3 = sp.make_subplots(rows=1, cols=3,
                                subplot_titles=["Amplitude (a)", "Sigma (σ)", "Mean (mu)"])

        # Compute y-ranges for each box plot, or set fixed ranges if fix_axis is True
        amplitude_range = [-0.3, 0] if fix_axis else [
            amplitude_min - y_pad * abs(amplitude_max - amplitude_min),
            amplitude_max + y_pad * abs(amplitude_max - amplitude_min)]
        sigma_range = [0, 6] if fix_axis else [
            sigma_min - y_pad * abs(sigma_max - sigma_min),
            sigma_max + y_pad * abs(sigma_max - sigma_min)]
        mean_min, mean_max = fit_results_df['Mean (mu)'].min(), fit_results_df['Mean (mu)'].max()
        mean_range = [-5, 5] if fix_axis else [
            mean_min - y_pad * abs(mean_max - mean_min),
            mean_max + y_pad * abs(mean_max - mean_min)]

        # Box plot for Amplitude
        fig3.add_trace(go.Box(y=fit_results_df['Amplitude (a)'], name="Amplitude (a)", marker_color='red'), row=1, col=1)
        fig3.update_yaxes(range=amplitude_range, showgrid=True, gridcolor='lightgrey', row=1, col=1)

        # Box plot for Std Dev (σ)
        fig3.add_trace(go.Box(y=fit_results_df['Std Dev (σ)'].abs(), name="Std Dev (σ)", marker_color='green'),
                       row=1, col=2)
        fig3.update_yaxes(range=sigma_range, showgrid=True, gridcolor='lightgrey', row=1, col=2)

        # Box plot for Mean (mu)
        fig3.add_trace(go.Box(y=fit_results_df['Mean (mu)'], name="Mean (mu)", marker_color='blue'), row=1, col=3)
        fig3.update_yaxes(range=mean_range, showgrid=True, gridcolor='lightgrey', row=1, col=3)

        fig3.update_layout(
            title=f"{title} | {fit_overview['Mean'][0]} | {fit_overview['Standard Deviation'][0]}",
            height=400,
            showlegend=False,
            plot_bgcolor='white',
            width=fig_width,
        )
        fig3.show()

    # Display table with rounded stats. Apply rounding only to numeric rows in 'Mean' and 'Standard Deviation' columns
        stats_display = fit_overview.copy()  # Make a copy to keep the original intact
        stats_display['Mean'] = stats_display['Mean'].apply(lambda x: round(x, 2) if isinstance(x, (int, float)) else x)
        stats_display['Standard Deviation'] = stats_display['Standard Deviation'].apply(
            lambda x: round(x, 2) if isinstance(x, (int, float)) else x)
        display(stats_display)

    else:
        fig3 = None

    if open_html:
        pio.write_html(fig1, file="amplitude_sigma_plot.html", auto_open=True)
        pio.write_html(fig2, file="area_plot.html", auto_open=True)
        pio.write_html(fig3, file="box_plot.html", auto_open=True) if fig3 else None


def plot_3d(df, name=None, fig_width: int = 700):
    """
    Plots a 3D point cloud with color gradient based on the 'y' (depth) coordinate.

    Parameters:
    - df (pd.DataFrame): DataFrame containing 'x', 'y', 'z' columns for the point cloud.
    - name (str): Optional name for the plot title.
    """
    if not all(col in df.columns for col in ['x', 'y', 'z']):
        raise ValueError("DataFrame must contain 'x', 'y', and 'z' columns.")

    # Extract x, y, z columns
    x = df['x']
    y = df['y']
    z = df['z']

    # Create 3D scatter plot
    fig = go.Figure(
        data=go.Scatter3d(
            x=x,
            y=z,
            z=y,  # Adjusted axis: z becomes the "depth"
            mode='markers',
            marker=dict(
                size=3,
                color=y,  # Color based on depth (y)
                colorscale='Viridis',  # Gradient color scale
                colorbar=dict(title="Depth (y)"),
            )
        )
    )

    # Update layout for better visualization
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Z',
            zaxis_title='Y (Depth)',
        ),
        title=f"3D Point Cloud - {name}" if name else "3D Point Cloud",
        margin=dict(l=0, r=0, b=0, t=40),
        width=fig_width,
    )

    fig.show()


def plot_area_vs_z(area_df: pd.DataFrame, name: str = "", source: str = "", kpi_z_range: tuple = None, fig_width: int = 700):
    """
    Plot area-below-line vs Z for a single dataset, with mean ± std reference lines.

    Parameters:
    - area_df: DataFrame with columns ['Z', 'Area below line'].
    - name: Dataset name used in the title/legend.
    - source: Profile source label used in the title.
    - kpi_z_range: Optional (z_min, z_max) tuple. When provided, draws a shaded band
      highlighting the stable Z region used for KPI calculation, and adds KPI mean ± std lines.
    """
    fig = go.Figure()

    # Shaded KPI band (drawn first so it sits behind the data)
    if kpi_z_range is not None:
        fig.add_vrect(
            x0=kpi_z_range[0], x1=kpi_z_range[1],
            fillcolor="lightblue", opacity=0.25,
            layer="below", line_width=0,
            annotation_text="KPI zone", annotation_position="top left",
        )
        kpi_df = area_df[
            (area_df['Z'] >= kpi_z_range[0]) &
            (area_df['Z'] <= kpi_z_range[1]) &
            (area_df['Area below line'] > 0)
        ]
        if not kpi_df.empty:
            kpi_mean = kpi_df['Area below line'].mean()
            kpi_std = kpi_df['Area below line'].std()
            fig.add_hline(y=kpi_mean, line_dash="dash", line_color="steelblue",
                          annotation_text=f"KPI Mean: {kpi_mean:.3f}", annotation_position="top left")
            fig.add_hline(y=kpi_mean + kpi_std, line_dash="dot", line_color="steelblue",
                          annotation_text=f"KPI +Std: {kpi_mean + kpi_std:.3f}", annotation_position="top left")
            fig.add_hline(y=kpi_mean - kpi_std, line_dash="dot", line_color="steelblue",
                          annotation_text=f"KPI -Std: {kpi_mean - kpi_std:.3f}", annotation_position="top left")

    fig.add_trace(go.Scatter(
        x=area_df['Z'],
        y=area_df['Area below line'],
        mode='lines+markers',
        name=f'{name}: Area below line per profile'
    ))

    # Full mean ± std — only shown when no KPI zone is set (would clutter the KPI view)
    if kpi_z_range is None:
        mean_area = area_df['Area below line'].mean()
        std_area = area_df['Area below line'].std()
        fig.add_hline(y=mean_area, line_dash="dash", line_color="red",
                      annotation_text=f"Mean: {mean_area:.3f}", annotation_position="top right")
        fig.add_hline(y=mean_area + std_area, line_dash="dot", line_color="orange",
                      annotation_text=f"+Std: {mean_area + std_area:.3f}", annotation_position="top right")
        fig.add_hline(y=mean_area - std_area, line_dash="dot", line_color="orange",
                      annotation_text=f"-Std: {mean_area - std_area:.3f}", annotation_position="top right")
    fig.update_layout(
        title=f"{name}: Area below line vs Z ({source})",
        xaxis_title="Z coordinate",
        yaxis_title="Area below line",
        yaxis=dict(range=[0, None]),
        width=fig_width,
    )
    fig.show()
    return fig


def plot_areas_comparison(*items, title: str = "Area Comparison", fig_width: int = 700, color_map: dict = None):
    """
    Plot Area vs Z from any mix of datasets on the same graph.

    Each item can be:
    - A DataSetXYZ instance → label taken from .name, data from .area_results_df
    - A tuple (label: str, area_df: pd.DataFrame) → for loaded/archived profiles

    Examples::

        # Same-week comparison
        plot_areas_comparison(dsRP_L, dsRP_R, title="Resulting Plates")

        # Mix current and archived
        old = load_area_profiles("week50_profiles.json")
        plot_areas_comparison(dsRP_L, old["RP_L"], title="RP_L: week 51 vs 50")

        # All wear plates
        plot_areas_comparison(dsWP_LB, dsWP_LO, dsWP_RB, dsWP_RO, title="Wear Plates")
    """
    fig = go.Figure()
    for item in items:
        if hasattr(item, 'area_results_df'):
            name = item.name
            df = item.area_results_df
        elif isinstance(item, tuple) and len(item) == 2:
            name, df = item
        else:
            continue
        if df is None or (hasattr(df, 'empty') and df.empty):
            continue
        trace_color = color_map.get(name) if color_map else None
        fig.add_trace(go.Scatter(
            x=df['Z'],
            y=df['Area below line'],
            mode='lines+markers',
            name=name,
            **(dict(line=dict(color=trace_color), marker=dict(color=trace_color)) if trace_color else {}),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Z Coordinate",
        yaxis_title="Area below line",
        hovermode='x unified',
        width=fig_width,
    )
    html_str = fig.to_html(full_html=False, include_plotlyjs='cdn')
    try:
        ip = get_ipython()
        ip.display_pub.publish({'text/html': html_str, 'text/plain': ''}, {})
    except Exception:
        ipy_display(HTML(html_str))
    return fig
