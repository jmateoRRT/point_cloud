import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_xy_profiles(profiles: dict, xlim: tuple = None, ylim: tuple = None, title: str = None,
                     open_fig: bool = False, only_fit: bool = False, ZY = False):
    """
    Plots original profiles and optionally their fitted Gaussian curves using Plotly.

    Parameters:
    - profiles: Dictionary containing profiles with 'x' and 'y' data.
    - fitted_curves: Dictionary containing fitted Gaussian curves (optional).
    - xlim: Tuple specifying the x-axis limits.
    - ylim: Tuple specifying the y-axis limits.
    - title: Title for the plot (optional).
    - colors: List of colors to use for the traces (optional).
    """
    fig = go.Figure()

    # Default colors for each profile
    colors = ['blue', 'green', 'red', 'orange', 'purple']
    color_index = 0

    # Plot the original profiles
    for name, df in profiles.items():
        x_data = df['x'] if 'x' in df else df['z']
        y_data = df['y']

        if not only_fit:
            # Plot original profile
            fig.add_trace(go.Scatter(
                x=x_data,
                y=y_data,
                mode='lines',
                name=f"{name}",
                # line=dict(color=colors[color_index % len(colors)])
            ))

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

    # Set plot layout
    fig.update_layout(
        title="Fitted curves" if only_fit else (title or "2D Profiles"),
        xaxis_title="X" if ZY else "Z",
        yaxis_title="Y",
        xaxis=dict(range=xlim),
        yaxis=dict(range=ylim),
        template="plotly_white",
        showlegend=True
    )

    if open_fig:
        # Automatically open the plot in a new browser tab
        fig.write_html("temp_plot.html", auto_open=True)

    # Display the plot
    fig.show()


def plot_xyz_profiles(z_coords, x_values_list, y_values_list, z_values_list, xlim=None, ylim=None, title=None,
                      colors=None, open_fig: bool = False):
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
        template="plotly_white"
    )

    # Display the plot
    fig.show()

    if open_fig:
        # Automatically open the plot in a new browser tab
        fig.write_html("temp_plot.html", auto_open=True)



def plot_profiles_with_horizontal_line(profiles, y_value, xlim=None, ylim=None):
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

    for name in profiles:
        if name in profiles:
            df = profiles[name]
            fig.add_trace(go.Scatter(
                x=df['x'],
                y=df['y'],
                mode='lines',
                name=name
            ))
        else:
            print(f"Profile {name} not found.")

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
        showlegend=True
    )

    # Show plot in browser or notebook
    fig.show()


def plot_zy_profiles(*args, tolerance_x_axis=0, save_path=None):
    # TODO this function must plot ZY profiles
    pass


def get_standard_colors():
    """
    Returns a list of up to 15 standard colors to be used for plotting.
    If more than 15 profiles are provided, colors will cycle.
    """
    return [
        'blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'cyan',
        'magenta', 'yellow', 'black', 'lime', 'indigo', 'violet', 'grey'
    ]


def plot_fit_results(fit_results_df, fit_type='gaussian'):
    """
    Plots the fitting results using Plotly for Gaussian or Linear fits.

    Parameters:
    - fit_results_df: DataFrame containing the fitting parameters for each profile.
    - fit_type: Type of fit, either 'gaussian' or 'linear'.
    """

    if fit_type == 'gaussian':
        # First figure: Amplitude and Sigma with dual y-axes
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])

        # Add Amplitude trace to the first figure
        trace_amplitude = go.Scatter(
            x=fit_results_df['Profile_name'],
            y=fit_results_df['Amplitude (a)'],
            mode='lines+markers',
            name='Amplitude',
            line=dict(color='red')
        )
        fig1.add_trace(trace_amplitude, secondary_y=False)  # Amplitude uses primary y-axis

        # Add Sigma trace to the first figure
        trace_sigma = go.Scatter(
            x=fit_results_df['Profile_name'],
            y=fit_results_df['Std Dev (sigma)'],
            mode='lines+markers',
            name='Sigma',
            line=dict(color='blue')
        )
        fig1.add_trace(trace_sigma, secondary_y=True)  # Sigma uses secondary y-axis

        # Update layout for the first figure
        fig1.update_layout(
            title='Amplitude and Sigma vs Z Coordinate',
            xaxis_title='Z coordinate',
            template='plotly_white',
            showlegend=True
        )

        # Set y-axis titles for the first figure
        fig1.update_yaxes(title_text="Amplitude", secondary_y=False)
        fig1.update_yaxes(title_text="Sigma (Std Dev)", secondary_y=True)

        # Show the first figure (Amplitude and Sigma)
        fig1.show()

        # Second figure: Area
        fig2 = go.Figure()

        # Add Area trace to the second figure
        trace_area = go.Scatter(
            x=fit_results_df['Profile_name'],
            y=fit_results_df['Area (mm²)'],
            mode='lines+markers',
            name='Area',
            line=dict(color='green')
        )
        fig2.add_trace(trace_area)

        # Update layout for the second figure
        fig2.update_layout(
            title='Area vs Z Coordinate',
            xaxis_title='Z coordinate',
            yaxis_title='Area (mm²)',
            template='plotly_white',
            showlegend=True
        )

        # Show the second figure (Area)
        fig2.show()

    elif fit_type == 'linear':
        # Create a similar plot for linear fits if needed
        pass
