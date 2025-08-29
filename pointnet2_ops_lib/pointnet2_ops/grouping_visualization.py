import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch


def visualize_grouping_operation(xyz, new_xyz, grouped_features, save_path=None, show_plot=True):
    """
    Visualize the output of the grouping operation as a pointcloud.
    
    Parameters
    ----------
    xyz : torch.Tensor
        (B, N, 3) tensor of the xyz coordinates of the features
    new_xyz : torch.Tensor
        (B, npoint, 3) tensor of the new features' xyz (cluster centers)
    grouped_features : torch.Tensor
        (B, C, npoint, nsample) tensor of the grouped features
    save_path : str, optional
        Path to save the visualization as an image
    show_plot : bool
        Whether to display the plot
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib figure object
    """
    # Convert to numpy and take first batch
    xyz_np = xyz[0].cpu().numpy()  # (N, 3)
    new_xyz_np = new_xyz[0].cpu().numpy()  # (npoint, 3)
    
    # Extract the grouped xyz coordinates from grouped_features
    # grouped_features has shape (B, C, npoint, nsample) where C includes 3 xyz coordinates
    grouped_xyz = grouped_features[0, :3].cpu().numpy()  # (3, npoint, nsample)
    grouped_xyz = grouped_xyz.transpose(1, 2, 0)  # (npoint, nsample, 3)
    
    # Create figure
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Generate colors for each cluster
    n_clusters = new_xyz_np.shape[0]
    colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
    
    # Plot cluster centers
    ax.scatter(new_xyz_np[:, 0], new_xyz_np[:, 1], new_xyz_np[:, 2], 
               c=colors, s=100, marker='o', alpha=0.8, label='Cluster Centers')
    
    # Plot neighboring points for each cluster
    for i in range(n_clusters):
        cluster_points = grouped_xyz[i]  # (nsample, 3)
        
        # Filter out invalid points (those with all zeros or NaN)
        valid_mask = ~(np.isnan(cluster_points).any(axis=1) | (cluster_points == 0).all(axis=1))
        valid_points = cluster_points[valid_mask]
        
        if len(valid_points) > 0:
            # Use a slightly different shade of the same color for neighbors
            neighbor_color = colors[i] * 0.7  # Darker version of cluster color
            ax.scatter(valid_points[:, 0], valid_points[:, 1], valid_points[:, 2],
                      c=[neighbor_color], s=20, alpha=0.6, marker='.')
    
    # Plot all original points in background (light gray)
    ax.scatter(xyz_np[:, 0], xyz_np[:, 1], xyz_np[:, 2], 
               c='lightgray', s=5, alpha=0.3, marker='.', label='All Points')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'PointNet++ Grouping Operation Visualization\n{n_clusters} clusters')
    ax.legend()
    
    # Set equal aspect ratio
    max_range = np.array([xyz_np[:, 0].max() - xyz_np[:, 0].min(),
                          xyz_np[:, 1].max() - xyz_np[:, 1].min(),
                          xyz_np[:, 2].max() - xyz_np[:, 2].min()]).max() / 2.0
    
    mid_x = (xyz_np[:, 0].max() + xyz_np[:, 0].min()) * 0.5
    mid_y = (xyz_np[:, 1].max() + xyz_np[:, 1].min()) * 0.5
    mid_z = (xyz_np[:, 2].max() + xyz_np[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show_plot:
        plt.show()
    
    return fig


def visualize_grouping_operation_interactive(xyz, new_xyz, grouped_features, save_path=None):
    """
    Interactive visualization of the grouping operation using plotly.
    
    Parameters
    ----------
    xyz : torch.Tensor
        (B, N, 3) tensor of the xyz coordinates of the features
    new_xyz : torch.Tensor
        (B, npoint, 3) tensor of the new features' xyz (cluster centers)
    grouped_features : torch.Tensor
        (B, C, npoint, nsample) tensor of the grouped features
    save_path : str, optional
        Path to save the visualization as HTML
        
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly figure object
    """
    try:
        import plotly.graph_objects as go
        import plotly.express as px
    except ImportError:
        print("Plotly not available. Please install with: pip install plotly")
        return None
    # Convert to numpy and take first batch
    xyz_np = xyz[0].cpu().numpy()  # (N, 3)
    new_xyz_np = new_xyz[0].cpu().numpy()  # (npoint, 3)
    
    # Extract the grouped xyz coordinates from grouped_features
    # Note: grouped_xyz is relative to the centroid (new_xyz)
    grouped_xyz = grouped_features[0, :3].cpu().numpy()  # (3, npoint, nsample)
    grouped_xyz = grouped_xyz.transpose(1, 2, 0)  # (npoint, nsample, 3)

    # To plot the actual neighbor positions, add the centroid back
    # new_xyz_np: (npoint, 3)
    grouped_xyz_absolute = grouped_xyz + new_xyz_np[:, None, :]  # (npoint, nsample, 3)

    # Create figure
    fig = go.Figure()

    # Generate colors for each cluster
    n_clusters = new_xyz_np.shape[0]
    # px.colors.qualitative.Set3 only has 12 colors, so repeat if n_clusters > 12
    base_colors = px.colors.qualitative.Set3
    colors = [base_colors[i % len(base_colors)] for i in range(n_clusters)]

    # Add all original points
    fig.add_trace(go.Scatter3d(
        x=xyz_np[:, 0], y=xyz_np[:, 1], z=xyz_np[:, 2],
        mode='markers',
        marker=dict(size=2, color='lightgray', opacity=0.3),
        name='All Points',
        showlegend=True
    ))

    # Add cluster centers
    fig.add_trace(go.Scatter3d(
        x=new_xyz_np[:, 0], y=new_xyz_np[:, 1], z=new_xyz_np[:, 2],
        mode='markers',
        marker=dict(size=8, color=colors, opacity=0.8),
        name='Cluster Centers',
        showlegend=True
    ))

    # Add neighboring points for each cluster
    for i in range(n_clusters):
        cluster_points = grouped_xyz_absolute[i]  # (nsample, 3)

        # Filter out invalid points
        valid_mask = ~(np.isnan(cluster_points).any(axis=1) | (cluster_points == 0).all(axis=1))
        valid_points = cluster_points[valid_mask]

        if len(valid_points) > 0:
            fig.add_trace(go.Scatter3d(
                x=valid_points[:, 0], y=valid_points[:, 1], z=valid_points[:, 2],
                mode='markers',
                marker=dict(size=3, color=colors[i], opacity=0.6),
                name=f'Cluster {i} Neighbors',
                showlegend=True
            ))

    # Update layout
    fig.update_layout(
        title=f'PointNet++ Grouping Operation Visualization ({n_clusters} clusters)',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='cube'
        ),
        width=800,
        height=600
    )

    if save_path:
        fig.write_html(save_path)
    fig.show()
    
    return fig 