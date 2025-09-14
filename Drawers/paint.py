import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.proj3d import proj_transform
from matplotlib.colors import to_rgba
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- BaseDrawer.py (与之前相同) ---
class Arrow3D(FancyArrowPatch):
    def __init__(self, x, y, z, dx, dy, dz, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._xyz = (x, y, z)
        self._dxdydz = (dx, dy, dz)

    def draw(self, renderer):
        x1, y1, z1 = self._xyz
        dx, dy, dz = self._dxdydz
        x2, y2, z2 = (x1 + dx, y1 + dy, z1 + dz)
        xs, ys, zs = proj_transform((x1, x2), (y1, y2), (z1, z2), self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        super().draw(renderer)

    def do_3d_projection(self, renderer=None):
        x1, y1, z1 = self._xyz
        dx, dy, dz = self._dxdydz
        x2, y2, z2 = (x1 + dx, y1 + dy, z1 + dz)
        xs, ys, zs = proj_transform((x1, x2), (y1, y2), (z1, z2), self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)

class BaseDrawer:
    def __init__(self, ax: Axes3D, show_body_axis: bool = False):
        self.ax = ax
        self.show_body_axis = show_body_axis
        self.arm_length = 0.25

    def _draw_cylinder(self, center, height, radius, rotation_matrix, color="white", alpha=1.0, closed=False):
        theta = np.linspace(0, 2 * np.pi, 30)
        z = np.linspace(-height / 2, height / 2, 2)
        theta_grid, z_grid = np.meshgrid(theta, z)
        x_grid, y_grid = radius * np.cos(theta_grid), radius * np.sin(theta_grid)
        cylinder_points = np.array([x_grid, y_grid, z_grid])
        rotated_points = np.einsum("ij,jkl->ikl", rotation_matrix, cylinder_points)
        x_cyl, y_cyl, z_cyl = rotated_points + np.array(center)[:, np.newaxis, np.newaxis]
        self.ax.plot_surface(x_cyl, y_cyl, z_cyl, color=color, alpha=alpha, zorder=1)
        if closed:
            for z_pos in [-height / 2, height / 2]:
                circle_x, circle_y, circle_z = radius * np.cos(theta), radius * np.sin(theta), np.ones_like(theta) * z_pos
                circle_points = np.array([circle_x, circle_y, circle_z])
                rotated_circle = np.einsum("ij,jk->ik", rotation_matrix, circle_points)
                circle_x_rot, circle_y_rot, circle_z_rot = rotated_circle + np.array(center)[:, np.newaxis]
                verts = [list(zip(circle_x_rot, circle_y_rot, circle_z_rot))]
                circle_color = to_rgba(color, alpha)
                self.ax.add_collection3d(Poly3DCollection(verts, facecolors=circle_color, edgecolors=circle_color, zorder=2))

# --- QuadcopterDrawer.py (与之前相同) ---
class QuadcopterDrawer(BaseDrawer):
    def __init__(self, ax: Axes3D, draw_level: int = 1, show_body_axis: bool = False, arm_length: float = 0.2, arm_angle: float = np.pi * 65 / 180, quad_type: str = "X", arm_color: str = "black", front_color: str = "chartreuse", back_color: str = "deepskyblue", body_top_color: str = "gray", body_side_color: str = "black", body_edge_color: str = "white", body_alpha: float = 0.5):
        super().__init__(ax=ax, show_body_axis=show_body_axis)
        self.arm_length = arm_length
        self.arm_angle = arm_angle
        self.body_alpha = body_alpha
        self.front_color = front_color
        self.back_color = back_color
        self.arm_color = arm_color
        self.body_side_color = body_side_color
        self.body_edge_color = body_edge_color
        self._compute_body_data()

    def _compute_body_data(self):
        self.base_height = 0.02 * self.arm_length
        self.body_height = 0.4 * self.arm_length
        self.half_size_l, self.half_size_w = self.arm_length * 0.8 / 2, self.arm_length * 0.5 / 2

    def draw(self, position: np.ndarray, attitude: np.ndarray):
        R = Rotation.from_quat(attitude).as_matrix()
        self._draw_propeller(position, R)
        self._draw_body(position, R)

    def _draw_propeller(self, position, rotation_matrix):
        x, y, z = position
        arms = np.array([[self.arm_length * np.cos(self.arm_angle), -self.arm_length * np.cos(self.arm_angle), 0], [self.arm_length * np.cos(self.arm_angle), self.arm_length * np.cos(self.arm_angle), 0], [-self.arm_length * np.cos(self.arm_angle), -self.arm_length * np.cos(self.arm_angle), 0], [-self.arm_length * np.cos(self.arm_angle), self.arm_length * np.cos(self.arm_angle), 0]])
        arms_world = np.array([np.dot(rotation_matrix, arm) for arm in arms])
        for i, arm in enumerate(arms_world):
            end_point = position + arm
            self.ax.plot([x, end_point[0]], [y, end_point[1]], [z, end_point[2]], color=self.arm_color, linewidth=2, zorder=3)
            prop_color = self.front_color if i < 2 else self.back_color
            circle_radius, circle_height = 0.4 * self.arm_length, 0.01
            end_point_prop = end_point + np.dot(rotation_matrix, np.array([0, 0, 0.02]))
            self._draw_cylinder(end_point_prop, circle_height, circle_radius, rotation_matrix, color=prop_color, alpha=0.9, closed=True)

    def _draw_body(self, position, rotation_matrix):
        v = np.array([[-self.half_size_w, -self.half_size_l, self.base_height], [self.half_size_w, -self.half_size_l, self.base_height], [self.half_size_w, self.half_size_l, self.base_height], [-self.half_size_w, self.half_size_l, self.base_height], [-self.half_size_w, -self.half_size_l, self.base_height + self.body_height], [self.half_size_w, -self.half_size_l, self.base_height + self.body_height], [self.half_size_w, self.half_size_l, self.base_height + self.body_height], [-self.half_size_w, self.half_size_l, self.base_height + self.body_height]])
        v_world = np.array([np.dot(rotation_matrix, vertex) + position for vertex in v])
        faces = [[v_world[0], v_world[1], v_world[2], v_world[3]], [v_world[4], v_world[5], v_world[6], v_world[7]], [v_world[0], v_world[1], v_world[5], v_world[4]], [v_world[2], v_world[3], v_world[7], v_world[6]], [v_world[0], v_world[3], v_world[7], v_world[4]], [v_world[1], v_world[2], v_world[6], v_world[5]]]
        self.ax.add_collection3d(Poly3DCollection(faces, alpha=self.body_alpha, facecolors=self.body_side_color, edgecolors=self.body_edge_color, zorder=4))


# --- 静态绘图主函数 ---
def plot_figure_eight_static():
    try:
        df = pd.read_csv('simX.csv')
        df.columns = df.columns.str.strip()
        df.rename(columns={'Unnamed: 1': 'time', 'q0': 'qw', 'q1': 'qx', 'q2': 'qy', 'q3': 'qz'}, inplace=True)
        
        start_index = 800
        end_index = 1500
        trajectory_slice = df.iloc[start_index:end_index]

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_box_aspect([1, 1, 1])

        ax.plot(
            trajectory_slice['x'], trajectory_slice['y'], trajectory_slice['z'],
            color='purple', linewidth=2.5, label='Figure-Eight Path'
        )

        quad_drawer = QuadcopterDrawer(ax=ax, arm_length=0.25, body_alpha=0.7)
        
        snapshot_indices = np.linspace(start_index, end_index - 1, 30, dtype=int)
        
        for index in snapshot_indices:
            position = df.loc[index, ['x', 'y', 'z']].values
            attitude = df.loc[index, ['qx', 'qy', 'qz', 'qw']].values
            quad_drawer.draw(position, attitude)
            
        x_min, y_min, z_min = trajectory_slice[['x', 'y', 'z']].min()
        x_max, y_max, z_max = trajectory_slice[['x', 'y', 'z']].max()
        center = np.array([x_min, y_min, z_min]) + (np.array([x_max, y_max, z_max]) - np.array([x_min, y_min, z_min])) / 2
        plot_range = (np.array([x_max, y_max, z_max]) - np.array([x_min, y_min, z_min])).max() * 0.6
        
        ax.set_xlim(center[0] - plot_range, center[0] + plot_range)
        ax.set_ylim(center[1] - plot_range, center[1] + plot_range)
        ax.set_zlim(center[2] - plot_range, center[2] + plot_range)
        
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_zlabel('Z (meters)', fontsize=12)
        ax.set_title('Quadcopter Figure-Eight Trajectory', fontsize=16)
        ax.legend(loc='upper right')
        ax.grid(True, linestyle=':', linewidth=0.5)
        
        output_filename = 'figure_eight_trajectory.png'
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f"“8字形”轨迹图片已成功保存为 '{output_filename}'")

    except FileNotFoundError:
        print("错误：找不到 'simX.csv' 文件。请确保它与脚本在同一个目录下。")
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == '__main__':
    plot_figure_eight_static()