import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation
import warnings

# 从您的文件中导入无人机绘图类
from QuadcopterDrawer import QuadcopterDrawer

warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- 动画脚本主函数 ---
def generate_master_animation():
    # --- 【总控制开关】 ---
    # 1. 选择轨迹范围
    # 'full':         使用完整的飞行数据
    # 'figure_eight': 只截取“8字形”轨迹部分
    TRAJECTORY_MODE = 'figure_eight' 

    # 2. 选择动画风格
    # 'live_drone':   只显示一个实时移动的无人机
    # 'cumulative':   保留所有无人机模型，形成累积轨迹
    # 'follow_cam':   跟随无人机的第三人称视角
    ANIMATION_STYLE = 'follow_cam'
    
    try:
        df = pd.read_csv('simX.csv')
        df.columns = df.columns.str.strip()
        df.rename(columns={'Unnamed: 1': 'time', 'q0': 'qw', 'q1': 'qx', 'q2': 'qy', 'q3': 'qz'}, inplace=True)

        if TRAJECTORY_MODE == 'figure_eight':
            start_index, end_index = 800, 1300
            active_df = df.iloc[start_index:end_index].copy().reset_index(drop=True)
        else:
            active_df = df
        
        positions = active_df[['x', 'y', 'z']].values
        attitudes = active_df[['qx', 'qy', 'qz', 'qw']].values
        
        fig = plt.figure(figsize=(16, 9))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_box_aspect([1, 1, 1])

        x_min, y_min, z_min = positions.min(axis=0); x_max, y_max, z_max = positions.max(axis=0)
        center = (np.array([x_min, y_min, z_min]) + np.array([x_max, y_max, z_max])) / 2
        plot_range = (np.array([x_max, y_max, z_max]) - np.array([x_min, y_min, z_min])).max() * 0.7
        
        ax.set_xlim(center[0] - plot_range, center[0] + plot_range)
        ax.set_ylim(center[1] - plot_range, center[1] + plot_range)
        ax.set_zlim(center[2] - plot_range, center[2] + plot_range)

        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], color='purple', linestyle='--', linewidth=1.5, alpha=0.5, label='Trajectory Path', zorder=0)
        
        ax.set_xlabel('X'), ax.set_ylabel('Y'), ax.set_zlabel('Z')
        ax.set_title(f'Animation: {TRAJECTORY_MODE} / {ANIMATION_STYLE}')
        ax.legend(loc='upper right')
        ax.grid(False)
        ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('none'); ax.yaxis.pane.set_edgecolor('none'); ax.zaxis.pane.set_edgecolor('none')

        # 【关键修改点】:
        # 下面的参数列表严格按照您提供的 QuadcopterDrawer.py 文件中的定义
        # 移除了 stretch_x, stretch_y, arm_thickness 等不存在的参数
        quad_drawer = QuadcopterDrawer(
            ax=ax, 
            show_body_axis=True,
            arm_length=0.25,
            arm_angle=np.pi * 45 / 180,
            front_color="lime",
            back_color="cyan",
            body_alpha=0.8
        )
        live_artists = [] 

        num_frames = len(positions)
        step = max(1, num_frames // 200)
        indices = range(0, num_frames, step)

        def update(frame_num):
            nonlocal live_artists
            data_index = indices[frame_num]

            if ANIMATION_STYLE in ['live_drone', 'follow_cam']:
                # 清除上一帧绘制的对象
                for artist in live_artists:
                    # 检查并处理不同类型的绘图对象
                    if hasattr(artist, 'remove'):
                        artist.remove()
                    elif isinstance(artist, Poly3DCollection):
                        artist.remove()

                live_artists = []
            
            current_pos = positions[data_index]
            current_att = attitudes[data_index]

            if ANIMATION_STYLE == 'follow_cam':
                view_range = 3.0
                ax.set_xlim(current_pos[0] - view_range, current_pos[0] + view_range)
                ax.set_ylim(current_pos[1] - view_range, current_pos[1] + view_range)
                ax.set_zlim(current_pos[2] - view_range, current_pos[2] + view_range)
                r = Rotation.from_quat(current_att)
                euler_angles = r.as_euler('zyx', degrees=True) 
                yaw_angle = euler_angles[0]
                ax.view_init(elev=25, azim=-yaw_angle + 90)

            new_artists = quad_drawer.draw(current_pos, current_att)
            
            if ANIMATION_STYLE in ['live_drone', 'follow_cam']:
                live_artists.extend(new_artists)
            
            current_time = active_df['time'].iloc[data_index]
            ax.set_title(f'Animation (Time: {current_time:.2f}s)')
        
        print(f"正在生成动画: 轨迹模式='{TRAJECTORY_MODE}', 动画风格='{ANIMATION_STYLE}'")
        ani = animation.FuncAnimation(fig, update, frames=len(indices), blit=False, interval=33)
        
        writer = animation.FFMpegWriter(fps=30, bitrate=2500)
        output_filename = f'final_animation.mp4'
        ani.save(output_filename, writer=writer, dpi=150)
        plt.close(fig)
        
        print(f"动画已成功保存为 '{output_filename}'")

    except FileNotFoundError:
        print("错误：找不到 'simX.csv' 文件。请确保它与脚本在同一个目录下。")
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == '__main__':
    generate_master_animation()