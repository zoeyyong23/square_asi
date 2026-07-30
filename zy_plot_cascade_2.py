import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import pandas as pd
import os
import sys
import glob
from PIL import Image

sys.path.append(r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\src\_mumax3")
sys.path.append(r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\src\_superposition")

# ---- Colorblind-friendly palette ----
CB_color_cycle = ['#377eb8', '#ff7f00', '#4daf4a',
                   '#f781bf', '#a65628', '#984ea3',
                   '#999999', '#e41a1c', '#dede00']

COLOR_SUBLATTICE_0   = '#000000'  # black    - horizontal
COLOR_SUBLATTICE_1   = '#000000'  # black   - vertical
COLOR_JUST_FLIPPED   = CB_color_cycle[1]  # orange  - just flipped this step
COLOR_FLIPPED_PREV   = CB_color_cycle[7]  # red     - flipped (previous)
COLOR_STRAY_FIELD    = CB_color_cycle[5]  # purple  - stray field arrow
COLOR_CANDIDATE      = CB_color_cycle[8]  # yellow  - candidate neighbor
COLOR_SOURCE_RING    = CB_color_cycle[3]  # pink    - source device ring

# ---- Load geometry from zy output ----

geom_csv = r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\test_data\mumax3_analysis_output\device_geometry.csv" 
geom_df = pd.read_csv(geom_csv)
# ---- Get geomtry angles from CSV ----
device_centers = geom_df[["center_x_nm", "center_y_nm"]].to_numpy(dtype=float)
geometry_angles = geom_df["geometry_angle_deg"].to_numpy(dtype=float)
baseline_mag_angles = geom_df["baseline_mag_angle_deg"].tolist()
output_dir = r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\test_data\mumax3_analysis_output\plots"

# ---- Load CSV ----
cascade_csv = r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\test_data\mumax3_analysis_output\cascade_results.csv"
# cascade_csv =  r"C:\Users\sm70\Downloads\cascade_results.csv"
df = pd.read_csv(cascade_csv)

import glob
old_files = glob.glob(os.path.join(output_dir, "state_step*.png"))
for f in old_files:
    os.remove(f)
print(f"Deleted {len(old_files)} old plot files")
os.makedirs(output_dir, exist_ok=True)

# ---- Check available columns ----
HAS_H_MAG    = 'H_mag_Oe' in df.columns
HAS_HC       = 'Hc_Oe' in df.columns
HAS_FIELD_ANG = 'reverse_field_angle_deg' in df.columns
HAS_SOURCE   = 'source_idx' in df.columns

# ---- Flag for showing labels ----
SHOW_FIELD_LABELS = False # set to False to hide numerical field values
SHOW_FIELD_ARROWS = False
SHOW_DIRECTION_LABELS = False

# ---- Plot function ----
def plot_state(centers, geom_angles, mag_angles, flipped_set, last_flipped,
               step, out_path, step_df=None, source_idx=None):

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_aspect('equal')
    ax.set_facecolor('#f8f8f8')
    fig.patch.set_facecolor('#f8f8f8')
    ax.set_title(f"ASI Cascade — Step {step} | {len(flipped_set)} devices flipped",
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("x (nm)", fontsize=10)
    ax.set_ylabel("y (nm)", fontsize=10)

    arrow_len = 70 * 0.38
    field_arrow_len = 28   # base length for field arrows
    field_scale_oe  = 80.0 # Oe value that maps to field_arrow_len

    # ---- Candidate and source device sets from step_df ----
    candidate_set = set()
    if step_df is not None:
        candidate_set = set(step_df['device_index'].tolist())

    # ---- Draw source highlight ring ----
    if source_idx is not None:
        cx, cy = centers[source_idx]
        circle = plt.Circle((cx, cy), 44, color=COLOR_SOURCE_RING,
                             fill=False, lw=2.5, linestyle='-', zorder=2, alpha=0.9)
        ax.add_patch(circle)
    # ---- Draw candidate highlight rings ----
    for cand_idx in candidate_set:
        cx, cy = centers[cand_idx]
        if cand_idx == last_flipped:
            ring_color = COLOR_JUST_FLIPPED
            linestyle = '-'
        else:
            ring_color = COLOR_CANDIDATE
            linestyle = '--'
        circle = plt.Circle((cx, cy), 40, color=ring_color,
                            fill=False, lw=2.0, linestyle=linestyle, zorder=2, alpha=0.8)
        ax.add_patch(circle)


    # ---- Label candidates with directional position relative to source ----
    if source_idx is not None:
        # Replace the fixed offset with radial push
        sx, sy = centers[source_idx]
        for cand_idx in candidate_set:
            cx, cy = centers[cand_idx]
            dx = cx - sx
            dy = cy - sy
            angle = np.degrees(np.arctan2(dy, dx)) % 360
            
            # Push label outward from device center toward candidate direction
            label_offset = 28  # nm, increase to push further
            lx = cx + label_offset * np.cos(np.radians(angle))
            ly = cy + label_offset * np.sin(np.radians(angle))
            
            if   angle < 22.5  or angle >= 337.5: direction = "R"
            elif angle < 67.5:                     direction = "UR"
            elif angle < 112.5:                    direction = "U"
            elif angle < 157.5:                    direction = "UL"
            elif angle < 202.5:                    direction = "L"
            elif angle < 247.5:                    direction = "BL"
            elif angle < 292.5:                    direction = "B"
            else:                                  direction = "BR"
            
            if SHOW_DIRECTION_LABELS:
                ax.text(lx, ly, direction, fontsize=5.5, ha='center', va='center',
                        color=COLOR_CANDIDATE, zorder=7, fontweight='bold',
                        path_effects=[pe.withStroke(linewidth=1.5, foreground='#333333')])

    # ---- Draw magnetization arrows for all devices ----
    for i, (center, m_angle, g_angle) in enumerate(zip(centers, mag_angles, geom_angles)):
        cx, cy = center
        if np.isnan(m_angle):
            continue

        if i == last_flipped:
            color = COLOR_JUST_FLIPPED
            lw = 2.5
            ms = 16
        elif i in flipped_set:
            color = COLOR_FLIPPED_PREV
            lw = 1.8
            ms = 14
        elif g_angle == 0:
            color = COLOR_SUBLATTICE_0
            lw = 1.5
            ms = 12
        else:
            color = COLOR_SUBLATTICE_1
            lw = 1.5
            ms = 12

        theta = np.deg2rad(m_angle)
        dx = np.cos(theta) * arrow_len
        dy = np.sin(theta) * arrow_len
    
        ax.annotate("", xy=(cx+dx, cy+dy), xytext=(cx-dx, cy-dy),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms),
                    zorder=4)
        ax.text(cx, cy + 3, str(i), fontsize=5, ha='center', va='center',
                color='#333333', alpha=0.7, zorder=5)

    # ---- Draw stray field arrows + labels for candidates ----
    if step_df is not None:
        for _, row in step_df.iterrows():
            dev_idx = int(row['device_index'])
            cx, cy = centers[dev_idx]

            h_rev   = float(row['reverse_field_Oe']) if 'reverse_field_Oe' in row else 0.0
            h_mag   = float(row['H_mag_Oe'])         if HAS_H_MAG else abs(h_rev)
            h_angle = float(row['reverse_field_angle_deg']) if HAS_FIELD_ANG else 0.0
            hc      = float(row['Hc_Oe'])            if HAS_HC else None

            # Scale arrow by H_mag
            scaled_len = field_arrow_len * min(h_mag / field_scale_oe, 1.8)

            # Offset field arrow perpendicular to field direction to avoid overlap
            perp_angle = np.deg2rad(h_angle + 90)
            offset_x = np.cos(perp_angle) * 20
            offset_y = np.sin(perp_angle) * 20

            ftheta = np.deg2rad(h_angle)
            fdx = np.cos(ftheta) * scaled_len
            fdy = np.sin(ftheta) * scaled_len

            if SHOW_FIELD_ARROWS:
                ax.annotate("",
                    xy=(cx + offset_x + fdx, cy + offset_y + fdy),
                    xytext=(cx + offset_x - fdx, cy + offset_y - fdy),
                    arrowprops=dict(arrowstyle="-|>", color=COLOR_STRAY_FIELD, lw=1.4, mutation_scale=10),
                    alpha=0.85, zorder=5)

            # Build label text
            label_lines = [
                f"|H|={h_mag:.1f} Oe",
                f"Hr={h_rev:+.1f} Oe",
                f"∠{h_angle:.0f}°",
            ]
            if hc is not None:
                label_lines.append(f"Hc={hc:.1f} Oe")

            label_x = cx + offset_x + np.cos(ftheta) * (scaled_len + 16)
            label_y = cy + offset_y + np.sin(ftheta) * (scaled_len + 16)
            if SHOW_FIELD_LABELS:
                ax.text(label_x, label_y, "\n".join(label_lines),
                        fontsize=5.5, ha='center', va='center',
                        color=COLOR_STRAY_FIELD, zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])

    # ---- Legend ----
    legend = [
        mpatches.Patch(color=COLOR_SUBLATTICE_0, label='Sublattice 0 (horizontal)'),
        mpatches.Patch(color=COLOR_SUBLATTICE_1, label='Sublattice 1 (vertical)'),
        mpatches.Patch(color=COLOR_FLIPPED_PREV, label='Flipped (previous)'),
        mpatches.Patch(color=COLOR_JUST_FLIPPED, label='Just flipped this step'),
        mpatches.Patch(facecolor='none', edgecolor=COLOR_CANDIDATE,
                       linestyle='--', label='Candidate neighbor'),
        mpatches.Patch(facecolor='none', edgecolor=COLOR_SOURCE_RING,
                       linestyle='-', label='Source device'),
    ]

    if SHOW_FIELD_ARROWS:
        legend.append(mpatches.Patch(color=COLOR_STRAY_FIELD, label='Stray field arrow'))

    ax.legend(handles=legend, loc='upper right', fontsize=7.5, framealpha=0.9)

    margin = 120
    ax.set_xlim(centers[:, 0].min() - margin, centers[:, 0].max() + margin)
    ax.set_ylim(centers[:, 1].min() - margin, centers[:, 1].max() + margin)
    ax.grid(True, alpha=0.2, linestyle='--')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {out_path}")


# ---- Replay flips from CSV ----
mag_angles = list(baseline_mag_angles)
flipped_set = set()

# ---- Find and apply all injection devices ----
step0_df = df[df['step'] == 0]
injection_indices = step0_df['source_idx'].unique().tolist()

for injection_idx in injection_indices:
    inj_angle = mag_angles[injection_idx]
    mag_angles[injection_idx] = (inj_angle + 180) % 360
    flipped_set.add(injection_idx)

plot_state(device_centers, geometry_angles, mag_angles, flipped_set,
           injection_indices[-1], 'initial',
           os.path.join(output_dir, 'state_step_initial.png'))

# ---- ADD THIS LOOP HERE ----
for step in sorted(df['step'].unique()):
    step_df = df[df['step'] == step]

    # ---- Filter to pre-flip rows only for plotting ----
    if 'post_flip' in step_df.columns:
        step_df_plot = step_df[step_df['post_flip'] == False]
    else:
        step_df_plot = step_df

    flipped_rows = step_df_plot[step_df_plot['flipped_this_step'] == True]
    flipped_devs = flipped_rows['device_index'].unique().tolist()

    if len(flipped_devs) == 0:
        col = 'H_mag_Oe' if HAS_H_MAG else 'reverse_field_Oe'
        fallback_idx = int(step_df.loc[step_df[col].idxmax()]['device_index'])
        flipped_devs = [fallback_idx]

    source_idx = int(step_df['source_idx'].iloc[0]) if HAS_SOURCE else None

    last_flipped = None
    for dev_idx in flipped_devs:
        current_angle = mag_angles[dev_idx]
        mag_angles[dev_idx] = (current_angle + 180) % 360
        flipped_set.add(dev_idx)
        last_flipped = dev_idx

    plot_state(device_centers, geometry_angles, mag_angles, flipped_set,
               last_flipped, step,
               os.path.join(output_dir, f'state_Step{step:03d}.png'),
               step_df=step_df_plot,
               source_idx=source_idx)
    print(f"Writing to: {os.path.join(output_dir, f'state_step{step:03d}.png')}")

    
# ---- Create GIF ----
gif_path = os.path.join(output_dir, "cascade_animation.gif")
frames = []

initial_path = os.path.join(output_dir, "state_step_initial.png")
step_files   = sorted(glob.glob(os.path.join(output_dir, "state_step[0-9]*.png")))
png_files    = ([initial_path] if os.path.exists(initial_path) else []) + step_files

for png_file in png_files:
    img = Image.open(png_file)
    frames.append(img.copy())
    img.close()

if frames:
    durations = [1000] + [600] * (len(frames) - 2) + [3000]
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0
    )
    print(f"GIF saved to {gif_path}")
else:
    print("No PNG files found to create GIF.")