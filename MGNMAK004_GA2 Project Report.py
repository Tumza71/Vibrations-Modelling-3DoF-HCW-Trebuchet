import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Slider

# System Parameters
# Lengths (m)
L_B = 0.245
L_A = 2.82
L_p = 2.5
L_G = 0.96
L_c = 0.50

# Masses (kg)
m_p = 0.5
m_c = 86.0
m_b = 4.2

# Inertia (kg.m^2)
I_b = 2.909
I_c = 0
I_o = I_b + m_b * (L_G**2)

# Environment
g = 9.81
alpha = 3000
y_0 = -3e-4
H_pivot = 1.994  # Height of the Pivot at O

# Simulation parameters
dt = 0.004
t_max = 1.2
n_steps = int(t_max / dt)
time = np.linspace(0, t_max, n_steps)

# functions
def get_accelerations(th, b, ph, dth, db, dph):
    # Calculates dd_theta, dd_beta, dd_phi explicitly at a given time step
    # Absolute Y-position of projectile
    y_p_abs = L_A * np.sin(th) + L_p * np.sin(ph) + H_pivot

    # Soft contact gravity (with np.clip to prevent overflow crashes)
    exponent = np.clip(-alpha * (y_p_abs - y_0), -np.inf, 700)
    g_mod = g * (1 - np.exp(exponent))

    # Mass Matrix Elements
    M11 = I_o + m_p*(L_A**2) + m_c*(L_B**2 + L_c**2 + 2*L_B*L_c*np.cos(b))
    M12 = m_c * (L_c**2 + L_B*L_c*np.cos(b))
    M13 = m_p * L_A * L_p * np.cos(th - ph)
    M22 = m_c * (L_c**2)
    M33 = m_p * (L_p**2)

    # Force Vectors
    F_th = (2*m_c*L_B*L_c*dth*db*np.sin(b)
            + m_c*L_B*L_c*(db**2)*np.sin(b)
            - m_p*L_A*L_p*(dph**2)*np.sin(th - ph)
            - g*(m_b*L_G - m_c*L_B)*np.cos(th)
            - g_mod*m_p*L_A*np.cos(th)
            - m_c*g*L_c*np.cos(th + b))

    F_b = -m_c*L_B*L_c*(dth**2)*np.sin(b) - m_c*g*L_c*np.cos(th + b)

    F_ph = m_p*L_A*L_p*(dth**2)*np.sin(th - ph) - m_p*g_mod*L_p*np.cos(ph)

    # Acceleration Solution
    if L_c == 0.0:
        denom = M11 - (M13**2)/M33
        dd_th = (F_th - (M13/M33)*F_ph) / denom
        dd_b  = 0.0
        dd_ph = (F_ph - M13*dd_th) / M33
    else:
        denom = M11 - (M12**2)/M22 - (M13**2)/M33
        dd_th = (F_th - (M12/M22)*F_b - (M13/M33)*F_ph) / denom
        dd_b  = (F_b  - M12*dd_th) / M22
        dd_ph = (F_ph - M13*dd_th) / M33

    return dd_th, dd_b, dd_ph


def get_total_energy(th, b, ph, dth, db, dph):
    # Calculates Total Energy
    # Kinetic Energy
    T = (0.5 * (I_o + m_p*L_A**2 + m_c*L_B**2) * dth**2
         + 0.5 * m_p * L_p**2 * dph**2
         + m_p * L_A * L_p * dth * dph * np.cos(th - ph)
         + 0.5 * m_c * L_c**2 * (dth + db)**2
         + m_c * L_B * L_c * dth * (dth + db) * np.cos(b))

    # Absolute Y positions for Potential Energy
    y_beam_abs = L_G * np.sin(th) + H_pivot
    y_cw_abs = -L_B * np.sin(th) + L_c * np.sin(th + b) + H_pivot
    y_p_abs = L_A * np.sin(th) + L_p * np.sin(ph) + H_pivot

    # Potential Energy
    U_beam = m_b * g * y_beam_abs
    U_cw = m_c * g * y_cw_abs

    # Integral of the soft-contact gravity model for the projectile
    exponent = np.clip(-alpha * (y_p_abs - y_0), -np.inf, 700)
    U_projectile = m_p * g * (y_p_abs + (1/alpha)*np.exp(exponent))

    return T + U_beam + U_projectile + U_cw, U_beam, U_cw, U_projectile


def run_simulation(dt_run, L_c_run, beta0_run):
    # General function used for both 3DoF and 2DoF cases, and for convergence checks

    n = int(t_max / dt_run)
    # Re-evaluate I_o using global inertia (L_c does not affect I_o)
    I_o_run = I_b + m_b * (L_G**2)

    # Temporarily override module-level L_c so get_accelerations uses correct value
    global L_c
    L_c_orig = L_c
    L_c = L_c_run

    theta_r = np.zeros(n)
    dtheta_r = np.zeros(n)
    ddtheta_r = np.zeros(n)

    beta_r = np.zeros(n)
    dbeta_r = np.zeros(n)
    ddbeta_r = np.zeros(n)

    phi_r = np.zeros(n)
    dphi_r = np.zeros(n)
    ddphi_r = np.zeros(n)

    energy_r = np.zeros(n)

    theta_r[0] = np.radians(-45)
    phi_r[0] = np.radians(-180)
    beta_r[0] = np.radians(beta0_run)

    energy_r[0], _, _, _ = get_total_energy(theta_r[0], beta_r[0], phi_r[0], 0, 0, 0)
    ddtheta_r[0], ddbeta_r[0], ddphi_r[0] = get_accelerations(theta_r[0], beta_r[0], phi_r[0], 0, 0, 0)

    for i in range(n - 1):

        if i == 0:
            # 1-point AB (Euler)
            dtheta_r[1] = dtheta_r[0] + dt_run * ddtheta_r[0]
            theta_r[1] = theta_r[0] + dt_run * dtheta_r[0]
            dbeta_r[1] = dbeta_r[0] + dt_run * ddbeta_r[0]
            beta_r[1] = beta_r[0] + dt_run * dbeta_r[0]
            dphi_r[1] = dphi_r[0] + dt_run * ddphi_r[0]
            phi_r[1] = phi_r[0] + dt_run * dphi_r[0]

        elif i == 1:
            # 2-point AB
            dtheta_r[2] = dtheta_r[1] + 0.5*dt_run*(3*ddtheta_r[1] - ddtheta_r[0])
            theta_r[2] = theta_r[1] + 0.5*dt_run*(3*dtheta_r[1] - dtheta_r[0])
            dbeta_r[2] = dbeta_r[1] + 0.5*dt_run*(3*ddbeta_r[1] - ddbeta_r[0])
            beta_r[2] = beta_r[1] + 0.5*dt_run*(3*dbeta_r[1] - dbeta_r[0])
            dphi_r[2] = dphi_r[1] + 0.5*dt_run*(3*ddphi_r[1] - ddphi_r[0])
            phi_r[2] = phi_r[1] + 0.5*dt_run*(3*dphi_r[1] - dphi_r[0])

        else:
            # 3-point AB
            dtheta_r[i+1] = dtheta_r[i] + (dt_run/12)*(23*ddtheta_r[i] - 16*ddtheta_r[i-1] + 5*ddtheta_r[i-2])
            theta_r[i+1] = theta_r[i] + (dt_run/12)*(23*dtheta_r[i] - 16*dtheta_r[i-1] + 5*dtheta_r[i-2])
            dbeta_r[i+1] = dbeta_r[i] + (dt_run/12)*(23*ddbeta_r[i] - 16*ddbeta_r[i-1] + 5*ddbeta_r[i-2])
            beta_r[i+1] = beta_r[i] + (dt_run/12)*(23*dbeta_r[i] - 16*dbeta_r[i-1] + 5*dbeta_r[i-2])
            dphi_r[i+1] = dphi_r[i] + (dt_run/12)*(23*ddphi_r[i] - 16*ddphi_r[i-1] + 5*ddphi_r[i-2])
            phi_r[i+1] = phi_r[i] + (dt_run/12)*(23*dphi_r[i] - 16*dphi_r[i-1] + 5*dphi_r[i-2])

        ddtheta_r[i+1], ddbeta_r[i+1], ddphi_r[i+1] = get_accelerations(
            theta_r[i+1], beta_r[i+1], phi_r[i+1], dtheta_r[i+1], dbeta_r[i+1], dphi_r[i+1])

        energy_r[i+1], _, _, _ = get_total_energy(
            theta_r[i+1], beta_r[i+1], phi_r[i+1], dtheta_r[i+1], dbeta_r[i+1], dphi_r[i+1])

    # Restore original L_c
    L_c = L_c_orig

    return theta_r, phi_r, energy_r

# Time Step Arrays and Initial Conditions
theta = np.zeros(n_steps)
dtheta = np.zeros(n_steps)
ddtheta = np.zeros(n_steps)

beta = np.zeros(n_steps)
dbeta = np.zeros(n_steps)
ddbeta = np.zeros(n_steps)

phi = np.zeros(n_steps)
dphi = np.zeros(n_steps)
ddphi = np.zeros(n_steps)

# Displacement tracking arrays
Ax = np.zeros(n_steps); Ay = np.zeros(n_steps)
Bx = np.zeros(n_steps); By = np.zeros(n_steps)
Cx = np.zeros(n_steps); Cy = np.zeros(n_steps)
Gx = np.zeros(n_steps); Gy = np.zeros(n_steps)
Px = np.zeros(n_steps); Py = np.zeros(n_steps)

# Energy tracking arrays
energy = np.zeros(n_steps)
U_beam_arr = np.zeros(n_steps)
U_cw_arr = np.zeros(n_steps)
U_proj_arr = np.zeros(n_steps)
energy_norm = np.zeros(n_steps)

# Initial Angles
theta[0] = np.radians(-45)
phi[0] = np.radians(-180)
beta[0] = np.radians(135)

# Calculate initial state energies and accelerations
energy[0], U_beam_arr[0], U_cw_arr[0], U_proj_arr[0] = get_total_energy(theta[0], beta[0], phi[0], 0, 0, 0)
ddtheta[0], ddbeta[0], ddphi[0] = get_accelerations(theta[0], beta[0], phi[0], 0, 0, 0)

# INTEGRATION LOOP (Adams-Bashforth)
for i in range(n_steps - 1):

    if i == 0:
        # 1-point AB (Euler)
        dtheta[1] = dtheta[0] + dt * ddtheta[0]
        theta[1] = theta[0] + dt * dtheta[0]
        dbeta[1] = dbeta[0] + dt * ddbeta[0]
        beta[1] = beta[0] + dt * dbeta[0]
        dphi[1] = dphi[0] + dt * ddphi[0]
        phi[1] = phi[0] + dt * dphi[0]

    elif i == 1:
        # 2-point AB
        dtheta[2] = dtheta[1] + 0.5*dt*(3*ddtheta[1] - ddtheta[0])
        theta[2] = theta[1] + 0.5*dt*(3*dtheta[1] - dtheta[0])
        dbeta[2] = dbeta[1] + 0.5*dt*(3*ddbeta[1] - ddbeta[0])
        beta[2] = beta[1] + 0.5*dt*(3*dbeta[1] - dbeta[0])
        dphi[2] = dphi[1] + 0.5*dt*(3*ddphi[1] - ddphi[0])
        phi[2] = phi[1] + 0.5*dt*(3*dphi[1] - dphi[0])

    else:
        # 3-point AB
        dtheta[i+1] = dtheta[i] + (dt/12)*(23*ddtheta[i] - 16*ddtheta[i-1] + 5*ddtheta[i-2])
        theta[i+1] = theta[i] + (dt/12)*(23*dtheta[i] - 16*dtheta[i-1] + 5*dtheta[i-2])
        dbeta[i+1] = dbeta[i] + (dt/12)*(23*ddbeta[i] - 16*ddbeta[i-1] + 5*ddbeta[i-2])
        beta[i+1] = beta[i] + (dt/12)*(23*dbeta[i] - 16*dbeta[i-1] + 5*dbeta[i-2])
        dphi[i+1] = dphi[i] + (dt/12)*(23*ddphi[i] - 16*ddphi[i-1] + 5*ddphi[i-2])
        phi[i+1] = phi[i] + (dt/12)*(23*dphi[i] - 16*dphi[i-1] + 5*dphi[i-2])

    # Accelerations at new time step
    ddtheta[i+1], ddbeta[i+1], ddphi[i+1] = get_accelerations(theta[i+1], beta[i+1], phi[i+1], dtheta[i+1], dbeta[i+1], dphi[i+1])

    # Absolute Displacement Tracking
    Ax[i+1] = L_A * np.cos(theta[i+1])
    Ay[i+1] = L_A * np.sin(theta[i+1]) + H_pivot

    # Hinge Point
    Bx[i+1] = -L_B * np.cos(theta[i+1])
    By[i+1] = -L_B * np.sin(theta[i+1]) + H_pivot

    # CW Mass
    Cx[i+1] = Bx[i+1] + L_c * np.cos(theta[i+1] + beta[i+1])
    Cy[i+1] = By[i+1] + L_c * np.sin(theta[i+1] + beta[i+1])

    # Beam Center of Mass
    Gx[i+1] = L_G * np.cos(theta[i+1])
    Gy[i+1] = L_G * np.sin(theta[i+1]) + H_pivot

    Px[i+1] = Ax[i+1] + L_p * np.cos(phi[i+1])
    Py[i+1] = Ay[i+1] + L_p * np.sin(phi[i+1])

    # Energy Tracking
    energy[i+1], U_beam_arr[i+1], U_cw_arr[i+1], U_proj_arr[i+1] = get_total_energy(theta[i+1], beta[i+1], phi[i+1], dtheta[i+1], dbeta[i+1], dphi[i+1])
    energy_norm[i+1] = abs((energy[i+1] - energy[0]) / energy[0]) * 100

# Setup initial point (i=0) for graphing arrays
Ax[0] = L_A * np.cos(theta[0])
Ay[0] = L_A * np.sin(theta[0]) + H_pivot

Bx[0] = -L_B * np.cos(theta[0])
By[0] = -L_B * np.sin(theta[0]) + H_pivot

Cx[0] = Bx[0] + L_c * np.cos(theta[0] + beta[0])
Cy[0] = By[0] + L_c * np.sin(theta[0] + beta[0])

Gx[0] = L_G * np.cos(theta[0])
Gy[0] = L_G * np.sin(theta[0]) + H_pivot

Px[0] = Ax[0] + L_p * np.cos(phi[0])
Py[0] = Ay[0] + L_p * np.sin(phi[0])

# Efficiency & Plotting
v_proj_x = -L_A * np.sin(theta[-1]) * dtheta[-1] - L_p * np.sin(phi[-1]) * dphi[-1]
v_proj_y = L_A * np.cos(theta[-1]) * dtheta[-1] + L_p * np.cos(phi[-1]) * dphi[-1]
final_KE_proj = 0.5 * m_p * (v_proj_x**2 + v_proj_y**2)

total_PE_initial = U_beam_arr[0] + U_cw_arr[0] + U_proj_arr[0]
total_PE_final = U_beam_arr[-1] + U_cw_arr[-1] + U_proj_arr[-1]
delta_PE = total_PE_initial - total_PE_final   # total energy converted to KE
efficiency = (final_KE_proj / delta_PE) * 100
print(f"Calculated Efficiency: {efficiency:.2f}%")

# Graph of Energy Error % and Angular Velocities
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(time, energy_norm, label="Energy Error Norm (%)", color='purple', linewidth=2)
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("Energy Error (%)", color='purple')
ax1.tick_params(axis='y', labelcolor='purple')
ax1.grid(True)

ax2 = ax1.twinx()
ax2.plot(time, dtheta, '--', label="Beam Ang Vel (rad/s)",  color='blue',  alpha=0.6)
ax2.plot(time, dbeta,  '--', label="CW Ang Vel (rad/s)",    color='green', alpha=0.6)
ax2.plot(time, dphi,   '--', label="Sling Ang Vel (rad/s)", color='red',   alpha=0.6)
ax2.set_ylabel("Angular Velocity [rad/s]", color='black')

fig.tight_layout()
plt.title("Energy Error % and Component Angular Velocities")
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')
plt.show()

# Graph 2 of Total Energy Conservation
fig, ax3 = plt.subplots(figsize=(10, 6))
ax3.yaxis.get_major_formatter().set_useOffset(False)
ax3.plot(time, energy, label="Total System Energy", color='royalblue', linewidth=2)
ax3.axhline(energy[0], color='crimson', linestyle='--', linewidth=1.5, label=f"Initial Energy Baseline = {energy[0]:.2f} J")
ax3.set_xlabel("Time [s]")
ax3.set_ylabel("Total Energy [J]", color='black')
ax3.grid(True)
plt.title("Conservation of Energy Check")
ax3.legend(loc='upper left')
plt.show()

# Graph 3 of Displacement Trajectories with Time Slider
# Sub-sample for slider responsiveness (every 25th step = 0.01s resolution)
stride = 25
sl_idx = np.arange(0, n_steps, stride)
sl_time = time[sl_idx]

fig_s = plt.figure(figsize=(10, 8))
ax_traj = fig_s.add_axes([0.08, 0.18, 0.88, 0.76])
ax_slid = fig_s.add_axes([0.15, 0.05, 0.72, 0.04])

# Graph 4 trajectory paths
ax_traj.plot(Ax, Ay, color='steelblue',    alpha=0.15, lw=1)
ax_traj.plot(Bx, By, color='darkorange',   alpha=0.15, lw=1)
ax_traj.plot(Cx, Cy, color='firebrick',    alpha=0.15, lw=1)
ax_traj.plot(Gx, Gy, color='seagreen',     alpha=0.15, lw=1)
ax_traj.plot(Px, Py, color='mediumpurple', alpha=0.15, lw=1)

# Ground level and pivot marker
ax_traj.axhline(0, color='black', lw=1, label="Ground Level")
ax_traj.scatter(0, H_pivot, color='black', zorder=6, s=60, label="Main Pivot O")

# Tail traces (history up to current slider time)
tail_A, = ax_traj.plot([], [], color='steelblue',    alpha=0.55, lw=1.2)
tail_B, = ax_traj.plot([], [], color='darkorange',   alpha=0.55, lw=1.2)
tail_C, = ax_traj.plot([], [], color='firebrick',    alpha=0.55, lw=1.2)
tail_G, = ax_traj.plot([], [], color='seagreen',     alpha=0.55, lw=1.2)
tail_P, = ax_traj.plot([], [], color='mediumpurple', alpha=0.55, lw=1.2)

# Stick figure lines connecting live joints
beam_line,  = ax_traj.plot([], [], color='dimgray',      lw=2.5, zorder=4)
cw_link,    = ax_traj.plot([], [], color='firebrick',    lw=2.2, zorder=4)
sling_line, = ax_traj.plot([], [], color='mediumpurple', lw=1.8, ls=':', zorder=4)

# Live position dots
dot_A = ax_traj.scatter([], [], color='steelblue',    zorder=7, s=70)
dot_B = ax_traj.scatter([], [], color='darkorange',   zorder=7, s=70)
dot_C = ax_traj.scatter([], [], color='firebrick',    zorder=7, s=80)
dot_G = ax_traj.scatter([], [], color='seagreen',     zorder=7, s=55)
dot_P = ax_traj.scatter([], [], color='mediumpurple', zorder=7, s=80)

# Floating point labels
lbl_A = ax_traj.text(0, 0, 'A', fontsize=8, color='steelblue',    zorder=8)
lbl_B = ax_traj.text(0, 0, 'B', fontsize=8, color='darkorange',   zorder=8)
lbl_C = ax_traj.text(0, 0, 'C', fontsize=8, color='firebrick',    zorder=8)
lbl_G = ax_traj.text(0, 0, 'G', fontsize=8, color='seagreen',     zorder=8)
lbl_P = ax_traj.text(0, 0, 'P', fontsize=8, color='mediumpurple', zorder=8)

# Time and angle readout
time_txt = ax_traj.text(0.02, 0.97, '', transform=ax_traj.transAxes, fontsize=10,
                        va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))

# Legend
legend_patches = [mpatches.Patch(color='steelblue',    label='Beam Tip (A)'),
                  mpatches.Patch(color='darkorange',   label='Hinge Pin (B)'),
                  mpatches.Patch(color='firebrick',    label='Counterweight Mass (C)'),
                  mpatches.Patch(color='seagreen',     label='Beam CoM (G)'),
                  mpatches.Patch(color='mediumpurple', label='Projectile (P)')]
ax_traj.legend(handles=legend_patches, loc='upper right', fontsize=8)

ax_traj.set_xlabel("X [m]"); ax_traj.set_ylabel("Y [m]")
ax_traj.set_title("Absolute Displacement Trajectories with Time Slider")
ax_traj.grid(True, alpha=0.4); ax_traj.set_aspect('equal')

# Fixed axis limits from full trajectory data
all_x = np.concatenate([Ax, Bx, Cx, Gx, Px])
all_y = np.concatenate([Ay, By, Cy, Gy, Py])
ax_traj.set_xlim(all_x.min() - 0.5, all_x.max() + 0.5)
ax_traj.set_ylim(min(all_y.min() - 0.5, -0.3), all_y.max() + 0.5)

# Slider
slider = Slider(ax_slid, 'Time [s]', sl_time[0], sl_time[-1],
                valinit=sl_time[0], valstep=sl_time[1] - sl_time[0], color='steelblue')

def update(val):
    # Find the nearest sub-sampled index to the slider value
    i = sl_idx[int(np.argmin(np.abs(sl_time - slider.val)))]

    # Update tail traces from t=0 to current index
    tail_A.set_data(Ax[:i+1], Ay[:i+1])
    tail_B.set_data(Bx[:i+1], By[:i+1])
    tail_C.set_data(Cx[:i+1], Cy[:i+1])
    tail_G.set_data(Gx[:i+1], Gy[:i+1])
    tail_P.set_data(Px[:i+1], Py[:i+1])

    # Update stick figure: beam (A -> O -> B), CW link (B -> C), sling (A -> P)
    beam_line.set_data([Ax[i], 0, Bx[i]], [Ay[i], H_pivot, By[i]])
    cw_link.set_data([Bx[i], Cx[i]], [By[i], Cy[i]])
    sling_line.set_data([Ax[i], Px[i]], [Ay[i], Py[i]])

    # Update live dots
    dot_A.set_offsets([[Ax[i], Ay[i]]])
    dot_B.set_offsets([[Bx[i], By[i]]])
    dot_C.set_offsets([[Cx[i], Cy[i]]])
    dot_G.set_offsets([[Gx[i], Gy[i]]])
    dot_P.set_offsets([[Px[i], Py[i]]])

    # Update floating labels
    lbl_A.set_position((Ax[i] + 0.08, Ay[i] + 0.08))
    lbl_B.set_position((Bx[i] + 0.08, By[i] + 0.08))
    lbl_C.set_position((Cx[i] + 0.08, Cy[i] + 0.08))
    lbl_G.set_position((Gx[i] + 0.08, Gy[i] + 0.08))
    lbl_P.set_position((Px[i] + 0.08, Py[i] + 0.08))

    # Update time and angle readout
    time_txt.set_text(f"t = {time[i]:.3f} s\nθ = {np.degrees(theta[i]):.1f}°   φ = {np.degrees(phi[i]):.1f}° s\n")
    fig_s.canvas.draw_idle()

update(sl_time[0])
slider.on_changed(update)
plt.show()

# CONVERGENCE CHECK: Halved time step vs baseline

print("\nRunning convergence check (dt/2)...")
theta_coarse, phi_coarse, energy_coarse = run_simulation(dt,       L_c, np.degrees(beta[0]))
theta_fine,   phi_fine,   energy_fine   = run_simulation(dt / 2.0, L_c, np.degrees(beta[0]))

theta_fine_ds = theta_fine[::2]
phi_fine_ds = phi_fine[::2]
n_compare = min(len(theta_coarse), len(theta_fine_ds))

theta_diff_deg = np.abs(np.degrees(theta_fine_ds[:n_compare]) - np.degrees(theta_coarse[:n_compare]))
phi_diff_deg = np.abs(np.degrees(phi_fine_ds[:n_compare]) - np.degrees(phi_coarse[:n_compare]))
time_coarse = np.linspace(0, t_max, n_compare)

print(f"Max theta difference (dt vs dt/2): {theta_diff_deg.max():.4f} deg")
print(f"Max phi   difference (dt vs dt/2): {phi_diff_deg.max():.4f} deg")

fig, (ax_c1, ax_c2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax_c1.plot(time_coarse, np.degrees(theta_coarse[:n_compare]), label=f"θ  dt={dt}",     color='royalblue', lw=2)
ax_c1.plot(time_coarse, np.degrees(theta_fine_ds[:n_compare]), '--', label=f"θ  dt/2={dt/2}", color='orange',    lw=1.5)
ax_c1.set_ylabel("θ [deg]"); ax_c1.legend(fontsize=8); ax_c1.grid(True)
ax_c1.set_title("Convergence Check: θ and φ — Coarse vs Halved Time Step")

ax_c2.plot(time_coarse, np.degrees(phi_coarse[:n_compare]), label=f"φ  dt={dt}",     color='mediumpurple', lw=2)
ax_c2.plot(time_coarse, np.degrees(phi_fine_ds[:n_compare]), '--', label=f"φ  dt/2={dt/2}", color='firebrick',    lw=1.5)
ax_c2.set_xlabel("Time [s]"); ax_c2.set_ylabel("φ [deg]"); ax_c2.legend(fontsize=8); ax_c2.grid(True)

plt.tight_layout()
plt.show()

'''
2-DOF REDUCTION: Set L_c = 0 and beta0 = 0 to recover Fixed-Counterweight case
The hinged CW collapses to a fixed point mass; beta is identically zero throughout
'''

print("\nRunning 2DoF reduction (L_c = 0, beta = 0)...")
theta_2dof, phi_2dof, _ = run_simulation(dt, 0.0, 0.0)

time_2dof = np.linspace(0, t_max, len(theta_2dof))

fig, (ax_d1, ax_d2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax_d1.plot(time,      np.degrees(theta),      label="θ  3DoF (L_c=0.50 m)", color='royalblue',   lw=2)
ax_d1.plot(time_2dof, np.degrees(theta_2dof), '--', label="θ  2DoF (L_c=0)",    color='darkorange',  lw=1.5)
ax_d1.set_ylabel("θ [deg]"); ax_d1.legend(fontsize=8); ax_d1.grid(True)
ax_d1.set_title("2DoF Reduction Check: 3DoF (HCW) vs 2DoF (FCW, L_c=0)")

ax_d2.plot(time,      np.degrees(phi),      label="φ  3DoF (L_c=0.50 m)", color='mediumpurple', lw=2)
ax_d2.plot(time_2dof, np.degrees(phi_2dof), '--', label="φ  2DoF (L_c=0)",    color='firebrick',    lw=1.5)
ax_d2.set_xlabel("Time [s]"); ax_d2.set_ylabel("φ [deg]"); ax_d2.legend(fontsize=8); ax_d2.grid(True)

plt.tight_layout()
plt.show()