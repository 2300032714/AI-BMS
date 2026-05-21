%% ============================================================
%  AI-BMS: Full EV Drivetrain Simulation
%  Battery + Motor + Vehicle Dynamics
%
%  Simulates a complete EV drive cycle:
%  - Li-ion battery pack (96S)
%  - PMSM motor model
%  - Vehicle dynamics (mass, drag, rolling resistance)
%  - Regenerative braking
%  - Real WLTP drive cycle
%% ============================================================

clear; clc; close all;

fprintf('=== AI-BMS: EV Drivetrain Simulation ===\n\n');

%% ?? Vehicle Parameters ????????????????????????????????????????
m_vehicle   = 1800;        % kg — vehicle mass (EV sedan)
Cd          = 0.28;        % drag coefficient
A_front     = 2.4;         % m² — frontal area
rho_air     = 1.225;       % kg/m³ — air density
Cr          = 0.012;       % rolling resistance coefficient
g           = 9.81;        % m/s²
r_wheel     = 0.33;        % m — wheel radius
eta_motor   = 0.92;        % motor efficiency
eta_regen   = 0.70;        % regenerative braking efficiency
eta_inv     = 0.97;        % inverter efficiency

%% ?? Battery Pack Parameters ???????????????????????????????????
n_series    = 96;
n_parallel  = 1;
Q_cell      = 3.0;         % Ah per cell
V_nom_cell  = 3.7;         % V per cell
V_pack_nom  = n_series * V_nom_cell;   % 355.2V
Q_pack      = Q_cell * n_parallel;    % Ah
E_pack      = V_pack_nom * Q_pack / 1000;  % kWh (full pack energy)

fprintf('Vehicle: %.0f kg | Pack: %.1fV %.1f kWh\n\n', ...
        m_vehicle, V_pack_nom, E_pack);

% OCV lookup
soc_lut = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
ocv_lut = [2.80, 3.30, 3.52, 3.62, 3.68, 3.73, 3.78, 3.83, 3.90, 4.00, 4.15];
ocv_pack = ocv_lut * n_series;   % scale to pack voltage

%% ?? Simplified WLTP Drive Cycle ??????????????????????????????
% Speed profile (km/h) at 1Hz
% Phase: Low (0-589s), Medium (589-1022s), High (1022-1477s), Extra-High (1477-1800s)
dt    = 1;
t_sim = 1800;  % 30 min abbreviated WLTP
t     = 0:dt:t_sim;
N     = length(t);

% Generate realistic speed profile
v_kmh = zeros(1, N);
% Low speed urban
v_kmh(1:200)     = 15 * sin(pi*(1:200)/200) .* (1 + 0.3*rand(1,200));
v_kmh(200:400)   = 35 * sin(pi*(1:201)/201) .* (0.8 + 0.4*rand(1,201));
v_kmh(400:589)   = 20 * abs(sin(2*pi*(1:190)/190)) .* (1+0.2*rand(1,190));
% Medium speed suburban
v_kmh(589:800)   = 50 + 20*sin(pi*(1:212)/212) .* (1+0.2*rand(1,212));
v_kmh(800:1022)  = 70 * ones(1,223) + 10*randn(1,223);
% High speed
v_kmh(1022:1250) = 90 + 15*sin(pi*(1:229)/229) .* (1+0.1*rand(1,229));
v_kmh(1250:1477) = 100 + 20*rand(1,228);
% Extra high
v_kmh(1477:1650) = 120 + 10*sin(pi*(1:174)/174);
v_kmh(1650:1800) = linspace(120, 0, 151);
v_kmh(1800:end)  = 0;

v_kmh = max(0, v_kmh);  % no negative speed
v_ms  = v_kmh / 3.6;    % convert to m/s

%% ?? Drivetrain Simulation ?????????????????????????????????????
SOC       = zeros(1, N);
V_pack    = zeros(1, N);
I_pack    = zeros(1, N);
P_mech    = zeros(1, N);   % mechanical power at wheels
P_elec    = zeros(1, N);   % electrical power from battery
E_regen   = 0;             % total regen energy recovered
distance  = zeros(1, N);

SOC(1)    = 0.90;   % start at 90%

for k = 1:N-1
    % Acceleration
    if k > 1
        a = (v_ms(k) - v_ms(k-1)) / dt;   % m/s²
    else
        a = 0;
    end

    % Forces on vehicle
    F_aero  = 0.5 * rho_air * Cd * A_front * v_ms(k)^2;
    F_roll  = Cr * m_vehicle * g;
    F_accel = m_vehicle * a;
    F_total = F_aero + F_roll + F_accel;   % N

    % Mechanical power at wheels (W)
    P_mech(k) = F_total * v_ms(k);

    % Electrical power demand
    if P_mech(k) > 0
        % Driving — draw from battery
        P_elec(k) = P_mech(k) / (eta_motor * eta_inv);
    else
        % Braking — regenerate (only if speed > 5 km/h)
        if v_kmh(k) > 5
            P_elec(k) = P_mech(k) * eta_motor * eta_inv * eta_regen;
            E_regen   = E_regen + abs(P_elec(k)) * dt / 3600;  % Wh
        else
            P_elec(k) = 0;
        end
    end

    % Pack current
    V_pack(k) = interp1(soc_lut, ocv_pack, SOC(k), 'pchip');
    I_pack(k) = P_elec(k) / max(V_pack(k), 1);

    % Clamp current to safe limits
    I_max_discharge = 300;   % A
    I_max_charge    = -150;  % A (regen)
    I_pack(k) = max(I_max_charge, min(I_max_discharge, I_pack(k)));

    % SOC update (Coulomb counting)
    dSOC      = -(I_pack(k) * dt) / (Q_pack * 3600);
    SOC(k+1)  = max(0.05, min(1, SOC(k) + dSOC));

    % Distance
    distance(k+1) = distance(k) + v_ms(k)*dt;
end

% Last step
V_pack(N) = interp1(soc_lut, ocv_pack, SOC(N), 'pchip');
SOC_drop  = (SOC(1) - SOC(N)) * 100;
dist_km   = distance(end) / 1000;
E_used_kwh = SOC_drop/100 * E_pack;
if dist_km > 0
    efficiency = E_used_kwh / dist_km * 1000;   % Wh/km
    range_km   = (SOC(N) - 0.1) / (SOC_drop/100) * dist_km;
else
    efficiency = 0; range_km = 0;
end

%% ?? Plots ?????????????????????????????????????????????????????
figure('Name','EV Drivetrain Simulation','Color','white',...
       'Position',[80 50 1400 900],'NumberTitle','off');

t_min = t/60;

subplot(3,2,1);
area(t_min, v_kmh, 'FaceAlpha',0.4,'FaceColor',[0.2 0.5 0.9]);
xlabel('Time (min)'); ylabel('Speed (km/h)');
title('Drive Cycle — Speed Profile (WLTP-style)');
grid on; set(gca,'FontName','Arial','FontSize',10);

subplot(3,2,2);
plot(t_min, SOC*100,'b-','LineWidth',2);
xlabel('Time (min)'); ylabel('SOC (%)');
title('Battery State of Charge'); grid on;
yline(20,'r--','Low SOC Warning');
set(gca,'FontName','Arial','FontSize',10);

subplot(3,2,3);
P_kW = P_elec/1000;
pos_idx = P_kW > 0;
neg_idx = P_kW < 0;
hold on;
bar(t_min(pos_idx), P_kW(pos_idx), 'r', 'EdgeColor','none', 'BarWidth',1.2);
bar(t_min(neg_idx), P_kW(neg_idx), 'g', 'EdgeColor','none', 'BarWidth',1.2);
xlabel('Time (min)'); ylabel('Power (kW)');
title('Battery Power (Red=Discharge, Green=Regen)');
legend('Discharge','Regen','Location','best');
grid on; set(gca,'FontName','Arial','FontSize',10);

subplot(3,2,4);
plot(t_min, I_pack,'r-','LineWidth',1.5);
xlabel('Time (min)'); ylabel('Current (A)');
title('Pack Current (+ discharge, - regen)');
yline(0,'k-'); grid on;
set(gca,'FontName','Arial','FontSize',10);

subplot(3,2,5);
plot(t_min, V_pack,'b-','LineWidth',1.5);
xlabel('Time (min)'); ylabel('Pack Voltage (V)');
title('Pack Voltage Over Drive Cycle');
grid on; set(gca,'FontName','Arial','FontSize',10);

subplot(3,2,6);
dist_km_arr = distance/1000;
yyaxis left;
plot(dist_km_arr, SOC*100,'b-','LineWidth',2);
ylabel('SOC (%)');
yyaxis right;
plot(dist_km_arr, v_kmh,'r-','LineWidth',1,'Alpha',0.6);
ylabel('Speed (km/h)');
xlabel('Distance (km)');
title('SOC vs Distance (Range Analysis)');
grid on; set(gca,'FontName','Arial','FontSize',10);

sgtitle('AI-BMS: Full EV Drivetrain Simulation (Battery + Motor + Vehicle)',...
        'FontSize',14,'FontWeight','bold');

%% ?? Summary ???????????????????????????????????????????????????
fprintf('Drivetrain Simulation Results:\n');
fprintf('  Distance driven:      %.2f km\n',    dist_km);
fprintf('  SOC: %.0f%% ? %.0f%% (used %.1f%%)\n', SOC(1)*100, SOC(N)*100, SOC_drop);
fprintf('  Energy used:          %.2f kWh\n',   E_used_kwh);
fprintf('  Energy recovered:     %.2f Wh (regen)\n', E_regen);
fprintf('  Efficiency:           %.1f Wh/km\n', efficiency);
fprintf('  Estimated full range: %.0f km\n',    range_km);
fprintf('  Regen recovery rate:  %.1f%%\n',     E_regen/(E_used_kwh*1000+1)*100);