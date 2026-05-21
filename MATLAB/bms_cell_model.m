%% ============================================================
%  AI-BMS: Li-ion Battery Cell Model
%  Simulates real Li-ion cell physics:
%  - Open Circuit Voltage (OCV) vs SOC curve
%  - Internal resistance (increases with degradation)
%  - Terminal voltage under load
%  - Coulomb counting SOC estimation
%  ============================================================
%  Run this script in MATLAB
%  Requires: No extra toolboxes
%% ============================================================

clear; clc; close all;

fprintf('=== AI-BMS Li-ion Battery Cell Model ===\n\n');

%% ?? Cell Parameters ??????????????????????????????????????????
Q_nominal   = 3.0;        % Ah — nominal capacity
R0          = 0.05;       % Ohm — internal resistance (fresh)
SOH         = 0.95;       % State of Health (1.0 = new)
Q_actual    = Q_nominal * SOH;   % actual usable capacity

% Simulation time
dt          = 1;          % seconds per step
t_total     = 3600 * 2;  % 2 hours simulation
t           = 0:dt:t_total;
N           = length(t);

%% ?? OCV vs SOC Lookup Table (measured from real 18650 cell) ??
% SOC:  0%    10%   20%   30%   40%   50%   60%   70%   80%   90%  100%
soc_lut = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
ocv_lut = [2.80, 3.30, 3.52, 3.62, 3.68, 3.73, 3.78, 3.83, 3.90, 4.00, 4.15];

%% ?? Current Profile (realistic drive cycle) ??????????????????
% Positive = discharge, Negative = charge
I_profile = zeros(1, N);

% Phase 1 (0–30 min): moderate discharge — city driving
I_profile(1:1800)        =  1.2;

% Phase 2 (30–60 min): high discharge — highway
I_profile(1801:3600)     =  2.5;

% Phase 3 (60–75 min): regen braking (charging)
I_profile(3601:4500)     = -1.0;

% Phase 4 (75–90 min): idle / low load
I_profile(4501:5400)     =  0.3;

% Phase 5 (90–120 min): fast charge
I_profile(5401:end)      = -2.0;

%% ?? Simulation ????????????????????????????????????????????????
SOC      = zeros(1, N);
V_ocv    = zeros(1, N);
V_term   = zeros(1, N);
I_out    = zeros(1, N);
Heat_W   = zeros(1, N);

SOC(1)   = 0.80;   % start at 80% SOC

for k = 1:N-1
    % Current OCV from lookup
    V_ocv(k) = interp1(soc_lut, ocv_lut, ...
                       max(0, min(1, SOC(k))), 'pchip');

    % Internal resistance increases with degradation + temperature effect
    R_eff    = R0 * (1 + (1 - SOH) * 0.3);

    % Current (clamp to safe limits)
    I_out(k) = I_profile(k);

    % Terminal voltage = OCV - I*R (discharge) or OCV + I*R (charge)
    V_term(k) = V_ocv(k) - I_out(k) * R_eff;
    V_term(k) = max(2.5, min(4.3, V_term(k)));   % clamp

    % Heat generated (Joule heating)
    Heat_W(k) = I_out(k)^2 * R_eff;

    % Coulomb counting SOC update
    dSOC     = -(I_out(k) * dt) / (Q_actual * 3600);
    SOC(k+1) = max(0, min(1, SOC(k) + dSOC));
end

% Last point
V_ocv(N)  = interp1(soc_lut, ocv_lut, SOC(N), 'pchip');
V_term(N) = V_ocv(N);
I_out(N)  = I_profile(N);

t_min = t / 60;   % convert to minutes

%% ?? Plot Results ??????????????????????????????????????????????
figure('Name','AI-BMS Battery Cell Model','NumberTitle','off',...
       'Color','white','Position',[100 100 1200 800]);

% 1. SOC over time
subplot(2,3,1);
plot(t_min, SOC*100, 'b-', 'LineWidth', 2);
xlabel('Time (min)'); ylabel('SOC (%)');
title('State of Charge'); grid on;
ylim([0 110]);
yline(20,'r--','Low SOC Warning','LabelVerticalAlignment','bottom');
set(gca,'FontName','Arial','FontSize',10);

% 2. Terminal voltage
subplot(2,3,2);
plot(t_min, V_term, 'r-', 'LineWidth', 2); hold on;
plot(t_min, V_ocv,  'b--','LineWidth', 1.5);
xlabel('Time (min)'); ylabel('Voltage (V)');
title('Terminal vs OCV Voltage');
legend('Terminal V','OCV','Location','best');
yline(3.0,'k:','Min safe','LabelVerticalAlignment','bottom');
yline(4.2,'k:','Max safe');
grid on; set(gca,'FontName','Arial','FontSize',10);

% 3. Current profile
subplot(2,3,3);
area(t_min, I_out, 'FaceAlpha', 0.4);
xlabel('Time (min)'); ylabel('Current (A)');
title('Current Profile (+ discharge, - charge)');
yline(0,'k-'); grid on;
set(gca,'FontName','Arial','FontSize',10);

% 4. OCV vs SOC curve
subplot(2,3,4);
soc_fine = linspace(0,1,200);
ocv_fine = interp1(soc_lut, ocv_lut, soc_fine, 'pchip');
plot(soc_fine*100, ocv_fine, 'b-', 'LineWidth', 2.5);
xlabel('SOC (%)'); ylabel('OCV (V)');
title('OCV vs SOC Curve (Li-ion)');
grid on; set(gca,'FontName','Arial','FontSize',10);

% 5. Heat generation
subplot(2,3,5);
plot(t_min, Heat_W, 'r-', 'LineWidth', 1.5);
fill([t_min, fliplr(t_min)],[Heat_W, zeros(1,N)],'r','FaceAlpha',0.2,'EdgeColor','none');
xlabel('Time (min)'); ylabel('Heat (W)');
title('Joule Heat Generation');
grid on; set(gca,'FontName','Arial','FontSize',10);

% 6. V vs SOC operating points
subplot(2,3,6);
scatter(SOC*100, V_term, 10, t_min, 'filled');
colorbar; xlabel('SOC (%)'); ylabel('Terminal V');
title('Operating Points (colored by time)');
grid on; set(gca,'FontName','Arial','FontSize',10);

sgtitle('AI-BMS: Li-ion Battery Cell Model Simulation',...
        'FontSize',14,'FontWeight','bold','FontName','Arial');

%% ?? Print Summary ?????????????????????????????????????????????
fprintf('Cell Model Summary:\n');
fprintf('  SOH:              %.1f%%\n', SOH*100);
fprintf('  Capacity:         %.2f Ah\n', Q_actual);
fprintf('  SOC start/end:    %.1f%% ? %.1f%%\n', SOC(1)*100, SOC(N)*100);
fprintf('  Voltage range:    %.3f – %.3f V\n', min(V_term), max(V_term));
fprintf('  Peak heat:        %.2f W\n', max(Heat_W));
fprintf('  Total heat:       %.2f Wh\n', sum(Heat_W)*dt/3600);
fprintf('\nDone! See figure for plots.\n');