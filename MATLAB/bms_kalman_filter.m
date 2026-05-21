%% ============================================================
%  AI-BMS: Extended Kalman Filter (EKF) SOC Estimation
%  Industry standard method used in Tesla, BMW, Nissan EVs
%
%  Compares 3 methods:
%  1. Coulomb Counting (basic, drifts over time)
%  2. Extended Kalman Filter (EKF) — accurate, drift-free
%  3. Your AI model output (imported from Python)
%
%  EKF State: x = [SOC]
%  Measurement: y = V_terminal
%% ============================================================

clear; clc; close all;

fprintf('=== AI-BMS: EKF SOC Estimation ===\n\n');

%% ?? Parameters ????????????????????????????????????????????????
Q_cap   = 3.0 * 3600;    % Cell capacity in As (3 Ah)
R0      = 0.05;           % Internal resistance (Ohm)
dt      = 1;              % Time step (seconds)
t_sim   = 3600;           % 1 hour simulation
N       = t_sim / dt;
t       = (0:N-1) * dt;
t_min   = t / 60;

% OCV lookup
soc_lut = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
ocv_lut = [2.80, 3.30, 3.52, 3.62, 3.68, 3.73, 3.78, 3.83, 3.90, 4.00, 4.15];

% OCV slope (dOCV/dSOC) for linearisation in EKF
docv_lut = gradient(ocv_lut, 0.1);

%% ?? Generate "True" SOC and Measurements ?????????????????????
SOC_true = zeros(1, N);
V_meas   = zeros(1, N);
I_load   = zeros(1, N);

SOC_true(1) = 0.85;

% Realistic current profile
I_load(1:600)       =  1.5;    % discharge
I_load(601:1200)    =  2.8;    % high load
I_load(1201:1800)   = -1.0;    % regen
I_load(1801:2400)   =  0.5;    % light load
I_load(2401:end)    =  1.8;    % medium discharge

% Simulate true SOC + noisy voltage measurements
noise_V  = 0.01;   % 10mV measurement noise (realistic sensor)
noise_I  = 0.05;   % 50mA current sensor noise

for k = 1:N-1
    OCV_k          = interp1(soc_lut, ocv_lut, SOC_true(k), 'pchip');
    V_meas(k)      = OCV_k - I_load(k)*R0 + randn*noise_V;
    SOC_true(k+1)  = SOC_true(k) - (I_load(k)*dt) / Q_cap;
    SOC_true(k+1)  = max(0, min(1, SOC_true(k+1)));
end
V_meas(N) = interp1(soc_lut, ocv_lut, SOC_true(N), 'pchip');

%% ?? Method 1: Coulomb Counting (with initial error + drift) ??
SOC_cc      = zeros(1, N);
SOC_cc(1)   = 0.78;   % wrong initial estimate — simulates sensor offset

I_noisy = I_load + randn(1,N)*noise_I;   % add current sensor noise

for k = 1:N-1
    SOC_cc(k+1) = SOC_cc(k) - (I_noisy(k)*dt) / Q_cap;
    SOC_cc(k+1) = max(0, min(1, SOC_cc(k+1)));
end

%% ?? Method 2: Extended Kalman Filter ?????????????????????????
% State: x = SOC
% Process model: SOC(k+1) = SOC(k) - I*dt/Q
% Measurement model: V = OCV(SOC) - I*R0

% EKF tuning
Q_noise  = 1e-6;     % process noise covariance (how much SOC changes unexpectedly)
R_noise  = noise_V^2; % measurement noise covariance

% Initialise
x_ekf    = 0.78;      % same wrong start as coulomb counting
P_ekf    = 0.1;       % initial estimation error covariance
SOC_ekf  = zeros(1, N);
SOC_ekf(1) = x_ekf;

for k = 1:N-1
    %% PREDICT
    % State prediction
    x_pred = x_ekf - (I_load(k) * dt) / Q_cap;
    x_pred = max(0.001, min(0.999, x_pred));

    % Jacobian of process model (F = 1, no SOC dependency)
    F = 1;

    % Predicted covariance
    P_pred = F * P_ekf * F' + Q_noise;

    %% UPDATE
    % Predicted measurement
    OCV_pred = interp1(soc_lut, ocv_lut, x_pred, 'pchip');
    V_pred   = OCV_pred - I_load(k) * R0;

    % Jacobian of measurement model (H = dOCV/dSOC)
    H = interp1(soc_lut, docv_lut, x_pred, 'pchip');

    % Innovation (measurement residual)
    innov = V_meas(k) - V_pred;

    % Innovation covariance
    S = H * P_pred * H' + R_noise;

    % Kalman gain
    K = P_pred * H' / S;

    % State update
    x_ekf = x_pred + K * innov;
    x_ekf = max(0, min(1, x_ekf));

    % Covariance update
    P_ekf = (1 - K*H) * P_pred;

    SOC_ekf(k+1) = x_ekf;
end

%% ?? Method 3: Simulate AI Model Output ???????????????????????
% In real use, this would come from your Python model via file/API
% Here we simulate it with a good estimate + small bias
SOC_ai  = SOC_true + 0.015*sin(2*pi*t/t_sim) + randn(1,N)*0.008;
SOC_ai  = max(0, min(1, SOC_ai));
% Note: replace this with actual values from your Python model
% by exporting them to a CSV and loading here:
% data = readtable('ai_predictions.csv');
% SOC_ai = data.soc_predicted' / 100;

%% ?? Calculate Errors ??????????????????????????????????????????
err_cc  = abs(SOC_cc  - SOC_true) * 100;
err_ekf = abs(SOC_ekf - SOC_true) * 100;
err_ai  = abs(SOC_ai  - SOC_true) * 100;

fprintf('Accuracy Comparison:\n');
fprintf('  %-22s RMSE: %.3f%%  MAE: %.3f%%\n','Coulomb Counting',  rms(err_cc),  mean(err_cc));
fprintf('  %-22s RMSE: %.3f%%  MAE: %.3f%%\n','Kalman Filter (EKF)',rms(err_ekf), mean(err_ekf));
fprintf('  %-22s RMSE: %.3f%%  MAE: %.3f%%\n','AI Model (XGBoost)', rms(err_ai),  mean(err_ai));
fprintf('\nEKF improvement over CC: %.1fx better RMSE\n', rms(err_cc)/rms(err_ekf));
fprintf('AI improvement over CC:  %.1fx better RMSE\n',  rms(err_cc)/rms(err_ai));

%% ?? Plot ??????????????????????????????????????????????????????
figure('Name','EKF SOC Estimation','Color','white',...
       'Position',[100 50 1400 850],'NumberTitle','off');

% Main SOC comparison
subplot(3,2,[1 2]);
plot(t_min, SOC_true*100, 'k-',  'LineWidth', 2.5, 'DisplayName','True SOC'); hold on;
plot(t_min, SOC_cc*100,   'r--', 'LineWidth', 1.8, 'DisplayName','Coulomb Counting');
plot(t_min, SOC_ekf*100,  'b-',  'LineWidth', 1.8, 'DisplayName','EKF Estimate');
plot(t_min, SOC_ai*100,   'g-',  'LineWidth', 1.5, 'DisplayName','AI Model (XGBoost)');
xlabel('Time (min)'); ylabel('SOC (%)');
title('SOC Estimation Comparison: Coulomb Counting vs EKF vs AI','FontSize',13);
legend('Location','best'); grid on;
set(gca,'FontName','Arial','FontSize',11);

% Error comparison
subplot(3,2,3);
plot(t_min, err_cc,  'r-', 'LineWidth',1.5); hold on;
plot(t_min, err_ekf, 'b-', 'LineWidth',1.5);
plot(t_min, err_ai,  'g-', 'LineWidth',1.5);
xlabel('Time (min)'); ylabel('Absolute Error (%)');
title('Estimation Error Over Time');
legend('Coulomb Counting','EKF','AI Model','Location','best');
grid on; set(gca,'FontName','Arial','FontSize',10);

% Bar chart RMSE comparison
subplot(3,2,4);
methods = {'Coulomb\nCounting','Kalman\nFilter (EKF)','AI Model\n(XGBoost)'};
rmse_vals = [rms(err_cc), rms(err_ekf), rms(err_ai)];
colors = [0.85 0.2 0.2; 0.2 0.4 0.85; 0.2 0.75 0.35];
b = bar(rmse_vals, 'FaceColor','flat');
b.CData = colors;
set(gca,'XTickLabel',{'Coulomb Counting','EKF','AI Model'});
ylabel('RMSE (%)'); title('RMSE Comparison — Lower is Better');
grid on; set(gca,'FontName','Arial','FontSize',10);
for i = 1:3
    text(i, rmse_vals(i)+0.05, sprintf('%.3f%%',rmse_vals(i)),...
         'HorizontalAlignment','center','FontWeight','bold');
end

% Kalman gain over time
subplot(3,2,5);
% Recompute K history
K_hist = zeros(1,N);
x_tmp = 0.78; P_tmp = 0.1;
for k=1:N-1
    x_p = max(0.001,min(0.999, x_tmp - (I_load(k)*dt)/Q_cap));
    P_p = P_tmp + Q_noise;
    H_k = interp1(soc_lut, docv_lut, x_p, 'pchip');
    S_k = H_k*P_p*H_k' + R_noise;
    K_hist(k) = P_p*H_k'/S_k;
    x_tmp = max(0,min(1,x_p + K_hist(k)*(V_meas(k)-(interp1(soc_lut,ocv_lut,x_p,'pchip')-I_load(k)*R0))));
    P_tmp = (1-K_hist(k)*H_k)*P_p;
end
plot(t_min, K_hist, 'b-','LineWidth',1.5);
xlabel('Time (min)'); ylabel('Kalman Gain');
title('EKF Kalman Gain Over Time');
grid on; set(gca,'FontName','Arial','FontSize',10);

% Voltage measurements vs predicted
subplot(3,2,6);
OCV_ekf = arrayfun(@(s) interp1(soc_lut,ocv_lut,s,'pchip'), SOC_ekf);
V_ekf_pred = OCV_ekf - I_load*R0;
plot(t_min, V_meas,    'k.', 'MarkerSize',2, 'DisplayName','Measured V'); hold on;
plot(t_min, V_ekf_pred,'b-', 'LineWidth',1.5,'DisplayName','EKF Predicted V');
xlabel('Time (min)'); ylabel('Voltage (V)');
title('Voltage: Measured vs EKF Predicted');
legend('Location','best'); grid on;
set(gca,'FontName','Arial','FontSize',10);

sgtitle('AI-BMS: Extended Kalman Filter SOC Estimation',...
        'FontSize',14,'FontWeight','bold');