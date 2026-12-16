%% Adaptive Exponential Functional Link Network (AEFLN) - LMS
clc; clear; close all;

%% Parameters
no_of_independent_trials = 10;
no_of_inputs = 100000;
N            = 10;      % Input buffer length
AEFLN_order  = 2;       % Harmonics per tap
mu_weight    = 0.01;    % Weight step size
mu_a         = 0.05;    % Exponential factor step size
a_init       = 10;      % Initial exponential factor
L            = (1:AEFLN_order)';

M = 1 + N + 2 * AEFLN_order * N;
err_aefln = zeros(no_of_independent_trials, no_of_inputs);
des_aefln = zeros(no_of_independent_trials, no_of_inputs);
a_acc     = zeros(1, no_of_inputs);

%% Monte Carlo Simulation
for itr = 1:no_of_independent_trials
    fprintf('Trial %d of %d\n', itr, no_of_independent_trials);
    rng(itr);

    input   = rand(1, no_of_inputs) - 0.5;
    noise   = awgn(input, 30) - input;
    q       = 1.5*input - 0.3*input.^2;
    rho     = 0.5*ones(size(q));
    rho(q > 0) = 4;
    desired = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5) + noise;

    buf    = zeros(1, N);
    w      = zeros(1, M);
    a      = a_init;
    e      = zeros(1, no_of_inputs);
    a_hist = zeros(1, no_of_inputs);

    for i = 1:no_of_inputs
        buf = [input(i), buf(1:end-1)];
        [phi, g] = aefln_features(buf, a, L);

        e(i)  = desired(i) - w * phi.';
        a_new = a + mu_a * e(i) * (g * w.');
        w     = w + mu_weight * e(i) * phi;
        a     = max(a_new, 0);

        a_hist(i) = a;
    end

    err_aefln(itr, :) = e.^2;
    des_aefln(itr, :) = desired.^2;
    a_acc = a_acc + a_hist / no_of_independent_trials;
end

%% Smoothing and Metrics
len_s = 200;
h = ones(1, len_s) / len_s;
e2_smooth = filter(h, 1, mean(err_aefln, 1));
d2_smooth = filter(h, 1, mean(des_aefln, 1));

mse_dB         = 10*log10(max(e2_smooth, eps));
atten_dB       = 10*log10(max(d2_smooth, eps) ./ max(e2_smooth, eps));
noise_floor_dB = 10*log10((1/12) / 1000);
max_atten_dB   = 10*log10(mean(mean(des_aefln)) / ((1/12) / 1000));

final_mse_dB   = 10*log10(mean(mean(err_aefln(:, end-999:end))));
final_atten_dB = 10*log10(mean(mean(des_aefln(:, end-999:end))) / ...
                          mean(mean(err_aefln(:, end-999:end))));
conv_iter      = find(mse_dB(len_s:end) <= final_mse_dB + 2, 1) + len_s - 1;
if isempty(conv_iter), conv_iter = NaN; end

%% Identified Nonlinearity (Last Trial)
xg = linspace(-0.5, 0.5, 1001);
qg = 1.5*xg - 0.3*xg.^2;
rg = 0.5*ones(size(qg));
rg(qg > 0) = 4;
f_true = 2*((1 ./ (1 + exp(-rg.*qg))) - 0.5);

f_est = zeros(size(xg));
for t = 1:numel(xg)
    b = [xg(t), zeros(1, N-1)];
    f_est(t) = w * aefln_features(b, a, L).';
end
fit_err_dB = 10*log10(mean((f_est - f_true).^2));

%% Plots
figure;
plot(mse_dB, 'LineWidth', 1.2); hold on;
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('AEFLN', 'Noise floor', 'Location', 'northeast');
title(sprintf('AEFLN Learning Curve (Order %d)', AEFLN_order));

figure;
plot(atten_dB, 'LineWidth', 1.2); hold on;
plot([1 no_of_inputs], max_atten_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend('AEFLN', 'Theoretical max', 'Location', 'southeast');
title(sprintf('AEFLN Error Attenuation Curve (Order %d)', AEFLN_order));

figure;
subplot(2,1,1);
plot(xg, f_true, 'k', 'LineWidth', 1.8); hold on;
plot(xg, f_est, '--', 'LineWidth', 1.4);
xlabel('x'); ylabel('f(x)'); grid on;
legend('True plant', 'AEFLN estimate', 'Location', 'northwest');
title('Identified Nonlinearity (Last Trial)');

subplot(2,1,2);
plot(xg, f_est - f_true, 'LineWidth', 1.3);
xlabel('x'); ylabel('f_{hat}(x) - f(x)'); grid on;
title('Modelling Error Across Input Range');

figure;
plot(a_acc, 'LineWidth', 1.2);
xlabel('Iterations'); ylabel('a(n)'); grid on;
title('Adaptation of Exponential Factor (Mean Over Trials)');

%% Summary
fprintf('\nWeights: %d | Final MSE: %.2f dB | Attenuation: %.2f dB | Conv Iter: %.0f | Fit Error: %.2f dB | Final a: %.3f\n', ...
        M, final_mse_dB, final_atten_dB, conv_iter, fit_err_dB, a_acc(end));

%% Local Function
function [phi, g] = aefln_features(buf, a, L)
    N  = numel(buf);
    ax = abs(buf);
    E  = exp(-a * ax);
    S  = E .* sin(pi * L * buf);
    C  = E .* cos(pi * L * buf);

    phi = [1, buf, S(:).', C(:).'];
    g   = [zeros(1, 1 + N), reshape(-ax .* S, 1, []), reshape(-ax .* C, 1, [])];
end