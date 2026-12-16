%% Trigonometric Functional Link Network (TFLN) - LMS
clc; clear; close all;

%% Parameters
no_of_independent_trials = 10;
no_of_inputs = 100000;
N            = 15;      % Input buffer length
fln_order    = 2;       % Trigonometric expansion order
expand_taps  = N;       % Number of expanded taps
mu           = 0.01;    % LMS step size
L            = (1:fln_order)';

M = numel(tfln_features(zeros(1, N), L, expand_taps));
err_tfln = zeros(no_of_independent_trials, no_of_inputs);
des_tfln = zeros(no_of_independent_trials, no_of_inputs);

%% Monte Carlo Simulation
for itr = 1:no_of_independent_trials
    fprintf('Trial %d of %d\n', itr, no_of_independent_trials);
    rng(itr);

    input   = rand(1, no_of_inputs) - 0.5;
    noise   = awgn(input, 30) - input;
    desired = sign(sin(20*pi*input)) + noise;

    buf = zeros(1, N);
    w   = zeros(1, M);
    e   = zeros(1, no_of_inputs);

    for i = 1:no_of_inputs
        buf  = [input(i), buf(1:end-1)];
        phi  = tfln_features(buf, L, expand_taps);
        e(i) = desired(i) - w * phi.';
        w    = w + 2 * mu * e(i) * phi;
    end

    err_tfln(itr, :) = e.^2;
    des_tfln(itr, :) = desired.^2;
end

%% Smoothing and Metrics
len_s = 200;
h = ones(1, len_s) / len_s;
e2_smooth = filter(h, 1, mean(err_tfln, 1));
d2_smooth = filter(h, 1, mean(des_tfln, 1));

mse_dB         = 10*log10(max(e2_smooth, eps));
atten_dB       = 10*log10(max(d2_smooth, eps) ./ max(e2_smooth, eps));
noise_floor_dB = -30;
max_atten_dB   = 10*log10(mean(mean(des_tfln)) / 10^(noise_floor_dB/10));

final_mse_dB   = 10*log10(mean(mean(err_tfln(:, end-999:end))));
final_atten_dB = 10*log10(mean(mean(des_tfln(:, end-999:end))) / ...
    mean(mean(err_tfln(:, end-999:end))));

%% Identified Nonlinearity (Last Trial)
xg = linspace(-0.5, 0.5, 4001);
f_true = sign(sin(20*pi*xg));
f_est = zeros(size(xg));
for t = 1:numel(xg)
    b = [xg(t), zeros(1, N-1)];
    f_est(t) = w * tfln_features(b, L, expand_taps).';
end
fit_err_dB = 10*log10(mean((f_est - f_true).^2));

%% Plots
figure;
plot(mse_dB, 'LineWidth', 1.2); hold on;
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('TFLN', 'Noise floor', 'Location', 'best');
title(sprintf('TFLN Learning Curve (Order %d)', fln_order));

figure;
plot(atten_dB, 'LineWidth', 1.2); hold on;
plot([1 no_of_inputs], max_atten_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend('TFLN', 'Theoretical max', 'Location', 'best');
title(sprintf('TFLN Error Attenuation Curve (Order %d)', fln_order));

figure;
plot(xg, f_true, 'k', 'LineWidth', 1.2); hold on;
plot(xg, f_est, 'LineWidth', 1.5);
xlabel('x'); ylabel('f(x)'); grid on; ylim([-1.6 1.6]);
legend('True nonlinearity', 'TFLN estimate', 'Location', 'best');
title('Identified Nonlinearity');

%% Summary
fprintf('\nWeights: %d | Final MSE: %.2f dB | Attenuation: %.2f dB | Fit Error: %.2f dB\n', ...
    M, final_mse_dB, final_atten_dB, fit_err_dB);

%% Local Function
function phi = tfln_features(buf, L, n_exp)
A   = pi * L * buf(1:n_exp);
phi = [1, buf, reshape(sin(A), 1, []), reshape(cos(A), 1, [])];
end