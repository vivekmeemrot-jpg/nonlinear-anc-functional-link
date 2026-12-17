%% Even-Odd Trigonometric Functional Link Network (Even-Odd TFLN) - LMS
%  Basis: [1, x, |x|, sin(pi*k*x), 1 - cos(pi*k*x), sgn(x)*(1 - cos(pi*k*x))]
%  Continuous and differentiable at x = 0 (eliminates Split-TFLN jump at x = 0)
clc; clear; close all;

%% Parameters
no_of_independent_trials = 10;
no_of_inputs = 1000000;
N            = 10;      % Input buffer length
fln_order    = 1;       % Expansion order K (N=10, K=1 -> 51 weights)
snr_dB       = 50;      % 50 dB SNR -> ~ -57 dB noise floor
mu           = 0.02;    % LMS step size
L            = (1:fln_order)';

M = numel(even_odd_tfln_features(zeros(1, N), L));
err_eo = zeros(no_of_independent_trials, no_of_inputs);
des_eo = zeros(no_of_independent_trials, no_of_inputs);

%% Monte Carlo Simulation
for itr = 1:no_of_independent_trials
    fprintf('Trial %d of %d\n', itr, no_of_independent_trials);
    rng(itr);

    input = rand(1, no_of_inputs) - 0.5;
    q     = 1.5*input - 0.3*input.^2;
    rho   = 0.5*ones(size(q));
    rho(q > 0) = 4;
    p     = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5);

    desired = awgn(p, snr_dB, 'measured');

    buf = zeros(1, N);
    w   = zeros(1, M);
    e   = zeros(1, no_of_inputs);

    for i = 1:no_of_inputs
        buf  = [input(i), buf(1:end-1)];
        phi  = even_odd_tfln_features(buf, L);
        e(i) = desired(i) - w * phi.';
        w    = w + mu * e(i) * phi;
    end

    err_eo(itr, :) = e.^2;
    des_eo(itr, :) = desired.^2;
end

%% Smoothing and Metrics
len_s = 200;
h = ones(1, len_s) / len_s;
e2_smooth = filter(h, 1, mean(err_eo, 1));
d2_smooth = filter(h, 1, mean(des_eo, 1));

mse_dB         = 10*log10(max(e2_smooth, eps));
atten_dB       = 10*log10(max(d2_smooth, eps) ./ max(e2_smooth, eps));
noise_floor_dB = 10*log10(mean(p.^2) / (10^(snr_dB/10)));
max_atten_dB   = 10*log10(mean(mean(des_eo)) / (10^(noise_floor_dB/10)));

final_mse_dB   = 10*log10(mean(mean(err_eo(:, end-999:end))));
final_atten_dB = 10*log10(mean(mean(des_eo(:, end-999:end))) / ...
                          mean(mean(err_eo(:, end-999:end))));
conv_iter      = find(mse_dB(len_s:end) <= final_mse_dB + 2, 1) + len_s - 1;
if isempty(conv_iter), conv_iter = NaN; end

%% Identified Nonlinearity (Last Trial)
xg = linspace(-0.5, 0.5, 4001);
qg = 1.5*xg - 0.3*xg.^2;
rg = 0.5*ones(size(qg));
rg(qg > 0) = 4;
f_true = 2*((1 ./ (1 + exp(-rg.*qg))) - 0.5);

f_est = zeros(size(xg));
for t = 1:numel(xg)
    b = [xg(t), zeros(1, N-1)];
    f_est(t) = w * even_odd_tfln_features(b, L).';
end
fit_err_dB = 10*log10(mean((f_est - f_true).^2));

%% Plots
figure;
plot(mse_dB, 'LineWidth', 1.2); hold on;
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('Even-Odd TFLN', sprintf('Noise floor (%.1f dB)', noise_floor_dB), 'Location', 'best');
title(sprintf('Even-Odd TFLN Learning Curve (N = %d, K = %d, %d Weights)', N, fln_order, M));

figure;
plot(atten_dB, 'LineWidth', 1.2); hold on;
plot([1 no_of_inputs], max_atten_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend('Even-Odd TFLN', 'Theoretical max', 'Location', 'best');
title(sprintf('Even-Odd TFLN Error Attenuation Curve (N = %d, K = %d)', N, fln_order));

figure;
subplot(2,1,1);
plot(xg, f_true, 'k', 'LineWidth', 1.8); hold on;
plot(xg, f_est, '--', 'LineWidth', 1.4);
xlabel('x'); ylabel('f(x)'); grid on;
legend('True asymmetric sigmoid', 'Even-Odd TFLN estimate', 'Location', 'northwest');
title('Identified Nonlinearity (Last Trial)');

subplot(2,1,2);
plot(xg, f_est - f_true, 'LineWidth', 1.3);
xlabel('x'); ylabel('f_{hat}(x) - f(x)'); grid on;
title('Modelling Error Across Input Range (Smooth Transition at x = 0)');

%% Summary
fprintf('\nWeights: %d | Final MSE: %.2f dB | Attenuation: %.2f dB | Conv Iter: %.0f | Fit Error: %.2f dB | Noise Floor: %.2f dB\n', ...
        M, final_mse_dB, final_atten_dB, conv_iter, fit_err_dB, noise_floor_dB);

%% Local Function
function phi = even_odd_tfln_features(buf, L)
    A        = pi * L * buf;
    sin_odd  = sin(A);
    cos_even = 1 - cos(A);
    cos_odd  = sign(buf) .* cos_even;

    phi = [1, buf, abs(buf), ...
           reshape(sin_odd, 1, []), ...
           reshape(cos_even, 1, []), ...
           reshape(cos_odd, 1, [])];
end