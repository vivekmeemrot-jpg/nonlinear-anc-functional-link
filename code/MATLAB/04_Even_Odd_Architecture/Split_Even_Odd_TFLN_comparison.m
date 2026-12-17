%% Standard TFLN vs. Split TFLN vs. Even-Odd TFLN (Asymmetric Sigmoid Plant)
%  Equal 51-weight budget (N = 10) at 50 dB SNR (~ -57 dB noise floor)
clc; clear; close all;

%% Parameters
no_of_independent_trials = 10;
no_of_inputs = 1000000;
N      = 10;        % Tap-delay buffer length
snr_dB = 50;        % 50 dB SNR -> ~ -57 dB noise floor
mu     = 0.02;      % LMS step size

L_tfln = (1:2)';    % Order K = 2 -> 1 + 10 + 40 = 51 weights
L_1    = 1;         % Order K = 1 -> 51 weights for Split & Even-Odd TFLN

M_tfln  = 1 + N + 2*numel(L_tfln)*N;
M_split = 1 + N + 4*numel(L_1)*N;
M_eo    = 1 + 2*N + 3*numel(L_1)*N;

err_tfln  = zeros(no_of_independent_trials, no_of_inputs, 'single');
err_split = zeros(no_of_independent_trials, no_of_inputs, 'single');
err_eo    = zeros(no_of_independent_trials, no_of_inputs, 'single');
des_sq    = zeros(no_of_independent_trials, no_of_inputs, 'single');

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

    buf     = zeros(1, N);
    w_tfln  = zeros(1, M_tfln);
    w_split = zeros(1, M_split);
    w_eo    = zeros(1, M_eo);

    e_tfln  = zeros(1, no_of_inputs);
    e_split = zeros(1, no_of_inputs);
    e_eo    = zeros(1, no_of_inputs);

    for i = 1:no_of_inputs
        buf = [input(i), buf(1:end-1)];
        d   = desired(i);

        % 1. Standard TFLN (K = 2, 51 weights)
        At        = pi * L_tfln * buf;
        phi_t     = [1, buf, reshape(sin(At), 1, []), reshape(cos(At), 1, [])];
        e_tfln(i) = d - w_tfln * phi_t.';
        w_tfln    = w_tfln + mu * e_tfln(i) * phi_t;

        % 2. Split TFLN (K = 1, 51 weights)
        xp         = max(buf, 0);
        xn         = min(buf, 0);
        Ap         = pi * L_1 * xp;
        An         = pi * L_1 * xn;
        phi_s      = [1, buf, reshape(sin(Ap), 1, []), reshape(cos(Ap) - 1, 1, []), ...
                              reshape(sin(An), 1, []), reshape(cos(An) - 1, 1, [])];
        e_split(i) = d - w_split * phi_s.';
        w_split    = w_split + mu * e_split(i) * phi_s;

        % 3. Even-Odd TFLN (K = 1, 51 weights)
        Ae       = pi * L_1 * buf;
        cos_even = 1 - cos(Ae);
        phi_e    = [1, buf, abs(buf), reshape(sin(Ae), 1, []), ...
                    reshape(cos_even, 1, []), reshape(sign(buf) .* cos_even, 1, [])];
        e_eo(i)  = d - w_eo * phi_e.';
        w_eo     = w_eo + mu * e_eo(i) * phi_e;
    end

    err_tfln(itr, :)  = single(e_tfln.^2);
    err_split(itr, :) = single(e_split.^2);
    err_eo(itr, :)    = single(e_eo.^2);
    des_sq(itr, :)    = single(desired.^2);
end

%% Smoothing and Metrics
len_s = 200;
h = ones(1, len_s) / len_s;

e2_tfln  = filter(h, 1, double(mean(err_tfln, 1)));
e2_split = filter(h, 1, double(mean(err_split, 1)));
e2_eo    = filter(h, 1, double(mean(err_eo, 1)));
d2_avg   = filter(h, 1, double(mean(des_sq, 1)));

mse_tfln_dB  = 10*log10(max(e2_tfln, eps));
mse_split_dB = 10*log10(max(e2_split, eps));
mse_eo_dB    = 10*log10(max(e2_eo, eps));

atten_tfln_dB  = 10*log10(max(d2_avg, eps) ./ max(e2_tfln, eps));
atten_split_dB = 10*log10(max(d2_avg, eps) ./ max(e2_split, eps));
atten_eo_dB    = 10*log10(max(d2_avg, eps) ./ max(e2_eo, eps));

noise_floor_dB = 10*log10(mean(p.^2) / (10^(snr_dB/10)));
max_atten_dB   = 10*log10(mean(double(des_sq(:))) / (10^(noise_floor_dB/10)));

final_d2    = mean(mean(double(des_sq(:, end-999:end))));
final_tfln  = 10*log10(mean(mean(double(err_tfln(:, end-999:end)))));
final_split = 10*log10(mean(mean(double(err_split(:, end-999:end)))));
final_eo    = 10*log10(mean(mean(double(err_eo(:, end-999:end)))));

atten_tfln  = 10*log10(final_d2 / mean(mean(double(err_tfln(:, end-999:end)))));
atten_split = 10*log10(final_d2 / mean(mean(double(err_split(:, end-999:end)))));
atten_eo    = 10*log10(final_d2 / mean(mean(double(err_eo(:, end-999:end)))));

conv_tfln  = find(mse_tfln_dB(len_s:end)  <= final_tfln  + 2, 1) + len_s - 1;
conv_split = find(mse_split_dB(len_s:end) <= final_split + 2, 1) + len_s - 1;
conv_eo    = find(mse_eo_dB(len_s:end)    <= final_eo    + 2, 1) + len_s - 1;
if isempty(conv_tfln),  conv_tfln  = NaN; end
if isempty(conv_split), conv_split = NaN; end
if isempty(conv_eo),    conv_eo    = NaN; end

%% Identified Nonlinearity (Last Trial)
xg = linspace(-0.5, 0.5, 4001);
qg = 1.5*xg - 0.3*xg.^2;
rg = 0.5*ones(size(qg));
rg(qg > 0) = 4;
f_true = 2*((1 ./ (1 + exp(-rg.*qg))) - 0.5);

f_tfln  = zeros(size(xg));
f_split = zeros(size(xg));
f_eo    = zeros(size(xg));
for t = 1:numel(xg)
    b = [xg(t), zeros(1, N-1)];

    At = pi * L_tfln * b;
    f_tfln(t) = w_tfln * [1, b, reshape(sin(At), 1, []), reshape(cos(At), 1, [])].';

    xp = max(b, 0); xn = min(b, 0);
    Ap = pi * L_1 * xp; An = pi * L_1 * xn;
    f_split(t) = w_split * [1, b, reshape(sin(Ap), 1, []), reshape(cos(Ap) - 1, 1, []), ...
                                  reshape(sin(An), 1, []), reshape(cos(An) - 1, 1, [])].';

    Ae = pi * L_1 * b; ce = 1 - cos(Ae);
    f_eo(t) = w_eo * [1, b, abs(b), reshape(sin(Ae), 1, []), ...
                      reshape(ce, 1, []), reshape(sign(b) .* ce, 1, [])].';
end
fit_tfln_dB  = 10*log10(mean((f_tfln  - f_true).^2));
fit_split_dB = 10*log10(mean((f_split - f_true).^2));
fit_eo_dB    = 10*log10(mean((f_eo    - f_true).^2));

%% Plots
figure;
plot(mse_tfln_dB,  'LineWidth', 1.2); hold on;
plot(mse_split_dB, 'LineWidth', 1.2);
plot(mse_eo_dB,    'LineWidth', 1.3);
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('Standard TFLN (K=2)', 'Split TFLN (K=1)', 'Even-Odd TFLN (K=1)', ...
       sprintf('Noise floor (%.1f dB)', noise_floor_dB), 'Location', 'northeast');
title('Asymmetric Sigmoid Plant: MSE Learning Curves (Equal 51 Weights)');

figure;
plot(atten_tfln_dB,  'LineWidth', 1.2); hold on;
plot(atten_split_dB, 'LineWidth', 1.2);
plot(atten_eo_dB,    'LineWidth', 1.3);
plot([1 no_of_inputs], max_atten_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend('Standard TFLN (K=2)', 'Split TFLN (K=1)', 'Even-Odd TFLN (K=1)', ...
       'Theoretical max', 'Location', 'southeast');
title('Asymmetric Sigmoid Plant: Error Attenuation Curves (Equal 51 Weights)');

figure;
subplot(2,1,1);
plot(xg, f_true,  'k',  'LineWidth', 1.8); hold on;
plot(xg, f_tfln,  '--', 'LineWidth', 1.2);
plot(xg, f_split, '-.', 'LineWidth', 1.2);
plot(xg, f_eo,    ':',  'LineWidth', 1.8);
xlabel('x'); ylabel('f(x)'); grid on;
legend('True asymmetric sigmoid', 'Standard TFLN', 'Split TFLN', 'Even-Odd TFLN', ...
       'Location', 'northwest');
title('Identified Nonlinearity (Last Trial)');

subplot(2,1,2);
plot(xg, f_tfln  - f_true, 'LineWidth', 1.2); hold on;
plot(xg, f_split - f_true, 'LineWidth', 1.2);
plot(xg, f_eo    - f_true, 'LineWidth', 1.3);
xlabel('x'); ylabel('f_{hat}(x) - f(x)'); grid on;
legend('Standard TFLN', 'Split TFLN', 'Even-Odd TFLN', 'Location', 'best');
title('Pointwise Approximation Error Across Input Range');

%% Printed Comparison Table
fprintf('\n=================================================================================\n');
fprintf('%-34s %14s %14s %14s\n', 'Metric', 'Standard TFLN', 'Split TFLN', 'Even-Odd TFLN');
fprintf('---------------------------------------------------------------------------------\n');
fprintf('%-34s %14d %14d %14d\n',       'Adaptive weights', M_tfln, M_split, M_eo);
fprintf('%-34s %14.2f %14.2f %14.2f\n', 'Final MSE, last 1000 iter (dB)', final_tfln, final_split, final_eo);
fprintf('%-34s %14.2f %14.2f %14.2f\n', 'Error attenuation (dB)', atten_tfln, atten_split, atten_eo);
fprintf('%-34s %14.0f %14.0f %14.0f\n', 'Iterations within 2 dB of final', conv_tfln, conv_split, conv_eo);
fprintf('%-34s %14.2f %14.2f %14.2f\n', 'Nonlinearity fit error (dB)', fit_tfln_dB, fit_split_dB, fit_eo_dB);
fprintf('%-34s %14.2f %14.2f %14.2f\n', 'Noise floor (dB)', noise_floor_dB, noise_floor_dB, noise_floor_dB);
fprintf('=================================================================================\n');
fprintf('Even-Odd TFLN gain over Split TFLN: %.2f dB\n', final_split - final_eo);