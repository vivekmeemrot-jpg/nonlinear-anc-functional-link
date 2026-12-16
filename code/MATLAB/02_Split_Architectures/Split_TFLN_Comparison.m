%% ========================================================================
%  Trigonometric FLN (TFLN) on the asymmetric sigmoid loudspeaker model
%        q(n) = 1.5*x(n) - 0.3*x(n)^2
%        p(n) = 2 * (1 / (1 + exp(-rho * q(n))) - 0.5),  rho = 4 (q>0), 0.5 (q<=0)
%  WITHOUT split  vs  WITH split (x>0 / x<=0)
%
%  Without split : [1, x(n-k), sin(pi l x), cos(pi l x)]
%  With split    : x+ = max(x,0),  x- = min(x,0)
%                  [1, x+(n-k), x-(n-k),
%                   sin(pi l x+), cos(pi l x+) - 1,
%                   sin(pi l x-), cos(pi l x-) - 1]
%% ========================================================================
clc; clear; close all;

%% ----------------------------- Parameters ------------------------------
no_of_independent_trials = 10;
no_of_inputs = 100000;
N            = 10;      % input buffer length (linear taps)
fln_order    = 2;       % harmonics l = 1..fln_order
expand_taps  = N;       % number of taps given sin/cos expansion
snr_dB       = 30;      % SNR in dB (set to 50 for ~ -57 dB noise floor)
mu           = 0.01;    % LMS step (update uses 2*mu)

L   = (1:fln_order)';
M_u = 1 + N + 2 * fln_order * expand_taps;
M_s = 1 + 2 * N + 4 * fln_order * expand_taps;

%% ----------------------- Step-size sanity check -------------------------
K_tr = 2000;
tr_u = 0;
tr_s = 0;
for t = 1:K_tr
    b  = rand(1, N) - 0.5;
    Au = pi * L * b(1:expand_taps);
    pu = [1, b, reshape(sin(Au), 1, []), reshape(cos(Au), 1, [])];
    tr_u = tr_u + sum(pu.^2);

    xp = max(b, 0);
    xn = min(b, 0);
    Ap = pi * L * xp(1:expand_taps);
    An = pi * L * xn(1:expand_taps);
    ps = [1, xp, xn, ...
          reshape(sin(Ap), 1, []), reshape(cos(Ap) - 1, 1, []), ...
          reshape(sin(An), 1, []), reshape(cos(An) - 1, 1, [])];
    tr_s = tr_s + sum(ps.^2);
end
tr_u = tr_u / K_tr;
tr_s = tr_s / K_tr;

fprintf('Estimated tr(R): no split = %.1f, split = %.1f\n', tr_u, tr_s);
fprintf('Conservative LMS bound: mu < 1/(3 tr(R)) = %.4f (no split), %.4f (split)\n', ...
        1/(3*tr_u), 1/(3*tr_s));
if mu > 1/max(tr_u, tr_s)
    warning('mu = %.4f is likely too large for this feature set; reduce it.', mu);
end
pause(1);

err_u  = zeros(no_of_independent_trials, no_of_inputs, 'single');
err_s  = zeros(no_of_independent_trials, no_of_inputs, 'single');
des_sq = zeros(no_of_independent_trials, no_of_inputs, 'single');
p_pow  = 0;

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_independent_trials

    clc;
    fprintf('Independent Trial No: %d of %d\n', itr, no_of_independent_trials);
    rng(itr);

    % Common input, asymmetric sigmoid plant, and additive noise
    input = rand(1, no_of_inputs) - 0.5;        % uniform in [-0.5, 0.5]
    q     = 1.5*input - 0.3*input.^2;
    rho   = 0.5*ones(size(q));
    rho(q > 0) = 4;
    p       = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5);
    desired = awgn(p, snr_dB, 'measured');
    p_pow   = p_pow + mean(p.^2) / no_of_independent_trials;

    buf = zeros(1, N);
    w_u = zeros(1, M_u);
    w_s = zeros(1, M_s);
    e_u = zeros(1, no_of_inputs);
    e_s = zeros(1, no_of_inputs);

    for i = 1:no_of_inputs
        buf = [input(i), buf(1:end-1)];
        d   = desired(i);

        % 1) TFLN without split
        Au     = pi * L * buf(1:expand_taps);
        phi_u  = [1, buf, reshape(sin(Au), 1, []), reshape(cos(Au), 1, [])];
        e_u(i) = d - w_u * phi_u.';
        w_u    = w_u + 2 * mu * e_u(i) * phi_u;

        % 2) TFLN with split (x>0 / x<=0)
        xp     = max(buf, 0);
        xn     = min(buf, 0);
        Ap     = pi * L * xp(1:expand_taps);
        An     = pi * L * xn(1:expand_taps);
        phi_s  = [1, xp, xn, ...
                  reshape(sin(Ap), 1, []), reshape(cos(Ap) - 1, 1, []), ...
                  reshape(sin(An), 1, []), reshape(cos(An) - 1, 1, [])];
        e_s(i) = d - w_s * phi_s.';
        w_s    = w_s + 2 * mu * e_s(i) * phi_s;
    end

    err_u(itr, :)  = single(e_u.^2);
    err_s(itr, :)  = single(e_s.^2);
    des_sq(itr, :) = single(desired.^2);
end

%% ------------------------------ Smoothing ------------------------------
disp('Please Wait! Smoothing Operation is Going On...');
len_s = 200;
h = ones(1, len_s) / len_s;
mse_u     = filter(h, 1, double(mean(err_u, 1)));
mse_s     = filter(h, 1, double(mean(err_s, 1)));
d2_smooth = filter(h, 1, double(mean(des_sq, 1)));

mse_u_dB   = 10*log10(max(mse_u, eps));
mse_s_dB   = 10*log10(max(mse_s, eps));
atten_u_dB = 10*log10(max(d2_smooth, eps) ./ max(mse_u, eps));
atten_s_dB = 10*log10(max(d2_smooth, eps) ./ max(mse_s, eps));

noise_floor_dB = 10*log10(p_pow / 10^(snr_dB/10));
max_atten_dB   = 10*log10(mean(double(des_sq(:))) / 10^(noise_floor_dB/10));

%% --------------------------- Summary numbers ---------------------------
final_u  = 10*log10(mean(mean(double(err_u(:, end-999:end)))));
final_s  = 10*log10(mean(mean(double(err_s(:, end-999:end)))));
final_d2 = mean(mean(double(des_sq(:, end-999:end))));
atten_u  = 10*log10(final_d2 / mean(mean(double(err_u(:, end-999:end)))));
atten_s  = 10*log10(final_d2 / mean(mean(double(err_s(:, end-999:end)))));

conv_u = find(mse_u_dB(len_s:end) <= final_u + 2, 1) + len_s - 1;
conv_s = find(mse_s_dB(len_s:end) <= final_s + 2, 1) + len_s - 1;
if isempty(conv_u), conv_u = NaN; end
if isempty(conv_s), conv_s = NaN; end

% Batch least-squares (Wiener) floor of each feature set (last trial)
disp('Computing least-squares floor of each feature set ...');
n_ls  = min(20000, no_of_inputs);
Phi_u = zeros(n_ls, M_u);
Phi_s = zeros(n_ls, M_s);
buf   = zeros(1, N);
for i = 1:n_ls
    buf = [input(i), buf(1:end-1)];
    Au  = pi * L * buf(1:expand_taps);
    Phi_u(i, :) = [1, buf, reshape(sin(Au), 1, []), reshape(cos(Au), 1, [])];

    xp = max(buf, 0);
    xn = min(buf, 0);
    Ap = pi * L * xp(1:expand_taps);
    An = pi * L * xn(1:expand_taps);
    Phi_s(i, :) = [1, xp, xn, ...
                   reshape(sin(Ap), 1, []), reshape(cos(Ap) - 1, 1, []), ...
                   reshape(sin(An), 1, []), reshape(cos(An) - 1, 1, [])];
end
d_ls  = desired(1:n_ls).';
w_lsu = Phi_u \ d_ls;
w_lss = Phi_s \ d_ls;
ls_u  = 10*log10(mean((d_ls - Phi_u * w_lsu).^2));
ls_s  = 10*log10(mean((d_ls - Phi_s * w_lss).^2));

%% ---------------- Identified nonlinearity (last trial) -----------------
xg = linspace(-0.5, 0.5, 4001);
qg = 1.5*xg - 0.3*xg.^2;
rg = 0.5*ones(size(qg));
rg(qg > 0) = 4;
f_true = 2*((1 ./ (1 + exp(-rg.*qg))) - 0.5);

f_u = zeros(size(xg));
f_s = zeros(size(xg));
for t = 1:numel(xg)
    b  = [xg(t), zeros(1, N-1)];
    Au = pi * L * b(1:expand_taps);
    f_u(t) = w_u * [1, b, reshape(sin(Au), 1, []), reshape(cos(Au), 1, [])].';

    xp = max(b, 0);
    xn = min(b, 0);
    Ap = pi * L * xp(1:expand_taps);
    An = pi * L * xn(1:expand_taps);
    f_s(t) = w_s * [1, xp, xn, ...
                    reshape(sin(Ap), 1, []), reshape(cos(Ap) - 1, 1, []), ...
                    reshape(sin(An), 1, []), reshape(cos(An) - 1, 1, [])].';
end
fit_u_dB = 10*log10(mean((f_u - f_true).^2));
fit_s_dB = 10*log10(mean((f_s - f_true).^2));

%% ------------------------------- Figures -------------------------------
% 1) MSE learning curves
figure;
plot(mse_u_dB, 'LineWidth', 1.2); hold on;
plot(mse_s_dB, 'LineWidth', 1.2);
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('TFLN (no split)', 'TFLN (split x>0 / x\leq0)', ...
       sprintf('Noise floor (%.1f dB)', noise_floor_dB), 'Location', 'northeast');
title(sprintf('Asymmetric Sigmoid: MSE Learning Curves (Order %d)', fln_order));

% 2) Error attenuation curves
figure;
plot(atten_u_dB, 'LineWidth', 1.2); hold on;
plot(atten_s_dB, 'LineWidth', 1.2);
plot([1 no_of_inputs], max_atten_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend('TFLN (no split)', 'TFLN (split x>0 / x\leq0)', ...
       'Theoretical max', 'Location', 'southeast');
title(sprintf('Asymmetric Sigmoid: Error Attenuation Curves (Order %d)', fln_order));

% 3) Identified nonlinearity and modelling error
figure;
subplot(2,1,1);
plot(xg, f_true, 'k',  'LineWidth', 1.6); hold on;
plot(xg, f_u,    '--', 'LineWidth', 1.3);
plot(xg, f_s,    ':',  'LineWidth', 1.8);
xlabel('x'); ylabel('f(x)'); grid on;
legend('True asymmetric sigmoid', 'No split', 'Split', 'Location', 'northwest');
title('Identified Nonlinearity (Last Trial)');

subplot(2,1,2);
plot(xg, f_u - f_true, 'LineWidth', 1.2); hold on;
plot(xg, f_s - f_true, 'LineWidth', 1.2);
xlabel('x'); ylabel('f_{hat}(x) - f(x)'); grid on;
legend('No split', 'Split', 'Location', 'best');
title('Pointwise Modelling Error Across Input Range');

%% ---------------------------- Printed table ----------------------------
fprintf('\n=====================================================================\n');
fprintf('%-40s %13s %13s\n', 'Metric', 'No split', 'Split');
fprintf('---------------------------------------------------------------------\n');
fprintf('%-40s %13d %13d\n',     'Number of adaptive weights', M_u, M_s);
fprintf('%-40s %13.2f %13.2f\n', 'LMS MSE, last 1000 iterations (dB)', final_u, final_s);
fprintf('%-40s %13.2f %13.2f\n', 'Error attenuation, last 1000 iter (dB)', atten_u, atten_s);
fprintf('%-40s %13.2f %13.2f\n', 'Least-squares floor of basis (dB)', ls_u, ls_s);
fprintf('%-40s %13.0f %13.0f\n', 'Iterations to within 2 dB of final', conv_u, conv_s);
fprintf('%-40s %13.2f %13.2f\n', 'Nonlinearity fit error (dB)', fit_u_dB, fit_s_dB);
fprintf('%-40s %13.2f %13.2f\n', 'Noise floor (dB)', noise_floor_dB, noise_floor_dB);
fprintf('=====================================================================\n');
fprintf('MSE improvement from splitting: %.2f dB\n', final_u - final_s);