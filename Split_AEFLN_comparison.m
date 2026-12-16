
%  AEFLN WITHOUT split  vs  AEFLN WITH split (x>0 / x<0)
clc; clear; close all;

%% ----------------------------- Parameters ------------------------------
no_of_independent_trials = 10;
no_of_inputs = 100000;     % the paper uses 6e6; raise it if you have time
N            = 10;      % input buffer length
AEFLN_order  = 2;       % harmonics per tap
mu_weight    = 0.01;
mu_a         = 0.05;
a_init       = 10;
L            = (1:AEFLN_order)';

err_u = zeros(no_of_independent_trials, no_of_inputs, 'single');  % unsplit
err_s = zeros(no_of_independent_trials, no_of_inputs, 'single');  % split

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_independent_trials

    clc;
    fprintf('Independent Trial No: %d of %d\n', itr, no_of_independent_trials);
    rng(itr);                                   % reproducible trials

    % Common input, noise and plant output for both filters
    input = rand(1, no_of_inputs) - 0.5;        % uniform in [-0.5, 0.5]
    noise = awgn(input, 30) - input;            % 30 dB noise floor
    q   = 1.5*input - 0.3*input.^2;
    rho = 0.5*ones(size(q));
    rho(q > 0) = 4;
    desired = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5) + noise;

    disp('  Running AEFLN without split ...');
    U = run_aefln(input, desired, N, L, mu_weight, mu_a, a_init, false);

    disp('  Running AEFLN with split ...');
    S = run_aefln(input, desired, N, L, mu_weight, mu_a, a_init, true);

    err_u(itr, :) = single(U.e.^2);
    err_s(itr, :) = single(S.e.^2);
end

%% ------------------------------ Smoothing ------------------------------
%  Averaging over trials then smoothing = smoothing then averaging
%  (the filter is linear), and it needs far less memory.
disp('Please Wait! Smoothing Operation is Going On...');
len_s = 200;
h = ones(1, len_s) / len_s;
mse_u = filter(h, 1, double(mean(err_u, 1)));
mse_s = filter(h, 1, double(mean(err_s, 1)));
mse_u_dB = 10*log10(mse_u);
mse_s_dB = 10*log10(mse_s);

% Theoretical noise floor: input power / 10^(30/10), input power = 1/12
noise_floor_dB = 10*log10((1/12) / 1000);

%% --------------------------- Summary numbers ---------------------------
final_u = 10*log10(mean(mean(double(err_u(:, end-999:end)))));
final_s = 10*log10(mean(mean(double(err_s(:, end-999:end)))));

% Convergence: first iteration (after the smoothing window) where the
% smoothed curve comes within 2 dB of its own final value
conv_u = find(mse_u_dB(len_s:end) <= final_u + 2, 1) + len_s - 1;
conv_s = find(mse_s_dB(len_s:end) <= final_s + 2, 1) + len_s - 1;
if isempty(conv_u), conv_u = NaN; end
if isempty(conv_s), conv_s = NaN; end

%% ---------------- Identified nonlinearity (last trial) -----------------
xg = linspace(-0.5, 0.5, 1001);
qg = 1.5*xg - 0.3*xg.^2;
rg = 0.5*ones(size(qg));  rg(qg > 0) = 4;
f_true = 2*((1 ./ (1 + exp(-rg.*qg))) - 0.5);

f_u = zeros(size(xg));
f_s = zeros(size(xg));
for t = 1:numel(xg)
    b = [xg(t), zeros(1, N-1)];     % current sample only (plant is memoryless)
    f_u(t) = U.w * aefln_features(b, U.a1, U.a2, L, false).';
    f_s(t) = S.w * aefln_features(b, S.a1, S.a2, L, true ).';
end
fit_u_dB = 10*log10(mean((f_u - f_true).^2));
fit_s_dB = 10*log10(mean((f_s - f_true).^2));

%% ------------------------------- Figures -------------------------------
% 1) Learning curves
figure;
plot(mse_u_dB, 'LineWidth', 1.2); hold on;
plot(mse_s_dB, 'LineWidth', 1.2);
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('AEFLN (no split)', 'AEFLN (split x>0 / x<0)', 'Noise floor', ...
       'Location', 'northeast');
title('Learning curves: AEFLN without vs with split');

% 2) Identified nonlinearity and its error
figure;
subplot(2,1,1);
plot(xg, f_true, 'k', 'LineWidth', 1.8); hold on;
plot(xg, f_u, '--', 'LineWidth', 1.3);
plot(xg, f_s, ':',  'LineWidth', 1.8);
xlabel('x'); ylabel('f(x)'); grid on;
legend('True plant', 'No split', 'Split', 'Location', 'northwest');
title('Identified nonlinearity (last trial)');
subplot(2,1,2);
plot(xg, f_u - f_true, 'LineWidth', 1.3); hold on;
plot(xg, f_s - f_true, 'LineWidth', 1.3);
xlabel('x'); ylabel('f_{hat}(x) - f(x)'); grid on;
legend('No split', 'Split', 'Location', 'best');
title('Modelling error across the input range (note the region near x = 0)');

% 3) Exponential factors
figure;
plot(U.a1_hist, 'LineWidth', 1.2); hold on;
plot(S.a1_hist, 'LineWidth', 1.2);
plot(S.a2_hist, 'LineWidth', 1.2);
xlabel('Iterations'); ylabel('Exponential factor'); grid on;
legend('a (no split)', 'a_p (split, x>0)', 'a_n (split, x<0)', 'Location', 'best');
title('Adaptation of exponential factors (last trial)');

%% ---------------------------- Printed table ----------------------------
fprintf('\n=====================================================================\n');
fprintf('%-38s %14s %14s\n', 'Metric', 'No split', 'Split');
fprintf('---------------------------------------------------------------------\n');
fprintf('%-38s %14d %14d\n',   'Number of adaptive weights', numel(U.w), numel(S.w));
fprintf('%-38s %14.2f %14.2f\n', 'MSE, last 1000 iterations (dB)', final_u, final_s);
fprintf('%-38s %14.0f %14.0f\n', 'Iterations to within 2 dB of final', conv_u, conv_s);
fprintf('%-38s %14.2f %14.2f\n', 'Nonlinearity fit error (dB)', fit_u_dB, fit_s_dB);
fprintf('%-38s %14.3f %14s\n',   'Final a (no split)', U.a1, '-');
fprintf('%-38s %14s %14.3f\n',   'Final a_p (split, x>0)', '-', S.a1);
fprintf('%-38s %14s %14.3f\n',   'Final a_n (split, x<0)', '-', S.a2);
fprintf('%-38s %14.2f %14.2f\n', 'Noise floor (dB)', noise_floor_dB, noise_floor_dB);
fprintf('=====================================================================\n');
fprintf('MSE improvement from splitting: %.2f dB\n', final_u - final_s);


%% ========================================================================
%  Local functions
%% ========================================================================
function out = run_aefln(input, desired, N, L, mu_w, mu_a, a_init, use_split)
% Runs one AEFLN (split or unsplit) over the whole input sequence.
% a1 = a (unsplit) or a_p (split);  a2 = a_n (split only).
    n   = numel(input);
    buf = zeros(1, N);
    w   = zeros(1, numel(aefln_features(buf, a_init, a_init, L, use_split)));
    a1  = a_init;
    a2  = a_init;
    e        = zeros(1, n);
    a1_hist  = zeros(1, n);
    a2_hist  = zeros(1, n);

    for i = 1:n
        buf = [input(i), buf(1:end-1)];
        [phi, g1, g2] = aefln_features(buf, a1, a2, L, use_split);

        e(i) = desired(i) - w * phi.';

        % exponential-factor updates (eq. 16 of the paper), old weights
        a1_new = a1 + mu_a * e(i) * (g1 * w.');
        a2_new = a2 + mu_a * e(i) * (g2 * w.');

        % weight update
        w = w + mu_w * e(i) * phi;

        % keep envelopes decaying (applied to both filters for fairness)
        a1 = max(a1_new, 0);
        a2 = max(a2_new, 0);

        a1_hist(i) = a1;
        a2_hist(i) = a2;
    end

    out.e = e;   out.w = w;
    out.a1 = a1; out.a2 = a2;
    out.a1_hist = a1_hist;
    out.a2_hist = a2_hist;
end

function [phi, g1, g2] = aefln_features(buf, a1, a2, L, use_split)
% Builds the FLN input vector phi and the full-length derivative vectors
% g1 = d(phi)/d(a1) and g2 = d(phi)/d(a2), so that d(y)/d(a) = g * w'.
    N = numel(buf);

    if ~use_split
        %% ------------------- Original AEFLN -------------------
        ax = abs(buf);
        E  = exp(-a1 * ax);                 % 1 x N
        S  = E .* sin(pi * L * buf);        % P x N
        C  = E .* cos(pi * L * buf);        % P x N
        phi = [1, buf, S(:).', C(:).'];

        g1 = [zeros(1, 1+N), reshape(-ax .* S, 1, []), reshape(-ax .* C, 1, [])];
        g2 = zeros(1, numel(phi));          % no second factor
    else
        %% ------------------- Split AEFLN ----------------------
        xp = max(buf, 0);                   % >= 0
        xn = min(buf, 0);                   % <= 0

        Ep = exp(-a1 * xp);
        Sp = Ep .* sin(pi * L * xp);
        Cp = Ep .* (cos(pi * L * xp) - 1);  % zero at x = 0

        En = exp(a2 * xn);                  % = exp(-a_n |x-|)
        Sn = En .* sin(pi * L * xn);
        Cn = En .* (cos(pi * L * xn) - 1);

        fp = [Sp(:).', Cp(:).'];
        fn = [Sn(:).', Cn(:).'];
        phi = [1, xp, xn, fp, fn];

        Mb = numel(fp);
        g1 = [zeros(1, 1+2*N), reshape(-xp .* Sp, 1, []), ...
              reshape(-xp .* Cp, 1, []), zeros(1, Mb)];
        g2 = [zeros(1, 1+2*N+Mb), reshape(xn .* Sn, 1, []), ...
              reshape(xn .* Cn, 1, [])];
    end
end
