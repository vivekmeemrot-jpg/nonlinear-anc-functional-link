%% ========================================================================
%  Collaborative AEFLN (C-AEFLN)
%
%  The AEFLN expansion gE = [1, x, f] is split into two branches:
%    linear branch    : xL = [1, x(n), ..., x(n-N+1)],   yL  = wL  * xL'
%    nonlinear branch : f_i = e^{-a|x(n-k)|} sin/cos(b pi x(n-k))
%                       (AEFLN expansion, one shared scalar decay rate a)
%                                                         yNL = wNL * f'
%  Output:
%    y(n) = yL(n) + lambda(n) * yNL(n),   lambda = 1 / (1 + exp(-v))
%
%  Errors:
%    e   = d - (yL + lambda*yNL)   overall error, trains wL and v
%    eNL = d - (yL + yNL)          full AEFLN error, trains wNL and a
%
%  Scalar decay gradient:
%    g_a = d(yNL)/da = (-|x| .* f) * wNL'
%
%  Requires MATLAB R2016b+ and awgn (Communications Toolbox).
%% ========================================================================
clc; clear; close all;

%% --------------------------- Choose the case ----------------------------
%  1 : Case I  - time-varying nonlinearity (Parts A, B, C), LMS
%  2 : Case II - nonlinearity with memory, NLMS
%  3 : Linear FIR system, NLMS (shows lambda switching the branch off)
case_no = 2;

compare_with_aefln = true;      % also run standard AEFLN on the same data

%% ----------------------------- Parameters ------------------------------
no_of_trials = 10;
N      = 10;                % tap-delay length
a_init = 0;                 % initial scalar decay parameter

switch case_no
    case 1
        B        = 2;
        seg_len  = 1e5;
        n_total  = 3*seg_len;
        use_nlms = false;
        mu_w     = 0.01;
        mu_a     = 0.001;
        len_s    = 500;
    case 2
        B        = 1;
        n_total  = 5e5;
        use_nlms = true;
        mu_w     = 8e-4;
        mu_a     = 5e-4;
        len_s    = 200;
    case 3
        B        = 1;
        n_total  = 2e5;
        use_nlms = true;
        mu_w     = 0.05;
        mu_a     = 0.02;
        len_s    = 200;
    otherwise
        error('case_no must be 1, 2 or 3');
end

eta_w = 1e-3;               % NLMS weight regularisation
eta_a = 0.1;                % NLMS decay-update regularisation

% Collaborative mixing parameter
v_init = 0;                 % lambda = 0.5 at start
mu_v   = 0.5;               % step size of v
beta   = 0.9;               % forgetting factor for yNL power estimate
eps_r  = 1e-3;              % regularisation of yNL power
v_max  = 4;                 % |v| <= 4 -> lambda in [0.018, 0.982]

M_f = 2*B*N;                % nonlinear branch weights
M_L = N + 1;                % linear branch weights (bias + taps)
Bv  = (1:B)';

% Fixed impulse response for linear test system (Case 3)
rng(100);
h_lin = randn(1, N) .* exp(-0.5*(0:N-1));
h_lin = h_lin / norm(h_lin);

mse_c   = zeros(1, n_total);    % C-AEFLN
mse_s   = zeros(1, n_total);    % standard AEFLN
d2_acc  = zeros(1, n_total);    % desired signal power
lam_acc = zeros(1, n_total);    % mean lambda over trials
a_c_acc = zeros(1, n_total);    % mean scalar a (C-AEFLN)
a_s_acc = zeros(1, n_total);    % mean scalar a (standard AEFLN)

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_trials

    clc;
    fprintf('C-AEFLN  Case %d  Independent Trial No: %d of %d\n', ...
            case_no, itr, no_of_trials);
    rng(itr);

    %% Input and unknown system
    x = rand(1, n_total) - 0.5;

    switch case_no
        case 1
            p  = zeros(1, n_total);
            iA = 1:seg_len;
            iB = seg_len+1:2*seg_len;
            iC = 2*seg_len+1:3*seg_len;

            % Part A: Asymmetric sigmoid
            xa = x(iA);
            r0 = 1.5*xa - 0.3*xa.^2;
            th = 0.5*ones(size(r0));  th(r0 > 0) = 4;
            p(iA) = 2*(1 ./ (1 + exp(-th.*r0)) - 0.5);

            % Part B: Symmetric soft clipping
            vv = 0.1;
            xb = x(iB);  ab = abs(xb);
            pb = sign(xb);
            k1 = ab <= vv;
            k2 = ab > vv & ab <= 2*vv;
            pb(k1) = (2/(3*vv)) * xb(k1);
            pb(k2) = sign(xb(k2)) .* (3 - (2 - ab(k2)/vv).^2) / 3;
            p(iB) = pb;

            % Part C: Exponential-trigonometric plant
            xc = x(iC);
            p(iC) = exp(xc/2) .* (sin(pi*xc) + 0.3*sin(3*pi*xc) + 0.1*sin(5*pi*xc));

        case 2
            x4 = [zeros(1, 4), x(1:end-4)];
            p  = 0.6*sin(pi*x).^3 - 2 ./ (x.^3 + 2) - 0.1*cos(4*pi*x4) + 1.125;

        case 3
            p = filter(h_lin, 1, x);
    end

    d = awgn(p, 30, 'measured');                     % 30 dB SNR

    %% Initialisation - C-AEFLN
    wL  = zeros(1, M_L);            % linear branch weights
    wNL = zeros(1, M_f);            % nonlinear (AEFLN) branch weights
    a   = a_init;                   % single scalar decay parameter
    v   = v_init;                   % mixing parameter
    r   = 0;                        % power estimate of yNL

    %% Initialisation - standard AEFLN (reference)
    w_s = zeros(1, M_L + M_f);
    a_s = a_init;

    %% Buffers and storage
    buf   = zeros(1, N);
    M2    = zeros(2*B, N);
    e2_c  = zeros(1, n_total);
    e2_s  = zeros(1, n_total);
    lam_h = zeros(1, n_total);
    ac_h  = zeros(1, n_total);
    as_h  = zeros(1, n_total);

    for i = 1:n_total

        %% Tap-delay line
        buf = [x(i), buf(1:end-1)];

        %% Common trigonometric features
        Arg = pi * Bv * buf;
        M2(1:2:end, :) = sin(Arg);
        M2(2:2:end, :) = cos(Arg);
        trig   = reshape(M2.', 1, []);
        absrep = repmat(abs(buf), 1, 2*B);
        xL     = [1, buf];

        %% ========================= C-AEFLN ============================
        f      = exp(-a * absrep) .* trig;   % single scalar decay a
        lambda = 1 / (1 + exp(-v));

        yL  = wL  * xL.';
        yNL = wNL * f.';

        e   = d(i) - (yL + lambda*yNL);      % overall error
        eNL = d(i) - (yL + yNL);             % full AEFLN error

        g_a = (-absrep .* f) * wNL.';        % scalar d(yNL)/da (old weights)

        if use_nlms
            wL  = wL  + mu_w * e   * xL / (xL*xL.' + eta_w);
            wNL = wNL + mu_w * eNL * f  / (f*f.'   + eta_w);
            a   = a   + (mu_a * eNL * g_a) / (g_a^2 + eta_a);
        else
            wL  = wL  + mu_w * e   * xL;
            wNL = wNL + mu_w * eNL * f;
            a   = a   + mu_a * eNL * g_a;
        end

        % Mixing parameter update
        r = beta*r + (1 - beta)*yNL^2;
        v = v + (mu_v/(r + eps_r)) * e * yNL * lambda*(1 - lambda);
        v = min(max(v, -v_max), v_max);

        e2_c(i)  = e^2;
        lam_h(i) = lambda;
        ac_h(i)  = a;

        %% ================ Standard AEFLN (reference) ==================
        if compare_with_aefln
            fs   = exp(-a_s * absrep) .* trig;
            gE   = [xL, fs];
            es   = d(i) - w_s * gE.';
            g_as = (-absrep .* fs) * w_s(M_L+1:end).';

            if use_nlms
                w_s = w_s + mu_w * es * gE / (gE*gE.' + eta_w);
                a_s = a_s + (mu_a * es * g_as) / (g_as^2 + eta_a);
            else
                w_s = w_s + mu_w * es * gE;
                a_s = a_s + mu_a * es * g_as;
            end
            e2_s(i) = es^2;
            as_h(i) = a_s;
        end
    end

    mse_c   = mse_c   + e2_c  / no_of_trials;
    mse_s   = mse_s   + e2_s  / no_of_trials;
    d2_acc  = d2_acc  + (d.^2) / no_of_trials;
    lam_acc = lam_acc + lam_h / no_of_trials;
    a_c_acc = a_c_acc + ac_h  / no_of_trials;
    a_s_acc = a_s_acc + as_h  / no_of_trials;
end

%% ------------------------------ Smoothing ------------------------------
disp('Please Wait! Smoothing Operation is Going On...');
h = ones(1, len_s)/len_s;
mse_c_s = filter(h, 1, mse_c);
mse_s_s = filter(h, 1, mse_s);
d2_s    = filter(h, 1, d2_acc);

curve_c = 10*log10(max(mse_c_s, eps));
curve_s = 10*log10(max(mse_s_s, eps));
atten_c = 10*log10(max(d2_s, eps) ./ max(mse_c_s, eps));
atten_s = 10*log10(max(d2_s, eps) ./ max(mse_s_s, eps));

noise_floor_dB = 10*log10(mean(p.^2)/1000);
max_atten_dB   = 10*log10(mean(d2_acc) / (mean(p.^2)/1000));

%% ------------------------------- Figures -------------------------------
% 1) MSE learning curves
figure;
plot(curve_c, 'r', 'LineWidth', 1.2); hold on;
leg = {'Collaborative AEFLN'};
if compare_with_aefln
    plot(curve_s, 'b', 'LineWidth', 1.2);
    leg{end+1} = 'AEFLN';
end
plot([1 n_total], noise_floor_dB*[1 1], 'k--');
leg{end+1} = 'Noise floor';
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend(leg, 'Location', 'northeast');
title(sprintf('C-AEFLN Case %d: MSE Learning Curves (%d trials)', case_no, no_of_trials));

% 2) Error attenuation curves
figure;
plot(atten_c, 'r', 'LineWidth', 1.2); hold on;
leg_a = {'Collaborative AEFLN'};
if compare_with_aefln
    plot(atten_s, 'b', 'LineWidth', 1.2);
    leg_a{end+1} = 'AEFLN';
end
plot([1 n_total], max_atten_dB*[1 1], 'k--');
leg_a{end+1} = 'Theoretical max';
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend(leg_a, 'Location', 'southeast');
title(sprintf('C-AEFLN Case %d: Error Attenuation Curves', case_no));

% 3) Mixing factor lambda
figure;
plot(lam_acc, 'LineWidth', 1.2); grid on; ylim([0 1]);
xlabel('Iterations'); ylabel('\lambda(n)');
title('Mixing factor \lambda (mean over trials): 1 = nonlinear branch on, 0 = off');

% 4) Scalar decay parameter a(n)
figure;
plot(a_c_acc, 'r', 'LineWidth', 1.2); hold on;
leg_d = {'Collaborative AEFLN'};
if compare_with_aefln
    plot(a_s_acc, 'b', 'LineWidth', 1.2);
    leg_d{end+1} = 'AEFLN';
end
xlabel('Iterations'); ylabel('a(n)'); grid on;
legend(leg_d, 'Location', 'best');
title('Scalar decay parameter a(n) (mean over trials)');

%% ---------------------------- Final results ----------------------------
fprintf('\nCase %d: average MSE of the last 1000 iterations\n', case_no);
if case_no == 1
    ends = [seg_len, 2*seg_len, 3*seg_len];
    fprintf('%-22s %9s %9s %9s\n', 'Filter', 'Part A', 'Part B', 'Part C');
    vc = arrayfun(@(t) 10*log10(mean(mse_c(t-999:t))), ends);
    fprintf('%-22s %9.2f %9.2f %9.2f\n', 'Collaborative AEFLN', vc);
    if compare_with_aefln
        vs = arrayfun(@(t) 10*log10(mean(mse_s(t-999:t))), ends);
        fprintf('%-22s %9.2f %9.2f %9.2f\n', 'AEFLN', vs);
    end
    fprintf('lambda at end of parts: %.2f  %.2f  %.2f\n', lam_acc(ends));
else
    fprintf('%-22s %9.2f dB  (Attenuation: %.2f dB)\n', 'Collaborative AEFLN', ...
            10*log10(mean(mse_c(end-999:end))), ...
            10*log10(mean(d2_acc(end-999:end)) / mean(mse_c(end-999:end))));
    if compare_with_aefln
        fprintf('%-22s %9.2f dB  (Attenuation: %.2f dB)\n', 'AEFLN', ...
                10*log10(mean(mse_s(end-999:end))), ...
                10*log10(mean(d2_acc(end-999:end)) / mean(mse_s(end-999:end))));
    end
    fprintf('Final lambda (mean over trials) = %.3f\n', lam_acc(end));
end
fprintf('Final scalar a (C-AEFLN) = %.3f | Noise floor = %.2f dB\n', a_c_acc(end), noise_floor_dB);
fprintf('C-AEFLN: %d weights + 1 decay rate + 1 mixing parameter\n', M_L + M_f);