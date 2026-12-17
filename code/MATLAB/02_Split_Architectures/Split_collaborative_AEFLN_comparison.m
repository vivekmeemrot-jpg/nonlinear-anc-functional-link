%% ========================================================================
%  Collaborative AEFLN (C-AEFLN) vs. Split Collaborative AEFLN (Split C-AEFLN)
%
%  C-AEFLN:
%    Linear branch    : xL = [1, x(n), ..., x(n-N+1)]
%    Nonlinear branch : f  = exp(-a*|x|) .* [sin(b*pi*x), cos(b*pi*x)]
%    Output           : y  = yL + lambda * yNL
%
%  Split C-AEFLN (x+ = max(x,0), x- = min(x,0)):
%    Linear branch    : xL = [1, x(n), ..., x(n-N+1)]
%    Positive branch  : fp = exp(-ap*x+) .* [sin(b*pi*x+), cos(b*pi*x+) - 1]
%    Negative branch  : fn = exp( an*x-) .* [sin(b*pi*x-), cos(b*pi*x-) - 1]
%    Output           : y  = yL + lambda * (yNLp + yNLn)
%
%  Requires MATLAB R2016b+ and awgn (Communications Toolbox).
%% ========================================================================
clc; clear; close all;

%% --------------------------- Choose the case ----------------------------
%  1 : Case I  - time-varying nonlinearity (Parts A, B, C), LMS
%  2 : Case II - nonlinearity with memory, NLMS
%  3 : Linear FIR system, NLMS (shows lambda switching nonlinear branch off)
case_no = 1;

%% ----------------------------- Parameters ------------------------------
no_of_trials = 10;
N      = 10;                % tap-delay length
a_init = 0;                 % initial scalar decay parameter(s)

switch case_no
    case 1
        B        = 2;
        seg_len  = 1e5;
        n_total  = 3*seg_len;
        use_nlms = false;
        mu_w     = 0.01;
        mu_a     = 0.01;
        len_s    = 500;
    case 2
        B        = 1;
        n_total  = 5e5;
        use_nlms = true;
        mu_w     = 8e-4;
        mu_a     = 5e-3;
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

% Collaborative mixing parameter settings
v_init = 0;                 % lambda = 0.5 at start
mu_v   = 0.5;               % step size of v
beta   = 0.9;               % forgetting factor for yNL power estimate
eps_r  = 1e-3;              % power regularisation
v_max  = 4;                 % |v| <= 4 -> lambda in [0.018, 0.982]

M_f = 2*B*N;                % nonlinear weights per branch
M_L = N + 1;                % linear branch weights (bias + taps)
Bv  = (1:B)';

% Fixed impulse response for linear test system (Case 3)
rng(100);
h_lin = randn(1, N) .* exp(-0.5*(0:N-1));
h_lin = h_lin / norm(h_lin);

mse_u    = zeros(1, n_total);   % Unsplit C-AEFLN
mse_s    = zeros(1, n_total);   % Split C-AEFLN
d2_acc   = zeros(1, n_total);   % Desired signal power
lam_u_ac = zeros(1, n_total);   % Mean lambda (C-AEFLN)
lam_s_ac = zeros(1, n_total);   % Mean lambda (Split C-AEFLN)
a_u_acc  = zeros(1, n_total);   % Mean scalar a (C-AEFLN)
ap_acc   = zeros(1, n_total);   % Mean scalar a_p (Split C-AEFLN, x > 0)
an_acc   = zeros(1, n_total);   % Mean scalar a_n (Split C-AEFLN, x <= 0)
p_pow    = 0;

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_trials

    clc;
    fprintf('C-AEFLN vs Split C-AEFLN | Case %d | Trial %d of %d\n', ...
            case_no, itr, no_of_trials);
    rng(itr);

    %% Common input and unknown system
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

    d     = awgn(p, 30, 'measured');
    p_pow = p_pow + mean(p.^2) / no_of_trials;

    %% Initialisation - Unsplit C-AEFLN
    wL_u  = zeros(1, M_L);
    wNL_u = zeros(1, M_f);
    a_u   = a_init;
    v_u   = v_init;
    r_u   = 0;

    %% Initialisation - Split C-AEFLN
    wL_s = zeros(1, M_L);
    wNLp = zeros(1, M_f);
    wNLn = zeros(1, M_f);
    ap   = a_init;
    an   = a_init;
    v_s  = v_init;
    r_s  = 0;

    %% Buffers and per-trial storage
    buf   = zeros(1, N);
    M2    = zeros(2*B, N);
    M2p   = zeros(2*B, N);
    M2n   = zeros(2*B, N);

    e2_u  = zeros(1, n_total);
    e2_s  = zeros(1, n_total);
    lu_h  = zeros(1, n_total);
    ls_h  = zeros(1, n_total);
    au_h  = zeros(1, n_total);
    ap_h  = zeros(1, n_total);
    an_h  = zeros(1, n_total);

    for i = 1:n_total

        %% Tap-delay line
        buf = [x(i), buf(1:end-1)];
        xL  = [1, buf];

        %% ===================== 1) Unsplit C-AEFLN =======================
        Arg = pi * Bv * buf;
        M2(1:2:end, :) = sin(Arg);
        M2(2:2:end, :) = cos(Arg);
        trig   = reshape(M2.', 1, []);
        absrep = repmat(abs(buf), 1, 2*B);

        f_u   = exp(-a_u * absrep) .* trig;
        lam_u = 1 / (1 + exp(-v_u));

        yL_u  = wL_u  * xL.';
        yNL_u = wNL_u * f_u.';

        e_u   = d(i) - (yL_u + lam_u * yNL_u);
        eNL_u = d(i) - (yL_u + yNL_u);

        g_au  = (-absrep .* f_u) * wNL_u.';

        if use_nlms
            wL_u  = wL_u  + mu_w * e_u   * xL  / (xL*xL.'   + eta_w);
            wNL_u = wNL_u + mu_w * eNL_u * f_u / (f_u*f_u.' + eta_w);
            a_u   = max(a_u + (mu_a * eNL_u * g_au) / (g_au^2 + eta_a), 0);
        else
            wL_u  = wL_u  + mu_w * e_u   * xL;
            wNL_u = wNL_u + mu_w * eNL_u * f_u;
            a_u   = max(a_u + mu_a * eNL_u * g_au, 0);
        end

        r_u = beta*r_u + (1 - beta)*yNL_u^2;
        v_u = v_u + (mu_v/(r_u + eps_r)) * e_u * yNL_u * lam_u*(1 - lam_u);
        v_u = min(max(v_u, -v_max), v_max);

        e2_u(i) = e_u^2;
        lu_h(i) = lam_u;
        au_h(i) = a_u;

        %% ====================== 2) Split C-AEFLN ========================
        xp = max(buf, 0);
        xn = min(buf, 0);

        Ap = pi * Bv * xp;
        M2p(1:2:end, :) = sin(Ap);
        M2p(2:2:end, :) = cos(Ap) - 1;       % zero when x <= 0
        trig_p = reshape(M2p.', 1, []);
        xprep  = repmat(xp, 1, 2*B);

        An = pi * Bv * xn;
        M2n(1:2:end, :) = sin(An);
        M2n(2:2:end, :) = cos(An) - 1;       % zero when x >= 0
        trig_n = reshape(M2n.', 1, []);
        xnrep  = repmat(xn, 1, 2*B);

        fp    = exp(-ap * xprep) .* trig_p;
        fn    = exp( an * xnrep) .* trig_n;  % exp(-an * |x-|)
        lam_s = 1 / (1 + exp(-v_s));

        yL_s  = wL_s * xL.';
        yNL_s = wNLp * fp.' + wNLn * fn.';

        e_s   = d(i) - (yL_s + lam_s * yNL_s);
        eNL_s = d(i) - (yL_s + yNL_s);

        g_ap  = (-xprep .* fp) * wNLp.';     % d(yNLp)/d(ap)
        g_an  = ( xnrep .* fn) * wNLn.';     % d(yNLn)/d(an)

        if use_nlms
            wL_s = wL_s + mu_w * e_s   * xL / (xL*xL.' + eta_w);
            wNLp = wNLp + mu_w * eNL_s * fp / (fp*fp.' + eta_w);
            wNLn = wNLn + mu_w * eNL_s * fn / (fn*fn.' + eta_w);
            ap   = max(ap + (mu_a * eNL_s * g_ap) / (g_ap^2 + eta_a), 0);
            an   = max(an + (mu_a * eNL_s * g_an) / (g_an^2 + eta_a), 0);
        else
            wL_s = wL_s + mu_w * e_s   * xL;
            wNLp = wNLp + mu_w * eNL_s * fp;
            wNLn = wNLn + mu_w * eNL_s * fn;
            ap   = max(ap + mu_a * eNL_s * g_ap, 0);
            an   = max(an + mu_a * eNL_s * g_an, 0);
        end

        r_s = beta*r_s + (1 - beta)*yNL_s^2;
        v_s = v_s + (mu_v/(r_s + eps_r)) * e_s * yNL_s * lam_s*(1 - lam_s);
        v_s = min(max(v_s, -v_max), v_max);

        e2_s(i) = e_s^2;
        ls_h(i) = lam_s;
        ap_h(i) = ap;
        an_h(i) = an;
    end

    mse_u    = mse_u    + e2_u   / no_of_trials;
    mse_s    = mse_s    + e2_s   / no_of_trials;
    d2_acc   = d2_acc   + (d.^2) / no_of_trials;
    lam_u_ac = lam_u_ac + lu_h   / no_of_trials;
    lam_s_ac = lam_s_ac + ls_h   / no_of_trials;
    a_u_acc  = a_u_acc  + au_h   / no_of_trials;
    ap_acc   = ap_acc   + ap_h   / no_of_trials;
    an_acc   = an_acc   + an_h   / no_of_trials;
end

%% ------------------------------ Smoothing ------------------------------
disp('Smoothing curves...');
h = ones(1, len_s) / len_s;
mse_u_s = filter(h, 1, mse_u);
mse_s_s = filter(h, 1, mse_s);
d2_s    = filter(h, 1, d2_acc);

curve_u = 10*log10(max(mse_u_s, eps));
curve_s = 10*log10(max(mse_s_s, eps));
atten_u = 10*log10(max(d2_s, eps) ./ max(mse_u_s, eps));
atten_s = 10*log10(max(d2_s, eps) ./ max(mse_s_s, eps));

noise_floor_dB = 10*log10(p_pow / 1000);
max_atten_dB   = 10*log10(mean(d2_acc) / (p_pow / 1000));

%% ------------------------------- Figures -------------------------------
% 1) MSE learning curves
figure;
plot(curve_u, 'b', 'LineWidth', 1.2); hold on;
plot(curve_s, 'r', 'LineWidth', 1.2);
plot([1 n_total], noise_floor_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('C-AEFLN (no split)', 'Split C-AEFLN (x>0 / x\leq0)', ...
       'Noise floor', 'Location', 'northeast');
title(sprintf('Case %d: MSE Learning Curves (%d trials)', case_no, no_of_trials));

% 2) Error attenuation curves
figure;
plot(atten_u, 'b', 'LineWidth', 1.2); hold on;
plot(atten_s, 'r', 'LineWidth', 1.2);
plot([1 n_total], max_atten_dB*[1 1], 'k--', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Error Attenuation (dB)'); grid on;
legend('C-AEFLN (no split)', 'Split C-AEFLN (x>0 / x\leq0)', ...
       'Theoretical max', 'Location', 'southeast');
title(sprintf('Case %d: Error Attenuation Curves', case_no));

% 3) Mixing factor lambda
figure;
plot(lam_u_ac, 'b', 'LineWidth', 1.2); hold on;
plot(lam_s_ac, 'r', 'LineWidth', 1.2);
ylim([0 1]); grid on;
xlabel('Iterations'); ylabel('\lambda(n)');
legend('C-AEFLN', 'Split C-AEFLN', 'Location', 'best');
title('Mixing Factor \lambda(n) (Mean Over Trials)');

% 4) Scalar decay parameters
figure;
plot(a_u_acc, 'k', 'LineWidth', 1.2); hold on;
plot(ap_acc,  'r', 'LineWidth', 1.2);
plot(an_acc,  'b', 'LineWidth', 1.2);
grid on;
xlabel('Iterations'); ylabel('Decay factor');
legend('a (C-AEFLN)', 'a_p (Split, x>0)', 'a_n (Split, x\leq0)', 'Location', 'best');
title('Adaptation of Scalar Exponential Factors (Mean Over Trials)');

%% ---------------------------- Printed table ----------------------------
fprintf('\n=====================================================================\n');
fprintf('Case %d: Steady-State Performance (Last 1000 Iterations)\n', case_no);
fprintf('=====================================================================\n');
if case_no == 1
    ends = [seg_len, 2*seg_len, 3*seg_len];
    vu   = arrayfun(@(t) 10*log10(mean(mse_u(t-999:t))), ends);
    vs   = arrayfun(@(t) 10*log10(mean(mse_s(t-999:t))), ends);
    au   = arrayfun(@(t) 10*log10(mean(d2_acc(t-999:t))/mean(mse_u(t-999:t))), ends);
    as   = arrayfun(@(t) 10*log10(mean(d2_acc(t-999:t))/mean(mse_s(t-999:t))), ends);

    fprintf('%-26s %10s %10s %10s\n', 'Metric / Filter', 'Part A', 'Part B', 'Part C');
    fprintf('---------------------------------------------------------------------\n');
    fprintf('%-26s %10.2f %10.2f %10.2f\n', 'C-AEFLN MSE (dB)',       vu);
    fprintf('%-26s %10.2f %10.2f %10.2f\n', 'Split C-AEFLN MSE (dB)', vs);
    fprintf('%-26s %10.2f %10.2f %10.2f\n', 'Split Gain (dB)',        vu - vs);
    fprintf('%-26s %10.2f %10.2f %10.2f\n', 'C-AEFLN Atten (dB)',     au);
    fprintf('%-26s %10.2f %10.2f %10.2f\n', 'Split C-AEFLN Atten (dB)', as);
    fprintf('%-26s %10.3f %10.3f %10.3f\n', 'C-AEFLN lambda',         lam_u_ac(ends));
    fprintf('%-26s %10.3f %10.3f %10.3f\n', 'Split C-AEFLN lambda',   lam_s_ac(ends));
else
    fin_u = 10*log10(mean(mse_u(end-999:end)));
    fin_s = 10*log10(mean(mse_s(end-999:end)));
    att_u = 10*log10(mean(d2_acc(end-999:end)) / mean(mse_u(end-999:end)));
    att_s = 10*log10(mean(d2_acc(end-999:end)) / mean(mse_s(end-999:end)));

    fprintf('%-34s %14s %14s\n', 'Metric', 'C-AEFLN', 'Split C-AEFLN');
    fprintf('---------------------------------------------------------------------\n');
    fprintf('%-34s %14.2f %14.2f\n', 'Final MSE (dB)',        fin_u, fin_s);
    fprintf('%-34s %14.2f %14.2f\n', 'Error Attenuation (dB)', att_u, att_s);
    fprintf('%-34s %14.3f %14.3f\n', 'Final lambda',          lam_u_ac(end), lam_s_ac(end));
    fprintf('MSE improvement from splitting: %.2f dB\n', fin_u - fin_s);
end
fprintf('---------------------------------------------------------------------\n');
fprintf('Final decay rates: a = %.3f | a_p = %.3f | a_n = %.3f\n', ...
        a_u_acc(end), ap_acc(end), an_acc(end));
fprintf('Parameters: C-AEFLN = %d w + 1 a + 1 v | Split C-AEFLN = %d w + 2 a + 1 v\n', ...
        M_L + M_f, M_L + 2*M_f);
fprintf('Average noise floor = %.2f dB\n', noise_floor_dB);
fprintf('=====================================================================\n');