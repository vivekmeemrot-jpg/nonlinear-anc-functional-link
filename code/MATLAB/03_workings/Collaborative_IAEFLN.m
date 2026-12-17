%% ========================================================================
%  Collaborative IAEFLN (C-IAEFLN)
%
%  The IAEFLN expansion gI = [1, x, f] is split into two branches:
%    linear branch    : xL = [1, x(n), ..., x(n-N+1)],   yL  = wL  * xL'
%    nonlinear branch : f_i = e^{-a_i|x(n-k)|} sin/cos(b pi x(n-k))
%                       (IAEFLN expansion, one decay rate a_i per term)
%                                                         yNL = wNL * f'
%  Output:
%    y(n) = yL(n) + lambda(n) * yNL(n),   lambda = 1/(1 + exp(-v))
%  lambda -> 1 : nonlinear branch helps, full IAEFLN is used
%  lambda -> 0 : nonlinear branch only adds noise, filter acts linear
%
%  Errors:
%    e   = d - (yL + lambda*yNL)   overall error, trains wL and v
%    eNL = d - (yL + yNL)          error of the full IAEFLN, trains wNL and a
%  (the nonlinear branch keeps learning even while lambda is small)
%
%  Updates
%    Case I  (LMS, eqs. 6, 10):  wL += mu_w e xL,  wNL += mu_w eNL f,
%                                a  += mu_a eNL rho
%    Case II (NLMS, eqs. 13, 14, each branch normalised by its own energy):
%                                wL  += mu_w e   xL / (xL xL' + eta_w)
%                                wNL += mu_w eNL f  / (f f'   + eta_w)
%                                a   += (mu_a eNL rho) ./ (rho.^2 + eta_a)
%    rho = -|x| .* f .* wNL
%    mixing parameter (all cases):
%       v += mu_v / (r + eps_r) * e * yNL * lambda*(1-lambda),  |v| <= v_max
%       r  = beta*r + (1-beta)*yNL^2
%
%  Requires MATLAB R2016b+ and awgn (Communications Toolbox).
%% ========================================================================
clc; clear; close all;

%% --------------------------- Choose the case ----------------------------
%  1 : Case I  - time-varying nonlinearity (eqs. 26-28), LMS
%  2 : Case II - nonlinearity with memory (eq. 29), NLMS
%  3 : linear FIR system, NLMS (shows lambda switching the branch off)
case_no = 2;

compare_with_iaefln = true;     % also run the standard IAEFLN on same data

%% ----------------------------- Parameters ------------------------------
no_of_trials = 10;
N      = 10;                % tap-delay length
a_init = 0;                 % initial decay parameters

switch case_no
    case 1
        B        = 2;
        seg_len  = 1e5;     % paper: 6e6 per part
        n_total  = 3*seg_len;
        use_nlms = false;
        mu_w     = 0.01;    % paper, Case I
        mu_a     = 0.001;   % paper, Case I
        len_s    = 500;
    case 2
        B        = 1;
        n_total  = 5e5;
        use_nlms = true;
        mu_w     = 8e-4;    % paper, Case II
        mu_a     = 5e-4;    % paper, Case II (about 0.02 converges faster)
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

eta_w = 1e-3;               % NLMS regularisation
eta_a = 0.1;                % regularisation of the normalised a update

% Collaborative (mixing) parameter
v_init = 0;                 % lambda = 0.5 at the start
mu_v   = 0.5;               % step size of v
beta   = 0.9;               % forgetting factor for the power of yNL
eps_r  = 1e-3;              % regularisation of that power
v_max  = 4;                 % |v| <= 4 -> lambda in [0.018, 0.982], so
                            % lambda never saturates and can always move back

M_f = 2*B*N;                % decay parameters a_i
M_L = N + 1;                % linear branch weights (bias + taps)
Bv  = (1:B)';

% Fixed impulse response for the linear test system (Case 3)
rng(100);
h_lin = randn(1, N) .* exp(-0.5*(0:N-1));
h_lin = h_lin / norm(h_lin);

mse_c   = zeros(1, n_total);    % C-IAEFLN
mse_s   = zeros(1, n_total);    % standard IAEFLN (optional)
lam_acc = zeros(1, n_total);    % mean lambda over trials

sel = [1 11 21 23 31];
sel = sel(sel <= M_f);
hist_step = 100;
n_hist = floor(n_total/hist_step);

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_trials

    clc;
    fprintf('C-IAEFLN  Case %d  Independent Trial No: %d of %d\n', ...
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

            % Part A, eq. (26)
            xa = x(iA);
            r0 = 1.5*xa - 0.3*xa.^2;
            th = 0.5*ones(size(r0));  th(r0 > 0) = 4;
            p(iA) = 2*(1 ./ (1 + exp(-th.*r0)) - 0.5);

            % Part B, eq. (27), upsilon = 0.1
            vv = 0.1;
            xb = x(iB);  ab = abs(xb);
            pb = sign(xb);
            k1 = ab <= vv;
            k2 = ab > vv & ab <= 2*vv;
            pb(k1) = (2/(3*vv)) * xb(k1);
            pb(k2) = sign(xb(k2)) .* (3 - (2 - ab(k2)/vv).^2) / 3;
            p(iB) = pb;

            % Part C, eq. (28)
            xc = x(iC);
            p(iC) = exp(xc/2) .* (sin(pi*xc) + 0.3*sin(3*pi*xc) + 0.1*sin(5*pi*xc));

        case 2
            x4 = [zeros(1, 4), x(1:end-4)];          % eq. (29)
            p  = 0.6*sin(pi*x).^3 - 2 ./ (x.^3 + 2) - 0.1*cos(4*pi*x4) + 1.125;

        case 3
            p = filter(h_lin, 1, x);                 % purely linear
    end

    d = awgn(p, 30, 'measured');                     % 30 dB SNR

    %% Initialisation - C-IAEFLN
    wL  = zeros(1, M_L);            % linear branch
    wNL = zeros(1, M_f);            % nonlinear (IAEFLN) branch
    a   = a_init * ones(1, M_f);    % decay rates of the nonlinear branch
    v   = v_init;                   % mixing parameter
    r   = 0;                        % power estimate of yNL

    %% Initialisation - standard IAEFLN (reference)
    w_s = zeros(1, M_L + M_f);
    a_s = a_init * ones(1, M_f);

    %% Buffers and storage
    buf  = zeros(1, N);
    M2   = zeros(2*B, N);
    e2_c = zeros(1, n_total);
    e2_s = zeros(1, n_total);
    lam_h = zeros(1, n_total);
    a_h  = zeros(numel(sel), n_hist);
    hcnt = 0;

    for i = 1:n_total

        %% Tap-delay line
        buf = [x(i), buf(1:end-1)];

        %% Common pieces of the IAEFLN expansion, eq. (2)
        Arg = pi * Bv * buf;
        M2(1:2:end, :) = sin(Arg);
        M2(2:2:end, :) = cos(Arg);
        trig   = reshape(M2.', 1, []);       % [s1 c1 ... sB cB]
        absrep = repmat(abs(buf), 1, 2*B);
        xL     = [1, buf];

        %% ========================= C-IAEFLN ===========================
        f      = exp(-a .* absrep) .* trig;  % nonlinear branch input
        lambda = 1 / (1 + exp(-v));

        yL  = wL  * xL.';
        yNL = wNL * f.';

        e   = d(i) - (yL + lambda*yNL);      % overall error
        eNL = d(i) - (yL + yNL);             % error of the full IAEFLN

        rho = -absrep .* f .* wNL;           % d yNL / d a_i (old weights)

        if use_nlms
            wL  = wL  + mu_w * e   * xL / (xL*xL.' + eta_w);
            wNL = wNL + mu_w * eNL * f  / (f*f.'   + eta_w);
            a   = a   + (mu_a * eNL * rho) ./ (rho.^2 + eta_a);
        else
            wL  = wL  + mu_w * e   * xL;
            wNL = wNL + mu_w * eNL * f;
            a   = a   + mu_a * eNL * rho;
        end

        % mixing parameter: normalised gradient on e^2,
        % d y / d v = yNL * lambda * (1 - lambda)
        r = beta*r + (1 - beta)*yNL^2;
        v = v + (mu_v/(r + eps_r)) * e * yNL * lambda*(1 - lambda);
        v = min(max(v, -v_max), v_max);

        e2_c(i)  = e^2;
        lam_h(i) = lambda;

        %% ================ Standard IAEFLN (reference) =================
        if compare_with_iaefln
            fs  = exp(-a_s .* absrep) .* trig;
            gI  = [xL, fs];
            es  = d(i) - w_s * gI.';
            rhs = -absrep .* fs .* w_s(M_L+1:end);
            if use_nlms
                w_s = w_s + mu_w * es * gI / (gI*gI.' + eta_w);
                a_s = a_s + (mu_a * es * rhs) ./ (rhs.^2 + eta_a);
            else
                w_s = w_s + mu_w * es * gI;
                a_s = a_s + mu_a * es * rhs;
            end
            e2_s(i) = es^2;
        end

        if mod(i, hist_step) == 0
            hcnt = hcnt + 1;
            a_h(:, hcnt) = a(sel).';
        end
    end

    mse_c   = mse_c   + e2_c  / no_of_trials;
    mse_s   = mse_s   + e2_s  / no_of_trials;
    lam_acc = lam_acc + lam_h / no_of_trials;
end

%% ------------------------------ Smoothing ------------------------------
disp('Please Wait! Smoothing Operation is Going On...');
h = ones(1, len_s)/len_s;
curve_c = 10*log10(filter(h, 1, mse_c));
curve_s = 10*log10(filter(h, 1, mse_s));
noise_floor_dB = 10*log10(mean(p.^2)/1000);   % last trial

%% ------------------------------- Figures -------------------------------
% 1) Learning curves
figure;
plot(curve_c, 'r', 'LineWidth', 1.2); hold on;
leg = {'Collaborative IAEFLN'};
if compare_with_iaefln
    plot(curve_s, 'b', 'LineWidth', 1.2);
    leg{end+1} = 'IAEFLN';
end
plot([1 n_total], noise_floor_dB*[1 1], 'k--');
leg{end+1} = 'Noise floor';
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend(leg, 'Location', 'northeast');
title(sprintf('Case %d (%d trials, %d-sample smoothing)', case_no, no_of_trials, len_s));

% 2) Mixing factor lambda
figure;
plot(lam_acc, 'LineWidth', 1.2); grid on; ylim([0 1]);
xlabel('Iterations'); ylabel('\lambda(n)');
title('Mixing factor \lambda (mean over trials): 1 = nonlinear branch on, 0 = off');

% 3) Decay parameters of the nonlinear branch (last trial)
figure;
plot((1:n_hist)*hist_step, a_h.', 'LineWidth', 1.1); grid on;
xlabel('Iterations'); ylabel('a_i');
legend(arrayfun(@(k) sprintf('a_{%d}', k), sel, 'UniformOutput', false), ...
       'Location', 'best');
title('C-IAEFLN: decay parameters of the nonlinear branch (last trial)');

%% ---------------------------- Final results ----------------------------
fprintf('\nCase %d: average MSE of the last 1000 iterations\n', case_no);
if case_no == 1
    ends = [seg_len, 2*seg_len, 3*seg_len];
    fprintf('%-22s %9s %9s %9s\n', 'Filter', 'Part A', 'Part B', 'Part C');
    vc = arrayfun(@(t) 10*log10(mean(mse_c(t-999:t))), ends);
    fprintf('%-22s %9.2f %9.2f %9.2f\n', 'Collaborative IAEFLN', vc);
    if compare_with_iaefln
        vs = arrayfun(@(t) 10*log10(mean(mse_s(t-999:t))), ends);
        fprintf('%-22s %9.2f %9.2f %9.2f\n', 'IAEFLN', vs);
    end
    fprintf('lambda at end of parts: %.2f  %.2f  %.2f\n', lam_acc(ends));
else
    fprintf('%-22s %9.2f dB\n', 'Collaborative IAEFLN', 10*log10(mean(mse_c(end-999:end))));
    if compare_with_iaefln
        fprintf('%-22s %9.2f dB\n', 'IAEFLN', 10*log10(mean(mse_s(end-999:end))));
    end
    fprintf('Final lambda (mean over trials) = %.3f\n', lam_acc(end));
end
fprintf('Noise floor (last trial) = %.2f dB\n', noise_floor_dB);
fprintf('C-IAEFLN: %d weights + %d decay rates + 1 mixing parameter\n', M_L + M_f, M_f);